import argparse
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from data import Sen1Floods11Dataset, WeakSen1Floods11Dataset, build_file_index
from losses import BinaryFocalLoss, MultiTaskFloodLoss, TaskHybridLoss
from models import DualFPNFloodNet
from utils import (
    calibrate_thresholds,
    compute_split_metrics,
    format_metrics_table,
    test_robustness,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Dual-Encoder Adaptive-Fusion FPN on Sen1Floods11")
    parser.add_argument("--data-root", type=str, default="data_files")
    parser.add_argument("--extra-search-root", type=str, default="/scratch/sneha.mahato.ug24/sen1floods11/v1.1/data/flood_events")
    parser.add_argument("--splits-dir", type=str, default="splits")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--pretrain", action="store_true", help="Run optional 5-epoch Stage-1 weak pre-training")
    parser.add_argument("--pre-epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_weak_pretrain(model, args, file_index, device):
    weak_csv = os.path.join(args.splits_dir, "weak_train_active.csv")
    weak_ds = WeakSen1Floods11Dataset(weak_csv, args.data_root, is_training=True, crop_size=256, file_index=file_index)
    weak_loader = DataLoader(weak_ds, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)

    crit_pre = TaskHybridLoss(alpha=0.5, gamma=2.0).to(device)
    crit_b = BinaryFocalLoss(0.5, 2.0).to(device)
    opt_pre = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched_pre = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pre, T_max=args.pre_epochs, eta_min=1e-5)

    best_pre = float("inf")
    pre_ckpt = os.path.join(args.output_dir, "fpn_weak_pretrained.pth")
    for ep in range(1, args.pre_epochs + 1):
        model.train()
        run_l, t0 = 0.0, time.time()
        for s1, s2, targets, _ in weak_loader:
            s1, s2 = s1.to(device, non_blocking=True), s2.to(device, non_blocking=True)
            taw = targets["all_water"].to(device, non_blocking=True)
            tb = targets["boundary"].to(device, non_blocking=True)
            opt_pre.zero_grad()
            out = model(s1, s2)
            loss = crit_pre(out["all_water"], taw) + 0.5 * crit_b(out["boundary"], tb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_pre.step()
            run_l += loss.item()
        sched_pre.step()
        avg_l = run_l / max(len(weak_loader), 1)
        print(f"  [Pre {ep:02d}/{args.pre_epochs}] Loss: {avg_l:.4f} | {time.time() - t0:.1f}s")
        if avg_l < best_pre:
            best_pre = avg_l
            torch.save(model.state_dict(), pre_ckpt)
    model.load_state_dict(torch.load(pre_ckpt, map_location=device))


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch: {torch.__version__} | Device: {device}")

    file_index = build_file_index([args.extra_search_root, ".", args.data_root])
    print(f"Indexed {len(file_index):,} GeoTIFF files.")

    model = DualFPNFloodNet(s1_channels=2, s2_channels=13, fpn_dim=128, pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: DualFPNFloodNet ({n_params:.2f}M params)")

    if args.pretrain:
        print("Running optional Stage-1 weak pre-training...")
        run_weak_pretrain(model, args, file_index, device)

    train_ds = Sen1Floods11Dataset(
        os.path.join(args.splits_dir, "flood_train_data.csv"), args.data_root, is_training=True, crop_size=512, file_index=file_index
    )
    valid_ds = Sen1Floods11Dataset(
        os.path.join(args.splits_dir, "flood_valid_data.csv"), args.data_root, is_training=False, file_index=file_index
    )

    sample_weights = [2.0 if train_ds.has_perm_water(i) else 1.0 for i in range(len(train_ds.samples))]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=2, pin_memory=True)
    valid_loader = DataLoader(valid_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

    criterion = MultiTaskFloodLoss(alpha=0.5, gamma=2.0, boundary_weight=0.5).to(device)
    bb_params = [p for n, p in model.named_parameters() if n.startswith("encoder_") or n.startswith("fusion")]
    hd_params = [p for n, p in model.named_parameters() if not (n.startswith("encoder_") or n.startswith("fusion"))]
    optimizer = torch.optim.AdamW([{"params": bb_params, "lr": 1e-4}, {"params": hd_params, "lr": 3e-4}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_score = 0.0
    best_ckpt = os.path.join(args.output_dir, "dual_fpn_best.pth")
    for ep in range(1, args.epochs + 1):
        model.train()
        run_l, t0 = 0.0, time.time()
        for s1, s2, targets, _ in train_loader:
            s1, s2 = s1.to(device, non_blocking=True), s2.to(device, non_blocking=True)
            t = {k: v.to(device, non_blocking=True) for k, v in targets.items()}
            optimizer.zero_grad()
            loss = criterion(model(s1, s2), t)["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            run_l += loss.item()
        scheduler.step()

        vm = compute_split_metrics(model, valid_loader, device)
        val_score = (
            vm["all_water"]["iou"]
            + vm["perm_water"]["iou"]
            + vm["temp_water"]["iou"]
            + vm["all_water"]["miou"]
            + vm["perm_water"]["miou"]
            + vm["temp_water"]["miou"]
        ) / 6.0

        print(
            f"Epoch [{ep:02d}/{args.epochs}] Loss: {run_l / max(len(train_loader), 1):.4f} | "
            f"AW {vm['all_water']['iou']:.2f}/{vm['all_water']['miou']:.2f} | "
            f"PW {vm['perm_water']['iou']:.2f}/{vm['perm_water']['miou']:.2f} | "
            f"TW {vm['temp_water']['iou']:.2f}/{vm['temp_water']['miou']:.2f} | "
            f"Score: {val_score:.2f} | {time.time() - t0:.1f}s"
        )
        if (ep >= 15 or best_score == 0.0) and val_score > best_score:
            best_score = val_score
            torch.save(model.state_dict(), best_ckpt)

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    thresholds = calibrate_thresholds(model, valid_loader, device, tta=False)
    print(f"Calibrated validation thresholds: {thresholds}")

    test_loader = DataLoader(
        Sen1Floods11Dataset(os.path.join(args.splits_dir, "flood_test_data.csv"), args.data_root, is_training=False, file_index=file_index),
        batch_size=8,
    )
    bolivia_loader = DataLoader(
        Sen1Floods11Dataset(os.path.join(args.splits_dir, "flood_bolivia_data.csv"), args.data_root, is_training=False, file_index=file_index),
        batch_size=8,
    )

    print(format_metrics_table(compute_split_metrics(model, test_loader, device, thresholds, tta=True), "Sen1Floods11 Test Set (90 Tiles) - Calibrated + 4x TTA"))
    print(format_metrics_table(compute_split_metrics(model, bolivia_loader, device, thresholds, tta=True), "Sen1Floods11 Bolivia Test Set (15 Tiles) - Calibrated + 4x TTA"))
    print(
        f"Robustness | Normal: {test_robustness(model, test_loader, device, thresholds['all_water'], 'normal'):.2f}% | "
        f"Clouds: {test_robustness(model, test_loader, device, thresholds['all_water'], 'heavy_clouds'):.2f}% | "
        f"SAR Dropout: {test_robustness(model, test_loader, device, thresholds['all_water'], 'sar_dropout'):.2f}%"
    )


if __name__ == "__main__":
    main()
