import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndimage
import tifffile as tiff
import torch
from torch.utils.data import DataLoader

from data import Sen1Floods11Dataset, build_file_index, normalize_s1, normalize_s2
from models import DualFPNFloodNet
from utils import (
    calibrate_thresholds,
    compute_split_metrics,
    format_metrics_table,
    test_robustness,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DualFPNFloodNet on Sen1Floods11 Test & Bolivia")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="data_files")
    parser.add_argument("--extra-search-root", type=str, default="/scratch/sneha.mahato.ug24/sen1floods11/v1.1/data/flood_events")
    parser.add_argument("--splits-dir", type=str, default="splits")
    parser.add_argument("--output-fig", type=str, default="outputs/fpn_visual_prediction.png")
    parser.add_argument("--chip-id", type=str, default="Bolivia_103757")
    return parser.parse_args()


def save_visualization(model, file_index, chip_id, thresholds, output_fig, device):
    raw_s1 = tiff.imread(file_index[f"{chip_id}_S1Hand.tif"])
    raw_s2 = tiff.imread(file_index[f"{chip_id}_S2Hand.tif"])
    raw_aw = tiff.imread(file_index[f"{chip_id}_LabelHand.tif"]).astype(np.float32)

    t_s1 = torch.from_numpy(normalize_s1(raw_s1)).unsqueeze(0).to(device)
    t_s2 = torch.from_numpy(normalize_s2(raw_s2)).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(t_s1, t_s2)

    pred_aw = (torch.sigmoid(outputs["all_water"]).squeeze().cpu().numpy() > thresholds["all_water"]).astype(float)
    pred_pw = (torch.sigmoid(outputs["perm_water"]).squeeze().cpu().numpy() > thresholds["perm_water"]).astype(float)
    pred_tw = (torch.sigmoid(outputs["temp_water"]).squeeze().cpu().numpy() > thresholds["temp_water"]).astype(float)
    pred_bnd = torch.sigmoid(outputs["boundary"]).squeeze().cpu().numpy()
    w_s2 = ndimage.zoom(outputs["attn_weights"].squeeze().cpu().numpy()[1], zoom=16, order=1)

    rgb = np.clip(np.stack([raw_s2[3], raw_s2[2], raw_s2[1]], axis=-1).astype(float) / 3000.0, 0, 1)
    vv = np.clip((raw_s1[0] + 50) / 51, 0, 1)
    vh = np.clip((raw_s1[1] + 50) / 51, 0, 1)
    sar_rgb = np.stack([vv, vh, np.clip(vv / (vh + 1e-4), 0, 1)], axis=-1)

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    plt.subplots_adjust(wspace=0.15, hspace=0.25)
    axes[0, 0].imshow(rgb); axes[0, 0].set_title("Sentinel-2 Optical (RGB)"); axes[0, 0].axis("off")
    axes[0, 1].imshow(sar_rgb); axes[0, 1].set_title("Sentinel-1 SAR (VV/VH)"); axes[0, 1].axis("off")
    im_w = axes[0, 2].imshow(w_s2, cmap="viridis", vmin=0, vmax=1); axes[0, 2].set_title("Adaptive Optical Weight")
    plt.colorbar(im_w, ax=axes[0, 2], fraction=0.046, pad=0.04); axes[0, 2].axis("off")
    axes[0, 3].imshow(pred_bnd, cmap="magma"); axes[0, 3].set_title("Predicted Boundary"); axes[0, 3].axis("off")

    axes[1, 0].imshow(raw_aw, cmap="Blues", vmin=-1, vmax=1); axes[1, 0].set_title("Ground Truth AW"); axes[1, 0].axis("off")
    axes[1, 1].imshow(pred_aw, cmap="Blues", vmin=0, vmax=1); axes[1, 1].set_title(f"Predicted AW (t={thresholds['all_water']:.2f})"); axes[1, 1].axis("off")
    axes[1, 2].imshow(pred_pw, cmap="Greens", vmin=0, vmax=1); axes[1, 2].set_title(f"Predicted PW (t={thresholds['perm_water']:.2f})"); axes[1, 2].axis("off")
    axes[1, 3].imshow(pred_tw, cmap="Reds", vmin=0, vmax=1); axes[1, 3].set_title(f"Predicted TW (t={thresholds['temp_water']:.2f})"); axes[1, 3].axis("off")

    os.makedirs(os.path.dirname(output_fig) or ".", exist_ok=True)
    plt.suptitle(f"Dual ResNet-34 + Adaptive Fusion + Multimodal FPN — {chip_id}", fontsize=16, fontweight="bold", y=0.98)
    plt.savefig(output_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved visualization to {output_fig}")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    file_index = build_file_index([args.extra_search_root, ".", args.data_root])

    model = DualFPNFloodNet(s1_channels=2, s2_channels=13, fpn_dim=128, pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    valid_loader = DataLoader(Sen1Floods11Dataset(os.path.join(args.splits_dir, "flood_valid_data.csv"), args.data_root, is_training=False, file_index=file_index), batch_size=8)
    test_loader = DataLoader(Sen1Floods11Dataset(os.path.join(args.splits_dir, "flood_test_data.csv"), args.data_root, is_training=False, file_index=file_index), batch_size=8)
    bolivia_loader = DataLoader(Sen1Floods11Dataset(os.path.join(args.splits_dir, "flood_bolivia_data.csv"), args.data_root, is_training=False, file_index=file_index), batch_size=8)

    thresholds = calibrate_thresholds(model, valid_loader, device, tta=False)
    print(f"Calibrated validation thresholds: {thresholds}")

    print(format_metrics_table(compute_split_metrics(model, test_loader, device, tta=False), "Sen1Floods11 Test Set (90 Tiles) - Default (0.50)"))
    print(format_metrics_table(compute_split_metrics(model, test_loader, device, thresholds, tta=False), "Sen1Floods11 Test Set (90 Tiles) - Calibrated"))
    print(format_metrics_table(compute_split_metrics(model, test_loader, device, thresholds, tta=True), "Sen1Floods11 Test Set (90 Tiles) - Calibrated + 4x TTA"))
    print(format_metrics_table(compute_split_metrics(model, bolivia_loader, device, thresholds, tta=False), "Sen1Floods11 Bolivia Test Set (15 Tiles) - Calibrated"))
    print(format_metrics_table(compute_split_metrics(model, bolivia_loader, device, thresholds, tta=True), "Sen1Floods11 Bolivia Test Set (15 Tiles) - Calibrated + 4x TTA"))

    print(
        f"Robustness | Normal: {test_robustness(model, test_loader, device, thresholds['all_water'], 'normal'):.2f}% | "
        f"Clouds: {test_robustness(model, test_loader, device, thresholds['all_water'], 'heavy_clouds'):.2f}% | "
        f"SAR Dropout: {test_robustness(model, test_loader, device, thresholds['all_water'], 'sar_dropout'):.2f}%"
    )

    if f"{args.chip_id}_S1Hand.tif" in file_index:
        save_visualization(model, file_index, args.chip_id, thresholds, args.output_fig, device)


if __name__ == "__main__":
    main()
