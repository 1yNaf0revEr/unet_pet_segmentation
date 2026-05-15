import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def read_logs(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: float(v) if k != "epoch" else int(v) for k, v in row.items()})
    return rows


def plot_curve(rows, y_keys, title, ylabel, save_path):
    plt.figure(figsize=(7, 5))
    x = [r["epoch"] for r in rows]
    for key in y_keys:
        y = [r[key] for r in rows]
        plt.plot(x, y, label=key)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_single_experiment(output_dir):
    output_dir = Path(output_dir)
    rows = read_logs(output_dir / "logs.csv")
    plot_curve(rows, ["train_loss", "val_loss"], "Loss Curve", "Loss", output_dir / "loss_curve.png")
    plot_curve(rows, ["train_miou", "val_miou"], "mIoU Curve", "mIoU", output_dir / "miou_curve.png")
    plot_curve(rows, ["train_mean_dice", "val_mean_dice"], "Mean Dice Curve", "Mean Dice", output_dir / "dice_curve.png")


def plot_comparison(root_dir):
    root_dir = Path(root_dir)
    summary_rows = []
    for loss_name in ["ce", "dice", "ce_dice"]:
        summary_path = root_dir / loss_name / "summary.json"
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as f:
                summary_rows.append(json.load(f))

    if not summary_rows:
        return

    labels = [r["loss"] for r in summary_rows]
    for metric in ["test_pixel_acc", "test_miou", "test_mean_dice"]:
        plt.figure(figsize=(6, 4))
        values = [r[metric] for r in summary_rows]
        plt.bar(labels, values)
        plt.xlabel("Loss Setting")
        plt.ylabel(metric)
        plt.title(metric)
        plt.tight_layout()
        plt.savefig(root_dir / f"compare_{metric}.png", dpi=200)
        plt.close()

    with open(root_dir / "comparison_table.md", "w", encoding="utf-8") as f:
        f.write("| Loss | Best Epoch | Best Val mIoU | Test Pixel Acc | Test mIoU | Test Mean Dice |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for r in summary_rows:
            f.write(f"| {r['loss']} | {r['best_epoch']} | {r['best_val_miou']:.4f} | {r['test_pixel_acc']:.4f} | {r['test_miou']:.4f} | {r['test_mean_dice']:.4f} |\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=str, default="./outputs/ce_dice")
    parser.add_argument("--compare-root", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.compare_root:
        plot_comparison(args.compare_root)
    else:
        plot_single_experiment(args.output_dir)
