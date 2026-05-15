import argparse
from argparse import Namespace
from pathlib import Path

from train import train_experiment
from plot_results import plot_comparison, plot_single_experiment


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--output-root", type=str, default="./outputs/compare")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--logger", type=str, default="none", choices=["none", "swanlab", "wandb"])
    parser.add_argument("--tracking-project", type=str, default="unet-pet-segmentation")
    return parser.parse_args()


def main():
    args = parse_args()
    output_root = Path(args.output_root)
    for loss_name in ["ce", "dice", "ce_dice"]:
        train_args = Namespace(
            data_root=args.data_root,
            output_dir=str(output_root / loss_name),
            loss=loss_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            img_size=args.img_size,
            base_channels=args.base_channels,
            lr=args.lr,
            weight_decay=args.weight_decay,
            num_classes=3,
            num_workers=args.num_workers,
            val_ratio=args.val_ratio,
            seed=args.seed,
            device=args.device,
            no_amp=args.no_amp,
            no_download=args.no_download,
            logger=args.logger,
            tracking_project=args.tracking_project,
            run_name=f"unet_{loss_name}",
        )
        train_experiment(train_args)
        plot_single_experiment(output_root / loss_name)
    plot_comparison(output_root)


if __name__ == "__main__":
    main()
