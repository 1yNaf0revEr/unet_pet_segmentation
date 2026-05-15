import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import PetSegmentationDataset, build_datasets
from losses import build_loss
from metrics import SegmentationMetrics
from model import UNet
from experiment_logger import ExperimentLogger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, criterion, optimizer, device, num_classes, train=True, use_amp=True):
    model.train(train)
    total_loss = 0.0
    total_samples = 0
    metrics = SegmentationMetrics(num_classes=num_classes, device=device)
    scaler = torch.cuda.amp.GradScaler(enabled=train and use_amp and device.type == "cuda")

    iterator = tqdm(loader, leave=False)
    for image, mask in iterator:
        image = image.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
                logits = model(image)
                loss = criterion(logits, mask)

            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = image.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        metrics.update(logits.detach(), mask)
        iterator.set_postfix(loss=loss.item())

    result = metrics.compute()
    result["loss"] = total_loss / max(total_samples, 1)
    return result


def save_log_header(path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_pixel_acc", "train_miou", "train_mean_dice", "val_loss", "val_pixel_acc", "val_miou", "val_mean_dice", "lr"])


def append_log(path, row):
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def train_experiment(args):
    set_seed(args.seed)
    device = get_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_set, val_set, test_set = build_datasets(args.data_root, img_size=args.img_size, val_ratio=args.val_ratio, seed=args.seed, download=not args.no_download)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = UNet(in_channels=3, num_classes=args.num_classes, base_channels=args.base_channels).to(device)
    criterion = build_loss(args.loss, num_classes=args.num_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    log_path = output_dir / "logs.csv"
    save_log_header(log_path)
    best_miou = -1.0
    best_epoch = 0

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    run_name = args.run_name or f"unet_{args.loss}"
    logger = ExperimentLogger(
        logger_name=args.logger,
        project=args.tracking_project,
        run_name=run_name,
        config=vars(args),
    )

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs} | loss={args.loss}")
        train_result = run_epoch(model, train_loader, criterion, optimizer, device, args.num_classes, train=True, use_amp=not args.no_amp)
        val_result = run_epoch(model, val_loader, criterion, optimizer, device, args.num_classes, train=False, use_amp=not args.no_amp)
        scheduler.step(val_result["miou"])
        lr = optimizer.param_groups[0]["lr"]

        append_log(log_path, [
            epoch,
            train_result["loss"], train_result["pixel_acc"], train_result["miou"], train_result["mean_dice"],
            val_result["loss"], val_result["pixel_acc"], val_result["miou"], val_result["mean_dice"], lr,
        ])

        print(f"train_loss={train_result['loss']:.4f} train_mIoU={train_result['miou']:.4f} val_loss={val_result['loss']:.4f} val_mIoU={val_result['miou']:.4f} val_dice={val_result['mean_dice']:.4f}")

        logger.log({
            "epoch": epoch,
            "lr": lr,
            "train/loss": train_result["loss"],
            "train/pixel_acc": train_result["pixel_acc"],
            "train/mIoU": train_result["miou"],
            "train/mean_dice": train_result["mean_dice"],
            "val/loss": val_result["loss"],
            "val/pixel_acc": val_result["pixel_acc"],
            "val/mIoU": val_result["miou"],
            "val/mean_dice": val_result["mean_dice"],
        }, step=epoch)

        if val_result["miou"] > best_miou:
            best_miou = val_result["miou"]
            best_epoch = epoch
            torch.save({
                "model_state": model.state_dict(),
                "args": vars(args),
                "best_epoch": best_epoch,
                "best_val_miou": best_miou,
                "class_names": PetSegmentationDataset.class_names,
            }, output_dir / "best_model.pt")

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_result = run_epoch(model, test_loader, criterion, optimizer, device, args.num_classes, train=False, use_amp=not args.no_amp)

    summary = {
        "loss": args.loss,
        "best_epoch": best_epoch,
        "best_val_miou": best_miou,
        "test_loss": test_result["loss"],
        "test_pixel_acc": test_result["pixel_acc"],
        "test_miou": test_result["miou"],
        "test_mean_dice": test_result["mean_dice"],
        "test_iou_per_class": test_result["iou_per_class"],
        "test_dice_per_class": test_result["dice_per_class"],
        "class_names": PetSegmentationDataset.class_names,
    }

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.log({
        "test/loss": test_result["loss"],
        "test/pixel_acc": test_result["pixel_acc"],
        "test/mIoU": test_result["miou"],
        "test/mean_dice": test_result["mean_dice"],
        "best/best_epoch": best_epoch,
        "best/best_val_mIoU": best_miou,
    }, step=args.epochs + 1)
    logger.finish()

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs/ce_dice")
    parser.add_argument("--loss", type=str, default="ce_dice", choices=["ce", "dice", "ce_dice"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--logger", type=str, default="none", choices=["none", "swanlab", "wandb"])
    parser.add_argument("--tracking-project", type=str, default="unet-pet-segmentation")
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    train_experiment(parse_args())
