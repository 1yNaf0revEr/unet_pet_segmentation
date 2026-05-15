import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import PetSegmentationDataset
from losses import build_loss
from metrics import SegmentationMetrics
from model import UNet


def get_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(args):
    device = get_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    cfg = checkpoint.get("args", {})
    img_size = args.img_size or cfg.get("img_size", 128)
    base_channels = args.base_channels or cfg.get("base_channels", 32)
    num_classes = cfg.get("num_classes", 3)
    loss_name = cfg.get("loss", "ce_dice")

    test_set = PetSegmentationDataset(args.data_root, split=args.split, img_size=img_size, train=False, download=not args.no_download)
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    model = UNet(in_channels=3, num_classes=num_classes, base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    criterion = build_loss(loss_name, num_classes=num_classes)
    metrics = SegmentationMetrics(num_classes=num_classes, device=device)
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for image, mask in loader:
            image = image.to(device)
            mask = mask.to(device)
            logits = model(image)
            loss = criterion(logits, mask)
            total_loss += loss.item() * image.size(0)
            total_samples += image.size(0)
            metrics.update(logits, mask)

    result = metrics.compute()
    result["loss"] = total_loss / max(total_samples, 1)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
