import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import PetSegmentationDataset
from model import UNet


def get_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unnormalize(image):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image.cpu() * std + mean
    image = image.clamp(0, 1)
    image = (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return image


def color_mask(mask):
    palette = np.array([[220, 20, 60], [255, 215, 0], [30, 144, 255]], dtype=np.uint8)
    return palette[mask]


def make_grid(image, gt, pred):
    gt_color = color_mask(gt)
    pred_color = color_mask(pred)
    gap = np.ones((image.shape[0], 8, 3), dtype=np.uint8) * 255
    return np.concatenate([image, gap, gt_color, gap, pred_color], axis=1)


def visualize(args):
    device = get_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    cfg = checkpoint.get("args", {})
    img_size = args.img_size or cfg.get("img_size", 128)
    base_channels = args.base_channels or cfg.get("base_channels", 32)
    num_classes = cfg.get("num_classes", 3)

    dataset = PetSegmentationDataset(args.data_root, split=args.split, img_size=img_size, train=False, download=not args.no_download)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    model = UNet(in_channels=3, num_classes=num_classes, base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    with torch.no_grad():
        for image, mask in loader:
            image_device = image.to(device)
            logits = model(image_device)
            pred = torch.argmax(logits, dim=1)[0].cpu().numpy()
            raw = unnormalize(image[0])
            gt = mask[0].numpy()
            grid = make_grid(raw, gt, pred)
            Image.fromarray(grid).save(save_dir / f"sample_{saved:03d}.png")
            saved += 1
            if saved >= args.num_samples:
                break


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--save-dir", type=str, default="./outputs/visualizations")
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    visualize(parse_args())
