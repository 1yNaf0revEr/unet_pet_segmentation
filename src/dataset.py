import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset, random_split
from torchvision.datasets import OxfordIIITPet


class PetSegmentationDataset(Dataset):
    class_names = ["pet", "border", "background"]

    def __init__(self, root, split, img_size=128, train=False, download=True):
        self.base = OxfordIIITPet(
            root=str(root),
            split=split,
            target_types="segmentation",
            download=download,
        )
        self.img_size = img_size
        self.train = train
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, mask = self.base[index]
        image = image.convert("RGB")

        if self.train and random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        image = np.asarray(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        image = (image - self.mean) / self.std

        mask = np.asarray(mask, dtype=np.int64) - 1
        mask = np.clip(mask, 0, 2)
        mask = torch.from_numpy(mask).long()
        return image, mask


def build_datasets(data_root, img_size=128, val_ratio=0.2, seed=42, download=True):
    data_root = Path(data_root)
    full = PetSegmentationDataset(data_root, split="trainval", img_size=img_size, train=True, download=download)
    val_len = int(len(full) * val_ratio)
    train_len = len(full) - val_len
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(full, [train_len, val_len], generator=generator)

    val_base = PetSegmentationDataset(data_root, split="trainval", img_size=img_size, train=False, download=False)
    val_subset = Subset(val_base, val_subset.indices)
    test_set = PetSegmentationDataset(data_root, split="test", img_size=img_size, train=False, download=download)
    return train_subset, val_subset, test_set
