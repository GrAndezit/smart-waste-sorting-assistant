from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"

CLASSES = [
    "Electronics",
    "Glass",
    "Metal",
    "Municipal_waste",
    "Organic_waste",
    "Paper",
    "Plastic"
]

CLASS_TO_IDX = {
    name: idx for idx, name in enumerate(CLASSES)
}

IMAGE_SIZE = 224


def get_transforms(augment=False):
    operations = [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
    ]

    if augment:
        operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2
            )
        ])

    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return transforms.Compose(operations)


class WasteDataset(Dataset):

    def __init__(self, split, transform=None):

        self.split = split
        self.transform = transform

        metadata = pd.read_csv(DATA_DIR / "metadata.csv")

        self.df = metadata[
            metadata["split"] == split
        ].reset_index(drop=True)

        images_path = CACHE_DIR / f"{split}_images.npy"
        labels_path = CACHE_DIR / f"{split}_labels.npy"

        self.cached = (
            images_path.exists() and labels_path.exists()
        )

        if self.cached:
            self.images = np.load(
                images_path, allow_pickle=False
            )

            cached_labels = np.load(
                labels_path, allow_pickle=False
            )

            assert len(self.images) == len(self.df), \
                "Cache size does not match metadata."

            assert np.array_equal(
                cached_labels,
                self.df["label"].to_numpy()
            ), "Cached labels do not match metadata."

            self.labels = [
                CLASS_TO_IDX[label]
                for label in cached_labels
            ]

            print(f"{split}: loaded from RAM cache")

        else:
            print(f"{split}: loading original images")

        if self.df.empty:
            raise ValueError(f"Empty split: {split}")


    def __len__(self):
        return len(self.df)


    def __getitem__(self, idx):

        if self.cached:
            image = Image.fromarray(self.images[idx])
            label = self.labels[idx]

        else:
            row = self.df.iloc[idx]

            with Image.open(DATA_DIR / row["filename"]) as img:
                image = ImageOps.exif_transpose(img).convert("RGB")

            label = CLASS_TO_IDX[row["label"]]

        if self.transform:
            image = self.transform(image)

        return image, label


def create_dataloader(
    split,
    batch_size=32,
    augment=False,
    num_workers=0,
    seed=42
):

    dataset = WasteDataset(
        split=split,
        transform=get_transforms(
            augment=augment and split == "train"
        )
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        pin_memory=torch.cuda.is_available(),
        generator=generator
    )


if __name__ == "__main__":

    for split in ["train", "validation"]:

        loader = create_dataloader(split)

        images, labels = next(iter(loader))

        print(f"\n{split.upper()}")
        print(f"Dataset size: {len(loader.dataset)}")
        print(f"Images shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")