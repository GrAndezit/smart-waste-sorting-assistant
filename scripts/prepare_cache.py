from pathlib import Path
from PIL import Image, ImageOps
from tqdm import tqdm
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / "cache"

CACHE.mkdir(exist_ok=True)

IMAGE_SIZE = 224

df = pd.read_csv(DATA / "metadata.csv")

for split in ["train", "validation"]:

    subset = df[df["split"] == split]
    images = []
    labels = []

    for _, row in tqdm(
        subset.iterrows(),
        total=len(subset),
        desc=f"Caching {split}"
    ):
        with Image.open(DATA / row["filename"]) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            img = img.resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                Image.Resampling.BILINEAR
            )

            images.append(
                np.array(img, dtype=np.uint8)
            )

        labels.append(row["label"])

    images = np.stack(images)
    labels = np.array(labels)

    np.save(CACHE / f"{split}_images.npy", images)
    np.save(CACHE / f"{split}_labels.npy", labels)

    print(f"\n{split}: {images.shape}")
    print(f"Memory: {images.nbytes / 1024**2:.2f} MB")

print("\nCache preparation completed.")