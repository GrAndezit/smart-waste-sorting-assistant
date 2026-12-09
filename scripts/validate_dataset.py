from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import pandas as pd
import hashlib

DATA_DIR = Path("data")

CLASSES = [
    "Electronics",
    "Glass",
    "Metal",
    "Municipal_waste",
    "Organic_waste",
    "Paper",
    "Plastic"
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

counts = Counter()
corrupted = []
duplicates = defaultdict(list)
records = []

for category in CLASSES + ["Stress", "Uncertain_Review"]:
    folder = DATA_DIR / category

    for path in folder.rglob("*"):
        if path.suffix.lower() not in EXTENSIONS:
            continue

        try:
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                img.load()
                width, height = img.size

            file_hash = hashlib.sha256(path.read_bytes()).hexdigest()

            duplicates[file_hash].append(str(path))
            counts[category] += 1

            records.append({
                "filename": str(path.relative_to(DATA_DIR)),
                "category": category,
                "width": width,
                "height": height,
                "sha256": file_hash
            })

        except Exception as e:
            corrupted.append({
                "filename": str(path),
                "error": str(e)
            })

print("\n=== DATASET SUMMARY ===")

for category in CLASSES + ["Stress", "Uncertain_Review"]:
    print(f"{category:20s}: {counts[category]}")

print(f"\nTotal valid images: {sum(counts.values())}")
print(f"Corrupted images: {len(corrupted)}")

duplicate_groups = [
    paths for paths in duplicates.values()
    if len(paths) > 1
]

print(f"Duplicate groups: {len(duplicate_groups)}")

for group in duplicate_groups:
    print("\nDuplicate:")
    for path in group:
        print(f"  {path}")

for item in corrupted:
    print(item)

print("\n=== METADATA ===")

metadata_path = DATA_DIR / "metadata.csv"

if metadata_path.exists():
    metadata = pd.read_csv(metadata_path)
    print(f"Metadata rows: {len(metadata)}")
    print(f"Columns: {metadata.columns.tolist()}")
    print(metadata.head().to_string(index=False))
else:
    print("metadata.csv not found")

pd.DataFrame(records).to_csv(
    "dataset_validation.csv", index=False
)

print("\nValidation completed.")