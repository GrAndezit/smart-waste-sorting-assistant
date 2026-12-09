from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
METADATA = DATA / "metadata.csv"

df = pd.read_csv(METADATA)

TEAM_SPLITS = {
    "j_jonas": "train",
    "darya": "train",
    "teymur": "train",
    "kiril": "validation",
    "team_m": "test"
}

CLASSES = [
    "Electronics",
    "Glass",
    "Metal",
    "Municipal_waste",
    "Organic_waste",
    "Paper",
    "Plastic"
]


# Assign splits
def assign_split(row):
    if row["subset"] == "stress":
        return "stress"

    return TEAM_SPLITS.get(row["team"], "unknown")


df["split"] = df.apply(assign_split, axis=1)


# Validate split assignments
assert not (df["split"] == "unknown").any(), \
    "Unknown split assignments found."

assert df["filename"].is_unique, \
    "Duplicate filenames found."

assert df["sha256"].is_unique, \
    "Duplicate images found."


# Check that all files exist
missing = [
    name for name in df["filename"]
    if not (DATA / name).is_file()
]

assert not missing, f"Missing files: {len(missing)}"


# Check team separation
main = df[df["subset"] == "main"]

assert main.groupby("team")["split"].nunique().max() == 1, \
    "Team leakage detected."


# Check class coverage
for split in ["train", "validation", "test", "stress"]:
    labels = set(df.loc[df["split"] == split, "label"])
    missing_classes = set(CLASSES) - labels

    assert not missing_classes, \
        f"{split}: missing classes {missing_classes}"


# Save metadata
df.to_csv(METADATA, index=False)


# Split distribution
print("\n=== SPLIT DISTRIBUTION ===")
print(df["split"].value_counts())


# Class distribution
distribution = pd.crosstab(
    df["label"],
    df["split"],
    margins=True
)

print("\n=== CLASS DISTRIBUTION ===")
print(distribution.to_string())

distribution.to_csv(ROOT / "split_distribution.csv")


# Team distribution
print("\n=== TEAM DISTRIBUTION ===")
print(pd.crosstab(
    df["team"],
    df["split"]
).to_string())


print("\n=== VALIDATION ===")
print("Missing files: 0")
print("Exact duplicates: 0")
print("Main dataset team overlap: 0")
print("All classes represented in every split.")

print("\nDataset split completed successfully.")