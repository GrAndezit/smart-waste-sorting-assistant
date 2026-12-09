from pathlib import Path
import pandas as pd

df = pd.read_csv("data/metadata.csv")

print("\n=== COLLECTORS ===")
print(df["collector"].value_counts(dropna=False))

print("\n=== COLLECTION SOURCES ===")
print(df["source_archive"].value_counts(dropna=False))

print("\n=== MISSING METADATA ===")
print(df.isna().sum())

main = df[df["subset"] == "main"]

print("\n=== CLASS DISTRIBUTION BY COLLECTOR ===")

print(pd.crosstab(
    main["collector"].fillna("Unknown"),
    main["label"],
    margins=True
).to_string())

print("\n=== STRESS SET ===")
print(df[df["subset"] == "stress"]["label"].value_counts())

print("\n=== MISSING FILES ===")

missing = [
    name for name in df["filename"]
    if not (Path("data") / name).is_file()
]

print(f"Missing files: {len(missing)}")

for name in missing:
    print(name)