
import pandas as pd
import numpy as np
from pathlib import Path

MANIFEST_PATH = Path("outputs/ransmap_manifest.csv")
OUTPUT_PATH = Path("outputs/dataset_split.csv")

RANDOM_SEED = 42

manifest = pd.read_csv(MANIFEST_PATH)

rng = np.random.default_rng(RANDOM_SEED)

split_records = []

for category in sorted(manifest["category"].unique()):

    category_df = manifest[
        manifest["category"] == category
    ].copy()

    recording_ids = category_df[
        "recording_id"
    ].to_numpy()

    if len(recording_ids) != 10:
        raise ValueError(
            f"{category} has {len(recording_ids)} recordings, "
            "expected 10."
        )

    shuffled_ids = rng.permutation(recording_ids)

    train_ids = shuffled_ids[:6]
    validation_ids = shuffled_ids[6:8]
    test_ids = shuffled_ids[8:10]

    for recording_id in train_ids:
        split_records.append({
            "recording_id": recording_id,
            "category": category,
            "split": "train",
        })

    for recording_id in validation_ids:
        split_records.append({
            "recording_id": recording_id,
            "category": category,
            "split": "validation",
        })

    for recording_id in test_ids:
        split_records.append({
            "recording_id": recording_id,
            "category": category,
            "split": "test",
        })

split_df = pd.DataFrame(split_records)

# Attach labels from the original manifest.
split_df = split_df.merge(
    manifest[["recording_id", "label"]],
    on="recording_id",
    how="left",
    validate="one_to_one",
)

# Verify no recording appears more than once.
assert split_df["recording_id"].is_unique

# Verify expected split sizes.
expected = {
    "train": 30,
    "validation": 10,
    "test": 10,
}

actual = split_df["split"].value_counts().to_dict()

assert actual == expected, (
    f"Unexpected split sizes: {actual}"
)

# Verify category distribution.
category_counts = pd.crosstab(
    split_df["category"],
    split_df["split"],
)

assert (category_counts["train"] == 6).all()
assert (category_counts["validation"] == 2).all()
assert (category_counts["test"] == 2).all()

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

split_df.to_csv(OUTPUT_PATH, index=False)

print("\nDATASET SPLIT SUMMARY")
print("=====================")

print("\nRecordings per split:")
print(split_df["split"].value_counts())

print("\nCategory distribution:")
print(category_counts)

print("\nClass distribution:")
print(
    split_df.groupby(
        ["split", "label"]
    ).size().unstack(fill_value=0)
)

print("\nDuplicate recording IDs:")
print(split_df["recording_id"].duplicated().sum())

print("\nSaved:", OUTPUT_PATH.resolve())
