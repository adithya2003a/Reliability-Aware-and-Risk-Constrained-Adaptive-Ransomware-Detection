from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

OUTPUT_DIR = Path("outputs")

predictions_path = OUTPUT_DIR / "model_predictions.csv"
familiarity_path = OUTPUT_DIR / "familiarity_scores.csv"
completeness_path = OUTPUT_DIR / "completeness_scores.csv"
stability_path = OUTPUT_DIR / "stability_scores.csv"

output_path = OUTPUT_DIR / "reliability_dataset.csv"


# --------------------------------------------------
# 2. Load the four datasets
# --------------------------------------------------

predictions = pd.read_csv(predictions_path)
familiarity = pd.read_csv(familiarity_path)
completeness = pd.read_csv(completeness_path)
stability = pd.read_csv(stability_path)

print("All four datasets loaded successfully.")


# --------------------------------------------------
# 3. Standardise stage column names
# --------------------------------------------------

familiarity = familiarity.rename(
    columns={"observation_window_seconds": "stage"}
)

completeness = completeness.rename(
    columns={"observation_window_seconds": "stage"}
)

# Ensure stage columns use the same numeric type
for df in [predictions, familiarity, completeness, stability]:
    df["stage"] = pd.to_numeric(df["stage"], errors="raise")


# --------------------------------------------------
# 4. Select only the required columns
# --------------------------------------------------

familiarity_required = familiarity[
    ["recording_id", "split", "stage", "familiarity"]
]

completeness_required = completeness[
    ["recording_id", "stage", "completeness"]
]

stability_required = stability[
    ["recording_id", "split", "stage", "model", "stability"]
]


# --------------------------------------------------
# 5. Check for duplicate merge keys
# --------------------------------------------------

if familiarity_required.duplicated(
    ["recording_id", "split", "stage"]
).any():
    raise ValueError("Duplicate rows found in familiarity scores.")

if completeness_required.duplicated(
    ["recording_id", "stage"]
).any():
    raise ValueError("Duplicate rows found in completeness scores.")

if stability_required.duplicated(
    ["recording_id", "split", "stage", "model"]
).any():
    raise ValueError("Duplicate rows found in stability scores.")


# --------------------------------------------------
# 6. Merge familiarity
# --------------------------------------------------

combined = predictions.merge(
    familiarity_required,
    on=["recording_id", "split", "stage"],
    how="left",
    validate="many_to_one"
)


# --------------------------------------------------
# 7. Merge completeness
# --------------------------------------------------

combined = combined.merge(
    completeness_required,
    on=["recording_id", "stage"],
    how="left",
    validate="many_to_one"
)


# --------------------------------------------------
# 8. Merge stability
# --------------------------------------------------

combined = combined.merge(
    stability_required,
    on=["recording_id", "split", "stage", "model"],
    how="left",
    validate="one_to_one"
)


# --------------------------------------------------
# 9. Validate the combined dataset
# --------------------------------------------------

required_indicators = ["familiarity", "completeness"]

for column in required_indicators:
    missing = combined[column].isna().sum()

    if missing > 0:
        raise ValueError(
            f"{missing} missing values found in {column}."
        )

if len(combined) != len(predictions):
    raise ValueError(
        "Row count changed unexpectedly during merging."
    )

if not combined["completeness"].between(0, 1).all():
    raise ValueError("Completeness values must be between 0 and 1.")

if not combined["familiarity"].between(0, 1).all():
    raise ValueError("Familiarity values must be between 0 and 1.")

valid_stability = combined["stability"].dropna()

if not valid_stability.between(0, 1).all():
    raise ValueError("Stability values must be between 0 and 1.")


# --------------------------------------------------
# 10. Save the combined dataset
# --------------------------------------------------

combined = combined.sort_values(
    ["split", "recording_id", "model", "stage"]
).reset_index(drop=True)

combined.to_csv(output_path, index=False)


# --------------------------------------------------
# 11. Display summary
# --------------------------------------------------

print("\nRELIABILITY DATASET CREATED")
print("============================")

print(f"Total rows: {len(combined)}")
print(f"Unique recordings: {combined['recording_id'].nunique()}")
print(f"Models: {combined['model'].unique().tolist()}")
print(f"Stages: {sorted(combined['stage'].unique().tolist())}")

print("\nMissing indicator values:")
print(combined[
    ["familiarity", "completeness", "stability"]
].isna().sum())

print("\nAverage reliability indicators:")
print(
    combined.groupby(["split", "model", "stage"])[
        ["completeness", "familiarity", "stability"]
    ].mean().round(4)
)

print("\nSaved to:")
print(output_path)