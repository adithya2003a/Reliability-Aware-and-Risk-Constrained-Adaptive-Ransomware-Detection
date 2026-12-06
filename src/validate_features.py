
import pandas as pd

from pathlib import Path

FEATURE_FILE = Path("outputs/staged_features.csv")

df = pd.read_csv(FEATURE_FILE)

streams = [
    "ata_read",
    "ata_write",
    "mem_read",
    "mem_write",
    "mem_readwrite",
    "mem_exec",
]

print("\nFEATURE VALIDATION")
print("==================")

# 1. Check total rows and unique recordings
print("\n1. Dataset size")
print("Total rows:", len(df))
print("Unique recordings:", df["recording_id"].nunique())

rows_per_recording = df.groupby(
    "recording_id"
).size()

print(
    "Recordings with exactly 3 stages:",
    (rows_per_recording == 3).sum()
)

# 2. Check stage distribution
print("\n2. Observation stages")
print(
    df["observation_window_seconds"]
    .value_counts()
    .sort_index()
)

# 3. Check missing values
print("\n3. Missing values")

missing = df.isnull().sum()

print(missing[missing > 0])

# Identify unexpected missing values
expected_nan_columns = [
    column
    for column in df.columns
    if column.endswith("_mean_entropy")
    or column.endswith("_mean_interarrival_ms")
]

unexpected_nan_columns = [
    column
    for column in df.columns
    if df[column].isnull().any()
    and column not in expected_nan_columns
]

print(
    "\nUnexpected missing-value columns:",
    unexpected_nan_columns
)

# 4. Check event-count progression
print("\n4. Event count progression")

progression_errors = []

for stream in streams:

    column = f"{stream}_event_count"

    pivot = df.pivot(
        index="recording_id",
        columns="observation_window_seconds",
        values=column,
    )

    invalid = (
        (pivot[1] > pivot[5])
        | (pivot[5] > pivot[30])
    )

    error_count = int(invalid.sum())

    print(f"{stream}: {error_count} recordings with errors")

    if error_count > 0:
        progression_errors.append(stream)

# 5. Check invalid negative values
print("\n5. Negative value checks")

nonnegative_features = []

for stream in streams:
    nonnegative_features.extend([
        f"{stream}_event_count",
        f"{stream}_recorded_size_sum",
        f"{stream}_size_sum_per_second",
        f"{stream}_unique_addresses",
        f"{stream}_mean_interarrival_ms",
    ])

for column in nonnegative_features:

    invalid_count = int((df[column] < 0).sum())

    if invalid_count > 0:
        print(f"{column}: {invalid_count} negative values")

# 6. Final summary
print("\n==================")
print("VALIDATION SUMMARY")
print("==================")

print("Unexpected missing columns:", len(unexpected_nan_columns))
print("Progression errors:", len(progression_errors))

if (
    len(df) == 150
    and df["recording_id"].nunique() == 50
    and (rows_per_recording == 3).all()
    and not unexpected_nan_columns
    and not progression_errors
):
    print("\nBasic feature validation PASSED.")
else:
    print("\nFeature validation NEEDS INVESTIGATION.")
