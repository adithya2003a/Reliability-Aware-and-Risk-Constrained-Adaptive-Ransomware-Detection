
import pandas as pd
from pathlib import Path

MANIFEST = Path("outputs/ransmap_manifest.csv")
FEATURES = Path("outputs/staged_features.csv")
OUTPUT = Path("outputs/completeness_scores.csv")

STREAMS = [
    "ata_read",
    "ata_write",
    "mem_read",
    "mem_write",
    "mem_readwrite",
    "mem_exec",
]

manifest = pd.read_csv(MANIFEST)
features = pd.read_csv(FEATURES)

# Determine whether each stream was successfully
# discovered and read during manifest creation.
availability = {}

for _, recording in manifest.iterrows():

    recording_id = recording["recording_id"]

    availability[recording_id] = {}

    for stream in STREAMS:

        file_format = recording[f"{stream}_format"]

        event_count = recording[
            f"{stream}_event_count"
        ]

        available = (
            file_format in ["csv", "zip"]
            and pd.notna(event_count)
        )

        availability[recording_id][stream] = int(
            available
        )

results = []

for _, row in features.iterrows():

    recording_id = row["recording_id"]

    stream_status = availability[recording_id]

    available_count = sum(stream_status.values())

    completeness = available_count / len(STREAMS)

    result = {
        "recording_id": recording_id,
        "category": row["category"],
        "label": row["label"],
        "observation_window_seconds":
            row["observation_window_seconds"],
        "available_streams": available_count,
        "required_streams": len(STREAMS),
        "completeness": completeness,
    }

    results.append(result)

result_df = pd.DataFrame(results)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result_df.to_csv(OUTPUT, index=False)

print("\nCOMPLETENESS RESULTS")
print("===================")

print("Total records:", len(result_df))

print("\nCompleteness distribution:")
print(
    result_df["completeness"]
    .value_counts()
    .sort_index()
)

print("\nMean completeness by stage:")
print(
    result_df.groupby(
        "observation_window_seconds"
    )["completeness"].mean()
)

print("\nRecords with incomplete evidence:")
print(
    (result_df["completeness"] < 1).sum()
)

print("\nSaved:", OUTPUT.resolve())
