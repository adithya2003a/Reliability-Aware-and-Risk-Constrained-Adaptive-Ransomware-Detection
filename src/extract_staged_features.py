
import csv
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


MANIFEST_PATH = Path("outputs/ransmap_manifest.csv")
OUTPUT_PATH = Path("outputs/staged_features.csv")

STREAMS = [
    "ata_read",
    "ata_write",
    "mem_read",
    "mem_write",
    "mem_readwrite",
    "mem_exec",
]

STAGES = [1, 5, 30]

COLUMNS = [
    "seconds",
    "nanoseconds",
    "address",
    "size",
    "entropy",
    "event_type",
]


def load_stream(recording_path, stream_name):

    csv_path = recording_path / f"{stream_name}.csv"
    zip_path = recording_path / f"{stream_name}.zip"

    if csv_path.exists():
        df = pd.read_csv(
            csv_path,
            header=None,
            names=COLUMNS,
            usecols=range(6),
            skipinitialspace=True,
        )

    elif zip_path.exists():

        with zipfile.ZipFile(zip_path) as archive:

            members = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if len(members) != 1:
                raise ValueError(
                    f"{zip_path}: expected one CSV, "
                    f"found {len(members)}"
                )

            with archive.open(members[0]) as file:
                df = pd.read_csv(
                    file,
                    header=None,
                    names=COLUMNS,
                    usecols=range(6),
                    skipinitialspace=True,
                )

    else:
        raise FileNotFoundError(
            f"Missing stream: {recording_path / stream_name}"
        )

    # Convert timestamp columns safely.
    df["seconds"] = pd.to_numeric(
        df["seconds"], errors="raise"
    ).astype("int64")

    df["nanoseconds"] = pd.to_numeric(
        df["nanoseconds"], errors="raise"
    ).astype("int64")

    df["timestamp_ns"] = (
        df["seconds"] * 1_000_000_000
        + df["nanoseconds"]
    )

    df["address"] = pd.to_numeric(
        df["address"], errors="coerce"
    )

    df["size"] = pd.to_numeric(
        df["size"], errors="coerce"
    )

    df["entropy"] = pd.to_numeric(
        df["entropy"], errors="coerce"
    )

    return df


def calculate_stream_features(df, window_seconds):

    # Select events within the observation window.
    events = df[
        df["elapsed_seconds"] <= window_seconds
    ].copy()

    count = len(events)

    if count == 0:
        return {
            "event_count": 0,
            "recorded_size_sum": 0,
            "size_sum_per_second": 0,
            "unique_addresses": 0,
            "mean_entropy": np.nan,
            "mean_interarrival_ms": np.nan,
        }

    # Entropy values below zero are treated as
    # unavailable, not as actual entropy measurements.
    valid_entropy = events.loc[
        events["entropy"] >= 0, "entropy"
    ]

    # Calculate time between consecutive events.
    timestamps = np.sort(
        events["timestamp_ns"].to_numpy()
    )

    if len(timestamps) >= 2:
        intervals_ms = np.diff(timestamps) / 1_000_000
        mean_interarrival = float(np.mean(intervals_ms))
    else:
        mean_interarrival = np.nan

    recorded_size = events["size"].sum()

    return {
        "event_count": count,
        "recorded_size_sum": recorded_size,
        "size_sum_per_second": recorded_size / window_seconds,
        "unique_addresses": events["address"].nunique(),
        "mean_entropy": (
            float(valid_entropy.mean())
            if len(valid_entropy) > 0
            else np.nan
        ),
        "mean_interarrival_ms": mean_interarrival,
    }


def main():

    manifest = pd.read_csv(MANIFEST_PATH)

    if len(manifest) != 50:
        raise ValueError(
            f"Expected 50 recordings, found {len(manifest)}"
        )

    output_records = []

    print("Starting staged feature extraction...")
    print(f"Recordings: {len(manifest)}")
    print(f"Observation stages: {STAGES}")

    for index, recording in manifest.iterrows():

        recording_path = Path(recording["recording_path"])

        print(
            f"\n[{index + 1}/{len(manifest)}] "
            f"{recording['recording_id']}"
        )

        stream_data = {}

        # Load all six streams for this recording.
        for stream in STREAMS:
            stream_data[stream] = load_stream(
                recording_path, stream
            )

        # Use the earliest event across all streams
        # as the recording's relative time origin.
        recording_start = min(
            df["timestamp_ns"].min()
            for df in stream_data.values()
            if not df.empty
        )

        # Calculate elapsed time for every stream.
        for df in stream_data.values():
            df["elapsed_seconds"] = (
                df["timestamp_ns"] - recording_start
            ) / 1_000_000_000

        # Build one feature row for each stage.
        for stage in STAGES:

            row = {
                "recording_id": recording["recording_id"],
                "category": recording["category"],
                "label": int(recording["label"]),
                "observation_window_seconds": stage,
            }

            for stream in STREAMS:

                features = calculate_stream_features(
                    stream_data[stream], stage
                )

                for feature_name, value in features.items():

                    row[f"{stream}_{feature_name}"] = value

            output_records.append(row)

        print("  Completed all three stages.")

    # Save all feature vectors.
    feature_df = pd.DataFrame(output_records)

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    feature_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n================================")
    print("STAGED FEATURE EXTRACTION SUMMARY")
    print("================================")

    print("Total feature rows:", len(feature_df))

    print("\nRows by observation stage:")
    print(
        feature_df[
            "observation_window_seconds"
        ].value_counts().sort_index()
    )

    print("\nRows by class:")
    print(feature_df["label"].value_counts())

    print("\nFeature dataset shape:")
    print(feature_df.shape)

    print("\nSaved to:")
    print(OUTPUT_PATH.resolve())


if __name__ == "__main__":
    main()
