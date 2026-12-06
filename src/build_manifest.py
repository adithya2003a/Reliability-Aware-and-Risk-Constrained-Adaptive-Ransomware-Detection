
import csv
import zipfile
from pathlib import Path
from io import TextIOWrapper

import pandas as pd


# Original RanSMAP dataset location
DATASET_ROOT = Path(
    r"H:\IIT\Final Year\Final Year Project\Research"
    r"\RanSMAP\RanSMAP\dataset\extra"
    r"\i5-gen12\ddr4-2133-16g"
)

# Project output location
OUTPUT_DIR = Path("outputs")
OUTPUT_FILE = OUTPUT_DIR / "ransmap_manifest.csv"

STREAMS = [
    "ata_read",
    "ata_write",
    "mem_read",
    "mem_write",
    "mem_readwrite",
    "mem_exec",
]

# Ground-truth labels
LABELS = {
    "Conti": 1,
    "Firefox": 0,
    "LockBit": 1,
    "Office": 0,
    "WannaCry": 1,
}


def find_stream_file(recording_path, stream_name):
    """Find a stream stored as CSV or ZIP."""

    csv_path = recording_path / f"{stream_name}.csv"
    zip_path = recording_path / f"{stream_name}.zip"

    if csv_path.exists():
        return csv_path, "csv"

    if zip_path.exists():
        return zip_path, "zip"

    return None, "missing"


def inspect_stream(file_path, file_format):
    """Count events and identify timestamp coverage."""

    if file_format == "csv":
        file_object = open(
            file_path,
            "r",
            newline="",
            encoding="utf-8"
        )
    else:
        archive = zipfile.ZipFile(file_path)

        csv_members = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_members) != 1:
            raise ValueError(
                f"Expected one CSV inside {file_path}, "
                f"found {len(csv_members)}"
            )

        file_object = TextIOWrapper(
            archive.open(csv_members[0]),
            encoding="utf-8"
        )

    count = 0
    min_timestamp = None
    max_timestamp = None

    try:
        reader = csv.reader(file_object)

        for row in reader:
            if not row:
                continue

            if len(row) < 2:
                raise ValueError(
                    f"Invalid row in {file_path}: {row}"
                )

            seconds = int(row[0].strip())
            nanoseconds = int(row[1].strip())

            timestamp_ns = (
                seconds * 1_000_000_000 + nanoseconds
            )

            count += 1

            if min_timestamp is None:
                min_timestamp = timestamp_ns
                max_timestamp = timestamp_ns
            else:
                min_timestamp = min(
                    min_timestamp, timestamp_ns
                )
                max_timestamp = max(
                    max_timestamp, timestamp_ns
                )

    finally:
        file_object.close()

        if file_format == "zip":
            archive.close()

    return {
        "event_count": count,
        "first_timestamp_ns": min_timestamp,
        "last_timestamp_ns": max_timestamp,
    }


def main():

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_ROOT}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    categories = sorted(
        path for path in DATASET_ROOT.iterdir()
        if path.is_dir()
    )

    print(f"Dataset location: {DATASET_ROOT}")
    print(f"Categories found: {len(categories)}")

    for category_path in categories:

        category = category_path.name

        if category not in LABELS:
            print(f"Skipping unknown category: {category}")
            continue

        recordings = sorted(
            path for path in category_path.iterdir()
            if path.is_dir()
        )

        print(f"\nProcessing {category}: "
              f"{len(recordings)} recordings")

        for recording_path in recordings:

            record = {
                "recording_id": recording_path.name,
                "category": category,
                "label": LABELS[category],
                "hardware": "i5-gen12_ddr4-2133-16g",
                "recording_path": str(recording_path),
            }

            all_streams_available = True

            for stream in STREAMS:

                file_path, file_format = find_stream_file(
                    recording_path, stream
                )

                record[f"{stream}_format"] = file_format

                if file_path is None:
                    all_streams_available = False

                    record[f"{stream}_event_count"] = None
                    record[f"{stream}_first_timestamp_ns"] = None
                    record[f"{stream}_last_timestamp_ns"] = None

                    continue

                try:
                    result = inspect_stream(
                        file_path, file_format
                    )

                    record[f"{stream}_event_count"] = (
                        result["event_count"]
                    )

                    record[f"{stream}_first_timestamp_ns"] = (
                        result["first_timestamp_ns"]
                    )

                    record[f"{stream}_last_timestamp_ns"] = (
                        result["last_timestamp_ns"]
                    )

                except Exception as error:
                    all_streams_available = False

                    print(
                        f"ERROR: {recording_path.name} / "
                        f"{stream}: {error}"
                    )

                    record[f"{stream}_event_count"] = None
                    record[f"{stream}_first_timestamp_ns"] = None
                    record[f"{stream}_last_timestamp_ns"] = None

            record["all_streams_available"] = (
                all_streams_available
            )

            records.append(record)

            print(
                f"  Completed: {recording_path.name}"
            )

    manifest = pd.DataFrame(records)

    manifest.to_csv(OUTPUT_FILE, index=False)

    print("\n================================")
    print("DATASET MANIFEST SUMMARY")
    print("================================")

    print(f"Total recordings: {len(manifest)}")

    print("\nRecordings by category:")
    print(manifest["category"].value_counts())

    print("\nRecordings by label:")
    print(manifest["label"].value_counts())

    print("\nStream availability:")
    print(manifest["all_streams_available"].value_counts())

    print(f"\nManifest saved to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
