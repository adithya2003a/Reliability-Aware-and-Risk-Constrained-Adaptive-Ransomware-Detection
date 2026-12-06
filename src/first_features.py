
from pathlib import Path
import pandas as pd
import numpy as np

# Change this if your project folder is in a different location.
PROJECT = Path(__file__).resolve().parents[1]
RECORDING = PROJECT / "data" / "raw" / "one_recording"
OUTPUT = PROJECT / "outputs"

FILES = [
    "ata_read.csv",
    "ata_write.csv",
    "mem_read.csv",
    "mem_write.csv",
    "mem_readwrite.csv",
    "mem_exec.csv",
]

WINDOWS = [1, 5, 30]


def load_stream(filename):
    """Load one RanSMAP CSV stream and validate its basic structure."""
    path = RECORDING / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    # RanSMAP CSV files are normally headerless.
    df = pd.read_csv(path, header=None)

    if df.empty:
        raise ValueError(f"{filename} is empty")

    # Timestamp seconds and nanoseconds are columns 0 and 1.
    if df.shape[1] < 4:
        raise ValueError(f"{filename} has too few columns")

    seconds = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    nanoseconds = pd.to_numeric(df.iloc[:, 1], errors="coerce")

    if seconds.isna().any() or nanoseconds.isna().any():
        raise ValueError(f"{filename} contains invalid timestamps")

    if (nanoseconds < 0).any() or (nanoseconds >= 1_000_000_000).any():
        raise ValueError(f"{filename} has nanoseconds outside 0–999,999,999")

    # Convert timestamps to one integer nanosecond value.
    timestamp_ns = (
        seconds.astype("int64") * 1_000_000_000
        + nanoseconds.astype("int64")
    )

    address = pd.to_numeric(df.iloc[:, 2], errors="coerce")
    size = pd.to_numeric(df.iloc[:, 3], errors="coerce")

    if address.isna().any() or size.isna().any():
        raise ValueError(f"{filename} has invalid address or size values")

    if (size < 0).any():
        raise ValueError(f"{filename} has negative sizes")

    # Entropy is column 4 where present.
    # Read/execute streams may use -1 as a placeholder.
    if df.shape[1] >= 5:
        entropy = pd.to_numeric(df.iloc[:, 4], errors="coerce")
    else:
        entropy = pd.Series(-1, index=df.index)

    if entropy.isna().any():
        raise ValueError(f"{filename} has invalid entropy values")

    result = pd.DataFrame({
        "timestamp_ns": timestamp_ns,
        "address": address,
        "size": size,
        "entropy": entropy,
    })

    # Sorting makes inter-arrival calculations safe even if
    # the original CSV rows are not in timestamp order.
    result = result.sort_values("timestamp_ns").reset_index(drop=True)

    return result


def load_recording():
    """Load all six streams and determine the recording start."""
    streams = {}

    for filename in FILES:
        streams[filename] = load_stream(filename)

    # Use the earliest timestamp across all six streams.
    start_ns = min(
        stream["timestamp_ns"].min()
        for stream in streams.values()
    )

    # Convert timestamps to elapsed seconds from recording start.
    for stream in streams.values():
        stream["elapsed_s"] = (
            stream["timestamp_ns"] - start_ns
        ) / 1_000_000_000

    return streams, start_ns


def stream_features(stream, window_seconds, prefix):
    """Calculate features using only events inside this time window."""
    # Cumulative window: from recording start to the selected time.
    part = stream[stream["elapsed_s"] < window_seconds].copy()

    if part.empty:
        return {
            f"{prefix}_event_count": 0,
            f"{prefix}_bytes_total": 0,
            f"{prefix}_bytes_per_second": 0,
            f"{prefix}_unique_addresses": 0,
            f"{prefix}_mean_entropy": 0,
            f"{prefix}_mean_interarrival_ms": 0,
        }

    timestamps = part["timestamp_ns"].to_numpy()
    intervals_ms = np.diff(timestamps) / 1_000_000

    # Entropy -1 means unavailable/not applicable.
    valid_entropy = part.loc[part["entropy"] >= 0, "entropy"]

    return {
        f"{prefix}_event_count": len(part),
        f"{prefix}_bytes_total": part["size"].sum(),
        f"{prefix}_bytes_per_second": (
            part["size"].sum() / window_seconds
        ),
        f"{prefix}_unique_addresses": part["address"].nunique(),
        f"{prefix}_mean_entropy": (
            valid_entropy.mean() if not valid_entropy.empty else 0
        ),
        f"{prefix}_mean_interarrival_ms": (
            intervals_ms.mean() if len(intervals_ms) else 0
        ),
    }


def make_feature_vector(streams, window_seconds):
    """Create one combined feature vector from all six streams."""
    vector = {}

    for filename, stream in streams.items():
        prefix = filename.replace(".csv", "")
        vector.update(
            stream_features(stream, window_seconds, prefix)
        )

    vector["window_seconds"] = window_seconds
    return vector


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Loading and validating recording...")
    streams, start_ns = load_recording()

    print("\nTIMESTAMP COVERAGE:")

    for filename, stream in streams.items():
        first = stream["elapsed_s"].min()
        last = stream["elapsed_s"].max()

        print(f"\n{filename}")
        print(f"  First event: {first:.6f} seconds")
        print(f"  Last event: {last:.6f} seconds")

        for window in [1, 5, 30]:
            count = (stream["elapsed_s"] < window).sum()
            print(f"  Events in first {window}s: {count}")

    print("\nTIMESTAMP COVERAGE:")

    for filename, stream in streams.items():
        first = stream["elapsed_s"].min()
        last = stream["elapsed_s"].max()

    print(f"{filename}")
    print(f"  First event: {first:.6f} seconds")
    print(f"  Last event:  {last:.6f} seconds")

    for window in [1, 5, 30]:
        count = (stream["elapsed_s"] < window).sum()
        print(f"  Events in first {window}s: {count}")

    print("\nValidation summary:")
    for filename, stream in streams.items():
        print(f"{filename}: {len(stream):,} events")

    print(f"\nRecording start timestamp (ns): {start_ns}")

    # Check that this recording contains at least 30 seconds.
    latest_elapsed = max(
        stream["elapsed_s"].max()
        for stream in streams.values()
    )

    if latest_elapsed < 30:
        raise ValueError(
            f"Recording only covers {latest_elapsed:.2f} seconds; "
            "cannot create a valid 30-second vector."
        )

    rows = []

    for seconds in WINDOWS:
        vector = make_feature_vector(streams, seconds)
        rows.append(vector)

        print(f"\nFeature vector for first {seconds} second(s):")
        print(pd.Series(vector).to_string())

    output_file = OUTPUT / "first_feature_vectors.csv"
    pd.DataFrame(rows).to_csv(output_file, index=False)

    print(f"\nSaved feature vectors to: {output_file}")


if __name__ == "__main__":
    main()
