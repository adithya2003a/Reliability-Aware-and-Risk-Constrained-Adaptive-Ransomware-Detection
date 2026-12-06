
import pandas as pd

FEATURE_FILE = "outputs/staged_features.csv"

df = pd.read_csv(FEATURE_FILE)

streams = [
    "ata_read",
    "ata_write",
    "mem_read",
    "mem_write",
    "mem_readwrite",
    "mem_exec",
]

print("\nSTAGE-WISE EVIDENCE COVERAGE")
print("============================")

for stage in [1, 5, 30]:

    stage_df = df[
        df["observation_window_seconds"] == stage
    ]

    print(f"\nObservation window: {stage} second(s)")
    print("-" * 45)

    for stream in streams:

        column = f"{stream}_event_count"

        zero_count = int(
            (stage_df[column] == 0).sum()
        )

        print(
            f"{stream:16} "
            f"Mean events: {stage_df[column].mean():12.2f} "
            f"Zero-event recordings: {zero_count:2}"
        )

print("\n============================")
print("COVERAGE ANALYSIS COMPLETED")
