
import pandas as pd
import zipfile
from pathlib import Path

manifest = pd.read_csv("outputs/ransmap_manifest.csv")

streams = [
    "ata_read",
    "ata_write",
    "mem_read",
    "mem_write",
    "mem_readwrite",
    "mem_exec",
]

summary = []

for stream in streams:

    all_entropy = []

    for _, recording in manifest.iterrows():

        folder = Path(recording["recording_path"])

        csv_path = folder / f"{stream}.csv"
        zip_path = folder / f"{stream}.zip"

        if csv_path.exists():

            values = pd.read_csv(
                csv_path,
                header=None,
                usecols=[4],
                skipinitialspace=True
            ).iloc[:, 0]

        elif zip_path.exists():

            with zipfile.ZipFile(zip_path) as archive:

                members = [
                    name for name in archive.namelist()
                    if name.lower().endswith(".csv")
                ]

                if len(members) != 1:
                    raise ValueError(
                        f"Unexpected CSV members: {zip_path}"
                    )

                with archive.open(members[0]) as file:
                    values = pd.read_csv(
                        file,
                        header=None,
                        usecols=[4],
                        skipinitialspace=True
                    ).iloc[:, 0]

        else:
            raise FileNotFoundError(stream)

        all_entropy.extend(
            pd.to_numeric(values, errors="coerce").tolist()
        )

    entropy = pd.Series(all_entropy)

    summary.append({
        "stream": stream,
        "total_events": len(entropy),
        "valid_entropy": int((entropy >= 0).sum()),
        "negative_entropy": int((entropy < 0).sum()),
        "missing_entropy": int(entropy.isna().sum()),
        "minimum": entropy.min(),
        "maximum": entropy.max(),
    })

result = pd.DataFrame(summary)

print("\nENTROPY AVAILABILITY BY STREAM")
print("==============================")
print(result.to_string(index=False))

result.to_csv(
    "outputs/entropy_availability.csv",
    index=False
)

print("\nSaved: outputs/entropy_availability.csv")
