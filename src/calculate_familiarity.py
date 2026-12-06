
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


FEATURE_FILE = Path("outputs/staged_features.csv")
SPLIT_FILE = Path("outputs/dataset_split.csv")
OUTPUT_FILE = Path("outputs/familiarity_scores.csv")

STAGES = [1, 5, 30]

# These features are non-negative and often skewed.
LOG_FEATURE_SUFFIXES = [
    "_event_count",
    "_recorded_size_sum",
    "_size_sum_per_second",
    "_unique_addresses",
]

# Identify behavioural feature columns only.
FEATURE_SUFFIXES = [
    "_event_count",
    "_recorded_size_sum",
    "_size_sum_per_second",
    "_unique_addresses",
    "_mean_entropy",
    "_mean_interarrival_ms",
]


def transform_features(data, feature_columns):

    transformed = data[feature_columns].copy()

    for column in feature_columns:

        if any(
            column.endswith(suffix)
            for suffix in LOG_FEATURE_SUFFIXES
        ):
            if (transformed[column].dropna() < 0).any():
                raise ValueError(
                    f"Negative value in {column}"
                )

            transformed[column] = np.log1p(
                transformed[column]
            )

    return transformed


def calculate_familiarity():

    features = pd.read_csv(FEATURE_FILE)
    splits = pd.read_csv(SPLIT_FILE)

    # Attach recording-level split information.
    data = features.merge(
        splits[["recording_id", "split"]],
        on="recording_id",
        how="left",
        validate="many_to_one",
    )

    if data["split"].isna().any():
        raise ValueError(
            "Some recordings do not have a dataset split."
        )

    if len(data) != 150:
        raise ValueError(
            f"Expected 150 feature rows, got {len(data)}"
        )

    feature_columns = [
        column
        for column in data.columns
        if any(
            column.endswith(suffix)
            for suffix in FEATURE_SUFFIXES
        )
    ]

    if not feature_columns:
        raise ValueError("No behavioural features found.")

    data["familiarity"] = np.nan
    stage_summaries = []

    for stage in STAGES:

        print(f"\nProcessing {stage}-second stage...")

        stage_data = data[
            data["observation_window_seconds"] == stage
        ]

        train = stage_data[
            stage_data["split"] == "train"
        ]

        validation = stage_data[
            stage_data["split"] == "validation"
        ]

        test = stage_data[
            stage_data["split"] == "test"
        ]

        if len(train) != 30:
            raise ValueError(
                f"Expected 30 training rows at stage {stage}"
            )

        # Use training data to identify usable columns.
        train_raw = transform_features(
            train, feature_columns
        )

        medians = train_raw.median()

        usable_columns = medians[
            medians.notna()
        ].index.tolist()

        if not usable_columns:
            raise ValueError(
                "No usable features in training data."
            )

        print(
            "Usable features:",
            len(usable_columns)
        )

        # Impute using training medians only.
        train_imputed = train_raw[
            usable_columns
        ].fillna(medians[usable_columns])

        validation_imputed = transform_features(
            validation, usable_columns
        ).fillna(medians[usable_columns])

        test_imputed = transform_features(
            test, usable_columns
        ).fillna(medians[usable_columns])

        # Fit scaling using training data only.
        scaler = StandardScaler()

        X_train = scaler.fit_transform(
            train_imputed
        )

        X_validation = scaler.transform(
            validation_imputed
        )

        X_test = scaler.transform(
            test_imputed
        )

        # Calculate leave-one-out distances for training.
        neighbour_model = NearestNeighbors(
            n_neighbors=2,
            metric="euclidean",
        )

        neighbour_model.fit(X_train)

        train_distances, _ = (
            neighbour_model.kneighbors(X_train)
        )

        train_loo_distances = train_distances[:, 1]

        # Use typical training distance as the reference scale.
        positive_distances = train_loo_distances[
            train_loo_distances > 0
        ]

        if len(positive_distances) > 0:
            reference_scale = float(
                np.median(positive_distances)
            )
        else:
            reference_scale = 1.0

        # Compute nearest-training-neighbour distances.
        validation_model = NearestNeighbors(
            n_neighbors=1,
            metric="euclidean",
        )

        validation_model.fit(X_train)

        validation_distances, _ = (
            validation_model.kneighbors(X_validation)
        )

        test_distances, _ = (
            validation_model.kneighbors(X_test)
        )

        # Convert distances into familiarity scores.
        train_scores = np.exp(
            -train_loo_distances / reference_scale
        )

        validation_scores = np.exp(
            -validation_distances[:, 0] / reference_scale
        )

        test_scores = np.exp(
            -test_distances[:, 0] / reference_scale
        )

        data.loc[train.index, "familiarity"] = train_scores

        data.loc[
            validation.index, "familiarity"
        ] = validation_scores

        data.loc[
            test.index, "familiarity"
        ] = test_scores

        stage_summaries.append({
            "stage": stage,
            "usable_features": len(usable_columns),
            "reference_distance": reference_scale,
            "train_mean": train_scores.mean(),
            "validation_mean": validation_scores.mean(),
            "test_mean": test_scores.mean(),
        })

        print("Training rows:", len(train))
        print("Validation rows:", len(validation))
        print("Testing rows:", len(test))
        print("Reference distance:", reference_scale)

    # Save results.
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nFAMILIARITY SUMMARY")
    print("===================")

    summary = pd.DataFrame(stage_summaries)

    print(summary.to_string(index=False))

    print("\nScore range:")
    print(
        data["familiarity"].describe()
    )

    print(
        "\nMissing familiarity scores:",
        data["familiarity"].isna().sum()
    )

    print("\nSaved:", OUTPUT_FILE.resolve())


if __name__ == "__main__":
    calculate_familiarity()
