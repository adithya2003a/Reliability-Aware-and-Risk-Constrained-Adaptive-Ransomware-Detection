
import pandas as pd
import numpy as np

from pathlib import Path


PREDICTION_FILE = Path(
    "outputs/model_predictions.csv"
)

OUTPUT_FILE = Path(
    "outputs/stability_scores.csv"
)

STAGES = [1, 5, 30]


def main():

    print("Loading model predictions...")

    predictions = pd.read_csv(
        PREDICTION_FILE
    )

    required_columns = [
        "recording_id",
        "split",
        "stage",
        "model",
        "true_label",
        "ransomware_probability",
    ]

    for column in required_columns:

        if column not in predictions.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    # Ensure probabilities are valid.
    probabilities = predictions[
        "ransomware_probability"
    ]

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    # Each recording/model/split should have
    # exactly one prediction at each stage.
    group_columns = [
        "recording_id",
        "split",
        "model",
        "true_label",
    ]

    stage_counts = predictions.groupby(
        group_columns
    )["stage"].nunique()

    if not (stage_counts == 3).all():

        raise ValueError(
            "Some recordings do not have all 3 stages."
        )

    # Convert stage predictions into columns:
    # p1, p5, p30.
    wide = predictions.pivot(
        index=group_columns,
        columns="stage",
        values="ransomware_probability",
    )

    wide.columns.name = None

    if not all(
        stage in wide.columns
        for stage in STAGES
    ):

        raise ValueError(
            "Missing one or more observation stages."
        )

    p1 = wide[1]
    p5 = wide[5]
    p30 = wide[30]

    # Prediction change between consecutive stages.
    change_1_to_5 = abs(p5 - p1)

    change_5_to_30 = abs(p30 - p5)

    # Stability at 5 seconds.
    stability_5 = (
        1 - change_1_to_5
    )

    # Stability at 30 seconds.
    stability_30 = (
        1 - (
            change_1_to_5
            + change_5_to_30
        ) / 2
    )

    # At 1 second, no previous prediction exists.
    stability_1 = pd.Series(
        np.nan,
        index=wide.index,
    )

    stability_wide = pd.DataFrame({
        "stability_1s": stability_1,
        "stability_5s": stability_5,
        "stability_30s": stability_30,
    })

    # Convert stability scores into stage rows.
    stability_long = stability_wide.reset_index()

    stability_long = stability_long.melt(
        id_vars=group_columns,
        var_name="stability_stage",
        value_name="stability",
    )

    stability_long["stage"] = (
        stability_long["stability_stage"]
        .str.extract(r"(\d+)")
        .astype(int)
    )

    stability_long = stability_long.drop(
        columns=["stability_stage"]
    )

    # Attach the stability score to each prediction.
    result = predictions.merge(
        stability_long,
        on=group_columns + ["stage"],
        how="left",
        validate="one_to_one",
    )

    # Save results.
    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nSTABILITY CALCULATION COMPLETED")
    print("==============================")

    print("Total prediction rows:", len(result))

    print("\nStability scores by stage:")

    summary = result.groupby(
        ["split", "model", "stage"]
    )["stability"].agg(
        ["count", "mean", "min", "max"]
    )

    print(summary.to_string())

    print("\nMissing stability scores:")

    print(
        result.groupby("stage")[
            "stability"
        ].apply(
            lambda values: values.isna().sum()
        )
    )

    print("\nSaved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
