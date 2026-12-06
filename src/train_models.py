
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
)

from xgboost import XGBClassifier


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FEATURE_FILE = Path("outputs/staged_features.csv")
SPLIT_FILE = Path("outputs/dataset_split.csv")

OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")

STAGES = [1, 5, 30]
RANDOM_SEED = 42

FEATURE_SUFFIXES = [
    "_event_count",
    "_recorded_size_sum",
    "_size_sum_per_second",
    "_unique_addresses",
    "_mean_entropy",
    "_mean_interarrival_ms",
]

LOG_SUFFIXES = [
    "_event_count",
    "_recorded_size_sum",
    "_size_sum_per_second",
    "_unique_addresses",
]


# --------------------------------------------------
# FEATURE PREPARATION
# --------------------------------------------------

def get_feature_columns(df):

    return [
        column
        for column in df.columns
        if any(
            column.endswith(suffix)
            for suffix in FEATURE_SUFFIXES
        )
    ]


def transform_log_features(df, columns):

    result = df[columns].copy()

    for column in columns:

        if any(
            column.endswith(suffix)
            for suffix in LOG_SUFFIXES
        ):

            if (result[column].dropna() < 0).any():
                raise ValueError(
                    f"Negative value found in {column}"
                )

            result[column] = np.log1p(result[column])

    return result


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def calculate_metrics(y_true, y_pred, probabilities):

    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "pr_auc": average_precision_score(
            y_true, probabilities
        ),

        "confusion_matrix": confusion_matrix(
            y_true, y_pred
        ).tolist(),
    }


# --------------------------------------------------
# MAIN TRAINING
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    print("Loading feature data...")

    features = pd.read_csv(FEATURE_FILE)
    splits = pd.read_csv(SPLIT_FILE)

    data = features.merge(
        splits[["recording_id", "split"]],
        on="recording_id",
        how="left",
        validate="many_to_one",
    )

    if data["split"].isna().any():
        raise ValueError(
            "Some recordings have no dataset split."
        )

    all_predictions = []
    validation_results = []

    for stage in STAGES:

        print("\n" + "=" * 45)
        print(f"OBSERVATION STAGE: {stage} SECONDS")
        print("=" * 45)

        stage_data = data[
            data["observation_window_seconds"] == stage
        ].copy()

        train = stage_data[
            stage_data["split"] == "train"
        ].copy()

        validation = stage_data[
            stage_data["split"] == "validation"
        ].copy()

        test = stage_data[
            stage_data["split"] == "test"
        ].copy()

        print("Training recordings:", len(train))
        print("Validation recordings:", len(validation))
        print("Testing recordings:", len(test))

        feature_columns = get_feature_columns(
            stage_data
        )

        # Transform skewed features.
        X_train_raw = transform_log_features(
            train, feature_columns
        )

        # Remove columns that are entirely missing
        # in the training data.
        usable_columns = [
            column
            for column in feature_columns
            if X_train_raw[column].notna().any()
        ]

        print("Usable features:", len(usable_columns))

        X_train_raw = X_train_raw[usable_columns]

        X_validation_raw = transform_log_features(
            validation, usable_columns
        )

        X_test_raw = transform_log_features(
            test, usable_columns
        )

        # Fit imputation using training data only.
        imputer = SimpleImputer(
            strategy="median"
        )

        X_train = imputer.fit_transform(
            X_train_raw
        )

        X_validation = imputer.transform(
            X_validation_raw
        )

        X_test = imputer.transform(
            X_test_raw
        )

        y_train = train["label"].astype(int)

        y_validation = (
            validation["label"].astype(int)
        )

        y_test = test["label"].astype(int)

        # --------------------------------------------------
        # MODELS
        # --------------------------------------------------

        models = {

            "RandomForest": RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),

            "XGBoost": XGBClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=12 / 18,
                eval_metric="logloss",
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbosity=0,
            ),
        }

        # --------------------------------------------------
        # TRAIN AND PREDICT
        # --------------------------------------------------

        for model_name, model in models.items():

            print(f"\nTraining {model_name}...")

            model.fit(
                X_train,
                y_train
            )

            # Validation predictions.
            val_probabilities = (
                model.predict_proba(X_validation)[:, 1]
            )

            val_predictions = (
                val_probabilities >= 0.5
            ).astype(int)

            metrics = calculate_metrics(
                y_validation,
                val_predictions,
                val_probabilities,
            )

            print("\nValidation metrics:")
            print(
                f"Accuracy:  {metrics['accuracy']:.4f}"
            )
            print(
                f"Precision: {metrics['precision']:.4f}"
            )
            print(
                f"Recall:    {metrics['recall']:.4f}"
            )
            print(
                f"F1-score:  {metrics['f1']:.4f}"
            )
            print(
                f"PR-AUC:    {metrics['pr_auc']:.4f}"
            )
            print(
                "Confusion matrix:",
                metrics["confusion_matrix"]
            )

            validation_results.append({
                "stage": stage,
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "pr_auc": metrics["pr_auc"],
                "confusion_matrix": str(
                    metrics["confusion_matrix"]
                ),
            })

            # Save validation and test predictions.
            for split_name, X, split_df in [
                (
                    "validation",
                    X_validation,
                    validation,
                ),
                (
                    "test",
                    X_test,
                    test,
                ),
            ]:

                probabilities = (
                    model.predict_proba(X)[:, 1]
                )

                predictions = (
                    probabilities >= 0.5
                ).astype(int)

                for i in range(len(split_df)):

                    all_predictions.append({
                        "recording_id": (
                            split_df.iloc[i]["recording_id"]
                        ),

                        "split": split_name,

                        "stage": stage,

                        "model": model_name,

                        "true_label": int(
                            split_df.iloc[i]["label"]
                        ),

                        "ransomware_probability": float(
                            probabilities[i]
                        ),

                        "predicted_label": int(
                            predictions[i]
                        ),
                    })

            # Save the model and preprocessing object.
            model_path = (
                MODEL_DIR /
                f"{model_name.lower()}_{stage}s.joblib"
            )

            joblib.dump(
                {
                    "model": model,
                    "imputer": imputer,
                    "feature_columns": usable_columns,
                },
                model_path,
            )

            print("Saved model:", model_path)

    # --------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------

    predictions_df = pd.DataFrame(
        all_predictions
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "model_predictions.csv",
        index=False,
    )

    metrics_df = pd.DataFrame(
        validation_results
    )

    metrics_df.to_csv(
        OUTPUT_DIR / "validation_metrics.csv",
        index=False,
    )

    print("\n" + "=" * 45)
    print("MODEL TRAINING COMPLETED")
    print("=" * 45)

    print("\nValidation results:")

    print(
        metrics_df[
            [
                "stage",
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "pr_auc",
            ]
        ].to_string(index=False)
    )

    print("\nTotal prediction rows:",
          len(predictions_df))

    print("\nSaved:")
    print("outputs/model_predictions.csv")
    print("outputs/validation_metrics.csv")
    print("models/")

    
if __name__ == "__main__":
    main()
