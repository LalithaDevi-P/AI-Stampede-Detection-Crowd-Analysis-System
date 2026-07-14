import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


CSV_PATH = "features/training_dataset_normalized.csv"
MODEL_PATH = "models/final_stampede_model.pkl"
ENCODER_PATH = "models/final_label_encoder.pkl"
REPORT_PATH = "models/final_model_report.json"

FEATURE_COLUMNS = [
    "AvgOccupancy",
    "MaxOccupancy",
    "HighDensityRatio",
    "MildSurgeRate",
    "ModerateSurgeRate",
    "SevereSurgeRate",
    "OpposingRate",
    "AvgOpposingAngle",
    "ModerateTurbulenceRate",
    "HighTurbulenceRate",
    "AvgVariance",
]


def build_candidates():
    return {
        "logistic_regression": {
            "estimator": Pipeline([
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=42,
                    ),
                ),
            ]),
            "params": {
                "model__C": [0.05, 0.1, 0.3, 1.0, 3.0, 10.0],
                "model__solver": ["lbfgs"],
            },
        },
        "random_forest": {
            "estimator": RandomForestClassifier(
                class_weight="balanced",
                random_state=42,
            ),
            "params": {
                "n_estimators": [200, 400],
                "max_depth": [2, 4, None],
                "min_samples_leaf": [1, 3, 5],
                "max_features": ["sqrt", None],
            },
        },
        "extra_trees": {
            "estimator": ExtraTreesClassifier(
                class_weight="balanced",
                random_state=42,
            ),
            "params": {
                "n_estimators": [200, 400],
                "max_depth": [2, 4, None],
                "min_samples_leaf": [1, 3, 5],
                "max_features": ["sqrt", None],
            },
        },
        "gradient_boosting": {
            "estimator": GradientBoostingClassifier(random_state=42),
            "params": {
                "n_estimators": [50, 100],
                "learning_rate": [0.03, 0.1],
                "max_depth": [1, 2],
                "subsample": [0.8, 1.0],
            },
        },
    }


def load_dataset():
    df = pd.read_csv(CSV_PATH)
    missing = [column for column in FEATURE_COLUMNS if column not in df.columns]

    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    X = df[FEATURE_COLUMNS]
    y = df["Label"]

    return df, X, y


def evaluate_candidate(name, candidate, X, y_encoded, encoder):
    search_cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42,
    )
    outer_cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42,
    )

    grid = GridSearchCV(
        candidate["estimator"],
        candidate["params"],
        scoring="f1_macro",
        cv=search_cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X, y_encoded)

    predictions = cross_val_predict(
        grid.best_estimator_,
        X,
        y_encoded,
        cv=outer_cv,
        n_jobs=-1,
    )

    report = classification_report(
        y_encoded,
        predictions,
        target_names=encoder.classes_,
        output_dict=True,
        zero_division=0,
    )

    return {
        "name": name,
        "accuracy": accuracy_score(y_encoded, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_encoded, predictions),
        "macro_f1": f1_score(y_encoded, predictions, average="macro"),
        "weighted_f1": f1_score(y_encoded, predictions, average="weighted"),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_encoded, predictions).tolist(),
        "best_params": grid.best_params_,
        "search_cv_macro_f1": float(grid.best_score_),
    }


def fit_final_model(candidate, X, y_encoded):
    final_cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42,
    )

    grid = GridSearchCV(
        candidate["estimator"],
        candidate["params"],
        scoring="f1_macro",
        cv=final_cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X, y_encoded)

    return grid.best_estimator_, grid.best_params_, grid.best_score_


def main():
    os.makedirs("models", exist_ok=True)

    df, X, y = load_dataset()
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    candidates = build_candidates()

    print("\nDataset Summary")
    print("---------------")
    print(f"Rows: {len(df)}")
    print(f"Features: {len(FEATURE_COLUMNS)}")
    print("\nClass counts:")
    print(y.value_counts().to_string())

    results = []

    print("\nComparing candidate models...")

    for name, candidate in candidates.items():
        result = evaluate_candidate(
            name,
            candidate,
            X,
            y_encoded,
            encoder,
        )
        results.append(result)

        print(
            f"{name}: "
            f"accuracy={result['accuracy']:.3f}, "
            f"balanced_accuracy={result['balanced_accuracy']:.3f}, "
            f"macro_f1={result['macro_f1']:.3f}"
        )

    best_result = max(
        results,
        key=lambda item: (
            item["macro_f1"],
            item["balanced_accuracy"],
            item["accuracy"],
        ),
    )
    best_candidate = candidates[best_result["name"]]

    print("\nBest model:")
    print(best_result["name"])

    best_model, best_params, best_cv_score = fit_final_model(
        best_candidate,
        X,
        y_encoded,
    )

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {
            "csv_path": CSV_PATH,
            "rows": int(len(df)),
            "feature_columns": FEATURE_COLUMNS,
            "class_counts": {
                label: int(count)
                for label, count in y.value_counts().items()
            },
        },
        "selection_metric": "macro_f1",
        "best_model": best_result["name"],
        "best_params": best_params,
        "best_refit_cv_macro_f1": float(best_cv_score),
        "comparison": results,
        "label_mapping": {
            label: int(index)
            for index, label in enumerate(encoder.classes_)
        },
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nSaved:")
    print(MODEL_PATH)
    print(ENCODER_PATH)
    print(REPORT_PATH)

    print("\nBest repeated-CV report:")
    print(json.dumps(
        {
            "accuracy": round(best_result["accuracy"], 4),
            "balanced_accuracy": round(best_result["balanced_accuracy"], 4),
            "macro_f1": round(best_result["macro_f1"], 4),
            "weighted_f1": round(best_result["weighted_f1"], 4),
            "confusion_matrix": best_result["confusion_matrix"],
        },
        indent=2,
    )
    )


if __name__ == "__main__":
    main()
