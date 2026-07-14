import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import joblib


def train_updated_model():
    """Train model with 16 features: 11 current + 3 bottleneck + 2 fall"""
    
    # Load data
    csv_path = Path("features/training_dataset_updated.csv")
    if not csv_path.exists():
        print("❌ Error: Run feature_extractor_updated.py first!")
        return
    
    df = pd.read_csv(csv_path)
    print(f"✅ Loaded {len(df)} samples with features: {len(df.columns) - 2}")
    
    # Separate features and labels
    feature_cols = [col for col in df.columns if col not in ["Label", "Video"]]
    X = df[feature_cols].values
    y = df["Label"].values
    
    print(f"📊 Features ({len(feature_cols)}): {feature_cols}")
    print(f"📊 Classes: {np.unique(y)}")
    print(f"📊 Class distribution:\n{df['Label'].value_counts()}\n")
    
    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Setup cross-validation
    outer_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    # Models to compare
    models = {
        "extra_trees": {
            "model": ExtraTreesClassifier(random_state=42),
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [3, 4, 5],
                "min_samples_leaf": [1, 2],
                "max_features": ["sqrt", "log2"]
            }
        },
        "random_forest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [3, 4, 5],
                "min_samples_leaf": [1, 2],
                "max_features": ["sqrt", "log2"]
            }
        },
        "gradient_boosting": {
            "model": GradientBoostingClassifier(random_state=42),
            "params": {
                "n_estimators": [100, 200],
                "learning_rate": [0.01, 0.03],
                "max_depth": [2, 3],
                "subsample": [0.8, 1.0]
            }
        },
        "logistic_regression": {
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "params": {
                "C": [0.1, 1, 10],
                "solver": ["lbfgs", "liblinear"]
            }
        }
    }
    
    results = {}
    best_overall_model = None
    best_overall_score = -np.inf
    
    # Train and evaluate each model
    for model_name, config in models.items():
        print(f"\n{'='*60}")
        print(f"Training {model_name.upper()}")
        print(f"{'='*60}")
        
        cv_scores = []
        
        for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X_scaled, y_encoded)):
            X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
            y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
            
            # GridSearchCV on inner fold
            grid_search = GridSearchCV(
                config["model"],
                config["params"],
                cv=inner_cv,
                scoring="f1_macro",
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            
            # Evaluate on test fold
            score = grid_search.score(X_test, y_test)
            cv_scores.append(score)
            
            print(f"  Fold {fold+1}: Score = {score:.4f}")
            
            # Save best model overall
            if score > best_overall_score:
                best_overall_score = score
                best_overall_model = grid_search.best_estimator_
                best_model_name = model_name
        
        results[model_name] = {
            "scores": cv_scores,
            "mean_score": float(np.mean(cv_scores)),
            "std_score": float(np.std(cv_scores))
        }
        
        print(f"  Mean CV Score: {results[model_name]['mean_score']:.4f} ± {results[model_name]['std_score']:.4f}")
    
    # Save best model
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_model_name.upper()} with score {best_overall_score:.4f}")
    print(f"{'='*60}\n")
    
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    
    # Retrain on full dataset
    print("Retraining on full dataset...")
    best_overall_model.fit(X_scaled, y_encoded)
    
    joblib.dump(best_overall_model, model_dir / "stampede_model_updated.pkl")
    joblib.dump(scaler, model_dir / "feature_scaler_updated.pkl")
    joblib.dump(encoder, model_dir / "label_encoder_updated.pkl")
    
    # Save feature columns
    with open(model_dir / "feature_columns_updated.txt", "w") as f:
        f.write("\n".join(feature_cols))
    
    # Save report
    report = {
        "model": best_model_name,
        "best_score": float(best_overall_score),
        "cv_scores": results,
        "feature_columns": feature_cols,
        "classes": list(encoder.classes_),
        "num_samples": len(df),
        "class_distribution": df["Label"].value_counts().to_dict()
    }
    
    with open(model_dir / "model_report_updated.json", "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"✅ Model saved to: {model_dir / 'stampede_model_updated.pkl'}")
    print(f"✅ Report saved to: {model_dir / 'model_report_updated.json'}")


if __name__ == "__main__":
    train_updated_model()