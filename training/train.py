"""
training/train.py
-----------------
Churn model training pipeline.

RUN:
    python training/train.py

    # Override defaults via env vars:
    MLFLOW_TRACKING_URI=http://localhost:5000 python training/train.py

WHAT THIS SCRIPT DOES:
    1. Loads data/churn_data.csv
    2. Splits 80% train / 20% test (stratified on churn label)
    3. Trains a RandomForestClassifier (n_estimators=100, max_depth=10)
    4. Logs params, metrics (accuracy, F1, AUC-ROC) to MLflow
    5. Registers the model in the MLflow Model Registry as "churn-model"
       and transitions it to the "Production" stage
    6. Saves the model locally to models/churn_model.pkl via joblib

DEPENDENCIES:
    scikit-learn, pandas, mlflow, joblib  (all in requirements.txt)
"""

import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from mlflow.tracking import MlflowClient

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = Path("data/churn_data.csv")
MODEL_DIR = Path("models")
LOCAL_MODEL_PATH = MODEL_DIR / "churn_model.pkl"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "churn-prediction"
REGISTERED_MODEL_NAME = "churn-model"

TARGET_COLUMN = "churn"
FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_products",
    "support_calls",
    "late_payments",
]

# Hyperparameters
N_ESTIMATORS = 100
MAX_DEPTH = 10
RANDOM_STATE = 42
TEST_SIZE = 0.20


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load churn_data.csv and return features X and label y."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Data file not found: {DATA_PATH}\n"
            "Run first:  python data/generate_data.py"
        )
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    print(f"Loaded {len(df):,} rows from {DATA_PATH}")
    print(f"  Churn rate: {y.mean():.1%}  ({y.sum()} positives / {len(y)} total)")
    return X, y


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    """Fit a RandomForestClassifier on the training split."""
    clf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=-1,        # use all available CPU cores
        class_weight="balanced",  # compensates for the ~20% positive rate
    )
    clf.fit(X_train, y_train)
    return clf


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_model(
    clf: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Compute accuracy, weighted F1, and AUC-ROC on the test split."""
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred, average="weighted"),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }

    print("\nTest-set metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    return metrics


# ---------------------------------------------------------------------------
# Model registry promotion
# ---------------------------------------------------------------------------
def promote_to_production(run_id: str, model_uri: str) -> None:
    """
    Register the logged model in the MLflow Model Registry and
    mark it as the 'production' alias (MLflow 3.x style).

    MLflow 2.9+ deprecates stage-based promotion in favour of aliases:
      'champion'   — the current production model
      'challenger' — a candidate being evaluated
    We use 'champion' (equivalent to the old 'Production' stage).
    """
    client = MlflowClient()

    # Register (creates a new version under the registered model name)
    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )
    version_number = model_version.version
    print(f"\nRegistered '{REGISTERED_MODEL_NAME}' version {version_number}")

    # Set 'champion' alias on this version (MLflow 3.x recommended approach)
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion",
        version=version_number,
    )
    # Also tag the version so dashboards can filter on stage-like metadata
    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version_number,
        key="stage",
        value="Production",
    )
    print(f"Set alias 'champion' on version {version_number} (stage=Production)")


# ---------------------------------------------------------------------------
# Local artifact save
# ---------------------------------------------------------------------------
def save_local(clf: RandomForestClassifier) -> None:
    """Persist the model to models/churn_model.pkl using joblib."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, LOCAL_MODEL_PATH)
    size_kb = LOCAL_MODEL_PATH.stat().st_size / 1024
    print(f"\nLocal model saved: {LOCAL_MODEL_PATH}  ({size_kb:.1f} KB)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 60)
    print("Churn Model Training Pipeline")
    print("=" * 60)

    # 1. Configure MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"\nMLflow tracking URI : {MLFLOW_TRACKING_URI}")
    print(f"MLflow experiment   : {EXPERIMENT_NAME}")

    # 2. Load data
    print("\n[1/5] Loading data ...")
    X, y = load_data()

    # 3. Train/test split — stratified to preserve the ~20% churn rate in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"\n[2/5] Split: {len(X_train):,} train rows / {len(X_test):,} test rows")

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"\nMLflow run ID: {run_id}")

        # 4. Log hyperparameters
        params = {
            "n_estimators": N_ESTIMATORS,
            "max_depth": MAX_DEPTH,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "class_weight": "balanced",
        }
        mlflow.log_params(params)
        print(f"\n[3/5] Logged params: {params}")

        # 5. Train
        print("\n[4/5] Training RandomForestClassifier ...")
        clf = train_model(X_train, y_train)

        # 6. Evaluate and log metrics
        metrics = evaluate_model(clf, X_test, y_test)
        mlflow.log_metrics(metrics)

        # 7. Log model to MLflow and register in Model Registry
        # Use save_model + log_artifacts to stay compatible with MLflow 2.x servers
        # (mlflow.sklearn.log_model in 3.x calls /logged-models which 2.x doesn't have)
        print("\n[5/5] Logging model artifact and registering ...")
        artifact_path = "random_forest"
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_local_path = os.path.join(tmp_dir, "model")
            signature = mlflow.models.infer_signature(X_train, clf.predict(X_train))
            mlflow.sklearn.save_model(
                sk_model=clf,
                path=model_local_path,
                signature=signature,
            )
            mlflow.log_artifacts(model_local_path, artifact_path=artifact_path)

        model_uri = f"runs:/{run_id}/{artifact_path}"
        promote_to_production(run_id, model_uri)

    # 8. Save locally with joblib (for serving/main.py to load without MLflow)
    save_local(clf)

    print("\n" + "=" * 60)
    print("Training complete.")
    print(f"  MLflow UI  : {MLFLOW_TRACKING_URI}")
    print(f"  Local model: {LOCAL_MODEL_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
