"""Atelier 3: Prefect pipeline for the Adult income project.

Usage:
    python pipeline_prefect.py --flow all        # git pull + install + code checks + ML steps
    python pipeline_prefect.py --flow train      # prepare + train + save (alias: entrainement)
    python pipeline_prefect.py --flow evaluate   # load + evaluate + predict
    python pipeline_prefect.py --flow code       # format + quality + security + tests
"""

import argparse
import subprocess  # nosec B404
import sys

from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from main import evaluate_model, load_model, prepare_data, save_model, train_model

MLFLOW_DB = "sqlite:///mlflow.db"  # where MLflow stores runs + model versions

# Only our project files are formatted / checked (not venv/)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run(cmd, blocking=True):
    """Run a tool with the venv's Python and show its output in Prefect.

    blocking=True  -> the pipeline stops if the tool finds a problem
    blocking=False -> problems are reported as a warning, the pipeline continues
    """
    print("$", " ".join(cmd))
    result = subprocess.run(  # nosec B603
        [sys.executable, "-m", *cmd], capture_output=True, text=True
    )
    output = (result.stdout + result.stderr).strip()
    print(output if output else "OK - no issues found")
    if result.returncode != 0:
        if blocking:
            raise RuntimeError(f"{cmd[0]} failed (exit code {result.returncode})")
        print(f"WARNING: {cmd[0]} reported issues (not blocking)")


# ---------- Tasks: get project + install ----------
@task(name="Recuperation du projet (git pull)")
def git_pull():
    result = subprocess.run(["git", "pull"], capture_output=True, text=True)  # nosec B603 B607
    print((result.stdout + result.stderr).strip())
    if result.returncode != 0:
        raise RuntimeError("git pull failed")


@task(name="Installer les dependances")
def install_dependencies():
    run(["pip", "install", "-q", "-r", "requirements.txt"])


# ---------- Tasks: code checks (2 complementary tools each) ----------
@task(name="Formatage du code")
def format_code():
    run(["isort", "--profile", "black", "--line-length", "100", *PROJECT_FILES])  # sort imports
    run(["black", "--line-length", "100", *PROJECT_FILES])  # code layout


@task(name="Qualite du code")
def check_quality():
    run(["flake8", "--max-line-length", "100", "--extend-ignore", "E203", *PROJECT_FILES])
    run(["mypy", "--ignore-missing-imports", "--no-error-summary", *PROJECT_FILES])  # types


@task(name="Securite du code")
def check_security():
    run(["bandit", "-q", *PROJECT_FILES])  # our own code
    run(["pip_audit", "--progress-spinner", "off"], blocking=False)  # our libraries (CVEs)


@task(name="Tests unitaires")
def run_unit_tests():
    run(["pytest", "-q", "tests", "--cov=model_pipeline", "--cov-report=term-missing"])


# ---------- Tasks: data + model ----------
@task(name="Preparation des donnees", cache_policy=NO_CACHE)
def prepare_task():
    X_train, X_test, y_train, y_test = prepare_data("adult.data", "adult.test")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


@task(name="Entrainement du modele", cache_policy=NO_CACHE)
def train_task(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Sauvegarde du modele", cache_policy=NO_CACHE)
def save_task(model):
    save_model(model)


@task(name="Chargement du modele", cache_policy=NO_CACHE)
def load_task():
    return load_model()


@task(name="Evaluation du modele", cache_policy=NO_CACHE)
def evaluate_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


@task(name="Prediction", cache_policy=NO_CACHE)
def predict_task(model, X_test, n=5):
    preds = model.predict(X_test.head(n))
    labels = [">50K" if p == 1 else "<=50K" for p in preds]
    print(f"Predictions for the first {n} people: {labels}")
    return labels


def save_confusion_matrix(model, X_test, y_test, path="confusion_matrix.png"):
    """Save the confusion matrix as an image (logged in MLflow as an artifact)."""
    import matplotlib

    matplotlib.use("Agg")  # no screen needed
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, display_labels=["<=50K", ">50K"])
    plt.title("Confusion matrix - Random Forest")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


@task(name="Suivi MLflow (tracabilite)", cache_policy=NO_CACHE)
def mlflow_task(model, metrics, X_test, y_test):
    """Record this run in MLflow: parameters, metrics and a new model version."""
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(MLFLOW_DB)
    mlflow.set_experiment("adult-income")
    with mlflow.start_run() as run_info:
        params = model.get_params()
        mlflow.log_params({k: params[k] for k in ["n_estimators", "max_depth", "class_weight"]})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(save_confusion_matrix(model, X_test, y_test))  # plot as artifact
        mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name="adult-income-model",  # creates version 1, 2, 3...
            skops_trusted_types=["sklearn.tree._tree.Tree"],  # our own model, safe to save
        )
    print(f"MLflow run {run_info.info.run_id} logged -> see it with: mlflow ui")


# ---------- Flows ----------
@flow(name="code", log_prints=True)
def code_flow():
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train", log_prints=True)
def train_flow():
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)
    return model


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    _, X_test, _, y_test = prepare_task()
    model = load_task()
    metrics = evaluate_task(model, X_test, y_test)
    predict_task(model, X_test)
    return metrics


@flow(name="all", log_prints=True)
def all_flow():
    git_pull()
    install_dependencies()
    code_flow()
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)
    metrics = evaluate_task(model, X_test, y_test)
    predict_task(model, X_test)
    mlflow_task(model, metrics, X_test, y_test)
    return metrics


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prefect pipeline")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    FLOWS[parser.parse_args().flow]()
