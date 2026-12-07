"""Atelier 3: Prefect pipeline for the Adult income project.

Usage:
    python pipeline_prefect.py --flow all        # git pull + install + code checks + ML steps
    python pipeline_prefect.py --flow train      # prepare + train + save (alias: entrainement)
    python pipeline_prefect.py --flow evaluate   # load + evaluate + predict
    python pipeline_prefect.py --flow code       # format + quality + security + tests
    python pipeline_prefect.py --flow cd         # MLflow model -> docker build -> push -> run
    python pipeline_prefect.py --flow full       # all (CI) then cd (CD)
"""

import argparse
import subprocess  # nosec B404
import sys
import time
import urllib.request

from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from main import evaluate_model, load_model, prepare_data, save_model, train_model
from model_pipeline import export_registered_model, log_to_mlflow

# Only our project files are formatted / checked (not venv/)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]

# Docker (Atelier 6)
IMAGE = "mohamedali_benlagha_4dasi7_mlops"  # local image name required by the atelier
HUB_IMAGE = f"dalibenlagha/{IMAGE}:latest"  # same image, named for Docker Hub
CONTAINER = "adult-api"  # name of the running API container
API_URL = "http://127.0.0.1:8000/"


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


def docker(*args):
    """Run a docker command, show its output, stop the pipeline if it fails."""
    print("$ docker", " ".join(args))
    result = subprocess.run(["docker", *args], capture_output=True, text=True)  # nosec B603 B607
    output = (result.stdout + result.stderr).strip()
    print(output[-3000:])  # last lines only (build/push logs are long)
    if result.returncode != 0:
        raise RuntimeError(f"docker {args[0]} failed (exit code {result.returncode})")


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


@task(name="Suivi MLflow (tracabilite)", cache_policy=NO_CACHE)
def mlflow_task(model, metrics, X_test, y_test):
    """Record this run in MLflow (code in model_pipeline.py)."""
    return log_to_mlflow(model, metrics, X_test, y_test)


# ---------- Tasks: Docker / CD (Atelier 6) ----------
@task(name="Export du modele MLflow", cache_policy=NO_CACHE)
def export_model_task():
    """Latest version from the MLflow Registry -> model.joblib (copied into the image)."""
    return export_registered_model()


@task(name="Docker build")
def docker_build():
    docker("build", "-t", IMAGE, ".")


@task(name="Docker push (Docker Hub)", retries=3, retry_delay_seconds=10)
def docker_push():
    """retries=3: a slow connection can time out, Prefect retries automatically."""
    docker("tag", IMAGE, HUB_IMAGE)
    docker("push", HUB_IMAGE)


@task(name="Docker run (deploiement)")
def docker_run():
    """Replace the old API container with the new one, then check that it answers."""
    # free port 8000 (API started by start_ui.sh), then remove the old container (ok if none)
    subprocess.run(["pkill", "-f", "uvicorn app:app"], capture_output=True)  # nosec B603 B607
    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)  # nosec B603 B607
    docker("run", "-d", "-p", "8000:8000", "--name", CONTAINER, IMAGE)
    for _ in range(30):  # wait up to 30 s for the API to start
        try:
            with urllib.request.urlopen(API_URL) as response:  # nosec B310
                print(f"API is up at {API_URL}docs -> {response.read().decode()}")
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError("The API container did not answer")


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


@flow(name="cd", log_prints=True)
def cd_flow():
    version = export_model_task()
    docker_build()
    docker_push()
    docker_run()
    print(f"Deployed: MLflow model version {version} -> {HUB_IMAGE}")


@flow(name="full", log_prints=True)
def full_flow():
    all_flow()  # CI: checks + train + evaluate + MLflow
    cd_flow()  # CD: build + push + deploy


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "cd": cd_flow,
    "full": full_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prefect pipeline")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    FLOWS[parser.parse_args().flow]()
