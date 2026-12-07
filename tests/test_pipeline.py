"""Unit tests for model_pipeline.py (run with: pytest --cov=model_pipeline)."""

import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import model_pipeline as mp  # noqa: E402

TRAIN = os.path.join(ROOT, "adult.data")
TEST = os.path.join(ROOT, "adult.test")


# ---------- shared fixtures (computed once for all tests) ----------
@pytest.fixture(scope="module")
def data():
    return mp.prepare_data(TRAIN, TEST)


@pytest.fixture(scope="module")
def model(data):
    X_train, _, y_train, _ = data
    return mp.train_model(X_train, y_train)


# ---------- data loading and cleaning ----------
def test_load_data():
    train, test = mp.load_data(TRAIN, TEST)
    assert list(train.columns) == mp.COLUMNS
    assert len(train) > 30000 and len(test) > 16000


def test_clean_train_removes_duplicates_and_impossible_rows():
    df = pd.DataFrame(
        {
            "sex": ["Female", "Male", "Male", "Male"],
            "relationship": ["Husband", "Wife", "Husband", "Husband"],
        }
    )
    cleaned = mp.clean_train(df)
    assert len(cleaned) == 1  # 2 impossible rows removed + 1 duplicate removed


def test_transform_features_and_target():
    raw = pd.DataFrame(
        [
            [
                30,
                "?",
                1,
                "HS",
                9,
                "Married-civ-spouse",
                "?",
                "Husband",
                "White",
                "Male",
                5000,
                0,
                40,
                "?",
                ">50K.",
            ]
        ],
        columns=mp.COLUMNS,
    )
    out = mp.transform(raw, mode_country="United-States")
    assert out.loc[0, "income"] == 1  # ">50K." -> 1
    assert out.loc[0, "has_capital_gain"] == 1
    assert out.loc[0, "lives_with_spouse"] == 1
    for col in ["fnlwgt", "education", "marital-status"]:
        assert col not in out.columns


def test_prepare_data(data):
    X_train, X_test, y_train, y_test = data
    assert X_train.isna().sum().sum() == 0  # no missing values
    assert list(X_train.columns) == list(X_test.columns)  # same columns
    assert set(y_train.unique()) == {0, 1}  # binary target
    assert "fnlwgt" not in X_train.columns  # dropped column


# ---------- model ----------
def test_train_model(model):
    assert model.n_estimators == 200 and model.max_depth == 15


def test_train_model_balanced(data):
    X_train, _, y_train, _ = data
    balanced = mp.train_model(X_train.head(500), y_train.head(500), balanced=True)
    assert balanced.class_weight == "balanced"


def test_evaluate_model(model, data):
    _, X_test, _, y_test = data
    metrics = mp.evaluate_model(model, X_test, y_test)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert metrics["accuracy"] > 0.85  # quality gate
    assert metrics["roc_auc"] > 0.90


def test_save_and_load_model(model, data, tmp_path):
    _, X_test, _, _ = data
    path = tmp_path / "model.joblib"
    mp.save_model(model, path)
    reloaded = mp.load_model(path)
    assert (reloaded.predict(X_test) == model.predict(X_test)).all()


# ---------- MLflow ----------
def test_save_confusion_matrix(model, data, tmp_path):
    _, X_test, _, y_test = data
    path = mp.save_confusion_matrix(model, X_test, y_test, str(tmp_path / "cm.png"))
    assert os.path.getsize(path) > 0


def test_log_to_mlflow(model, data, tmp_path, monkeypatch):
    import mlflow

    _, X_test, _, y_test = data
    monkeypatch.chdir(tmp_path)  # test runs/artifacts go to a temporary folder
    monkeypatch.setattr(mp, "MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'test.db'}")
    metrics = {"accuracy": 0.9, "f1": 0.7}

    run_id = mp.log_to_mlflow(model, metrics, X_test, y_test)

    run = mlflow.get_run(run_id)
    assert run.data.params["n_estimators"] == "200"
    assert run.data.metrics["accuracy"] == 0.9
    versions = mlflow.MlflowClient().search_model_versions(f"name='{mp.REGISTERED_MODEL_NAME}'")
    assert len(versions) == 1  # a model version was registered
    
    
def test_export_registered_model(model, data, tmp_path, monkeypatch):
    _, X_test, _, y_test = data
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mp, "MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'test.db'}")
    mp.log_to_mlflow(model, {"accuracy": 0.9}, X_test, y_test)

    version = mp.export_registered_model(tmp_path / "exported.joblib")

    assert version == 1
    exported = mp.load_model(tmp_path / "exported.joblib")
    assert (exported.predict(X_test.head(20)) == model.predict(X_test.head(20))).all()
