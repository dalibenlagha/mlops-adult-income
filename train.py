"""MLflow Projects entry point: train, evaluate and track one model.

Run through MLflow Projects:
    MLFLOW_TRACKING_URI=sqlite:///mlflow.db mlflow run . --env-manager local \
        --experiment-name adult-income -P max_depth=10
"""

import argparse

from model_pipeline import evaluate_model, log_to_mlflow, prepare_data, save_model, train_model


def main():
    parser = argparse.ArgumentParser(description="Train + track the Adult income model")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=15)
    parser.add_argument("--balanced", default="false", help="true / false")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = prepare_data("adult.data", "adult.test")
    model = train_model(
        X_train,
        y_train,
        balanced=args.balanced.lower() == "true",
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )
    metrics = evaluate_model(model, X_test, y_test)
    save_model(model)
    log_to_mlflow(model, metrics, X_test, y_test)


if __name__ == "__main__":
    main()
