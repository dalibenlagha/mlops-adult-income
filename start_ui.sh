#!/usr/bin/env bash
# Atelier 5 - automated command: start the Prefect server and the MLflow UI in the background.
# Usage:  bash start_ui.sh        (from the project folder)
#         bash start_ui.sh stop   (stop both)
cd "$(dirname "$0")" || exit 1
source venv/bin/activate

if [ "$1" = "stop" ]; then
    pkill -f "prefect server start" && echo "Prefect server stopped"
    pkill -f "mlflow ui" && echo "MLflow UI stopped"
    exit 0
fi

# Prefect server (port 4200), only if it is not already running
if ! pgrep -f "prefect server start" > /dev/null; then
    nohup prefect server start > prefect_server.log 2>&1 &
    echo "Prefect server starting  -> http://127.0.0.1:4200  (log: prefect_server.log)"
else
    echo "Prefect server already running -> http://127.0.0.1:4200"
fi
prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api" > /dev/null

# MLflow UI with the SQLite backend (port 5000), only if not already running
if ! pgrep -f "mlflow ui" > /dev/null; then
    nohup mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 \
        > mlflow_ui.log 2>&1 &
    echo "MLflow UI starting       -> http://127.0.0.1:5000  (log: mlflow_ui.log)"
else
    echo "MLflow UI already running -> http://127.0.0.1:5000"
fi

echo "Now run the pipeline:  python pipeline_prefect.py --flow all"
