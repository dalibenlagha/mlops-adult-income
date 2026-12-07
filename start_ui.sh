#!/usr/bin/env bash
# Atelier 5 - automated command: start Prefect, the MLflow UI and the FastAPI API in the background.
# Usage:  bash start_ui.sh        (from the project folder)
#         bash start_ui.sh stop   (stop all three)
cd "$(dirname "$0")" || exit 1
source venv/bin/activate

if [ "$1" = "stop" ]; then
    pkill -f "prefect server start" && echo "Prefect server stopped"
    pkill -f "mlflow ui" && echo "MLflow UI stopped"
    pkill -f "uvicorn app:app" && echo "FastAPI stopped"
    exit 0
fi

# Prefect server (port 4200), only if it is not already running
if ! pgrep -f "prefect server start" > /dev/null; then
    nohup prefect server start > prefect_server.log 2>&1 &
    echo "Prefect server starting..."
else
    echo "Prefect server already running"
fi
prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api" > /dev/null

# MLflow UI with the SQLite backend (port 5000), only if not already running
if ! pgrep -f "mlflow ui" > /dev/null; then
    nohup mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 \
        > mlflow_ui.log 2>&1 &
    echo "MLflow UI starting..."
else
    echo "MLflow UI already running"
fi

# FastAPI REST API (port 8000), only if a trained model exists and it is not already running
FASTAPI_OK=1
if [ ! -f model.joblib ]; then
    echo "FastAPI not started: no model.joblib yet (run the pipeline first)"
    FASTAPI_OK=0
elif ! pgrep -f "uvicorn app:app" > /dev/null; then
    nohup uvicorn app:app --host 0.0.0.0 --port 8000 > fastapi.log 2>&1 &
    echo "FastAPI starting..."
else
    echo "FastAPI already running"
fi

echo ""
echo "=============== OPEN IN FIREFOX (wait ~15 seconds) ==============="
echo "  Prefect dashboard  (pipeline, tasks)    : http://127.0.0.1:4200"
echo "  MLflow UI          (runs, versions)     : http://127.0.0.1:5000"
if [ "$FASTAPI_OK" = "1" ]; then
    echo "  FastAPI / Swagger  (predictions API)    : http://127.0.0.1:8000/docs"
fi
echo "=================================================================="
echo "Run the pipeline : python pipeline_prefect.py --flow all"
echo "Stop everything  : bash start_ui.sh stop"
