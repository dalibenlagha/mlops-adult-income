# Small Linux with Python 3.10 (same version as the venv)
FROM python:3.10-slim

# Work folder inside the container
WORKDIR /app

# No .pyc files, show logs directly
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Install the libraries first (this layer is cached)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy only what the API needs: the code and the trained model
COPY model_pipeline.py app.py model.joblib ./

# FastAPI port
EXPOSE 8000

# Command run when the container starts
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
