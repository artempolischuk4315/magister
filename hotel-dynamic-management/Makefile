.PHONY: install train train-ensemble serve dashboard mlflow docker-up docker-down test clean simulate demo

# Встановлення залежностей
install:
	pip install -r requirements.txt

# Завантаження датасету (потрібен Kaggle API token)
download-data:
	python scripts/download_data.py

# Повний ML pipeline: preprocessing -> RF -> LSTM -> evaluate
train:
	python scripts/train_pipeline.py

# Тренування MPT6 Ensemble (6 моделей + MPT ваги)
train-ensemble:
	python scripts/train_ensemble.py --with-otb

# Запуск FastAPI сервера
serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Запуск Streamlit Dashboard
dashboard:
	streamlit run src/dashboard/app.py --server.port 8501

# Запуск MLflow UI
mlflow:
	mlflow ui --host 0.0.0.0 --port 5000

# Docker Compose
docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

# Тести
test:
	pytest tests/ -v

# Pre-compute simulation data для дашборду Revenue Manager
simulate:
	python3 scripts/run_simulation.py

# Повна підготовка до демо: ensemble + simulation + dashboard
demo: simulate
	streamlit run src/dashboard/app.py --server.port 8501

# Очищення артефактів
clean:
	rm -rf mlruns/ models/best_model/*.keras models/best_model/*.joblib
	rm -rf data/processed/*.parquet data/splits/*.parquet
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
