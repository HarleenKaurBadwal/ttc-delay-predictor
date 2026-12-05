.PHONY: install synthetic ingest dbt train pipeline pipeline-synthetic serve test lint docker-up

install:            ## install dev dependencies
	pip install -r requirements-dev.txt

ingest:             ## download real TTC + weather data
	python -m ttc.ingest

synthetic:          ## generate offline synthetic data
	python -m ttc.ingest --synthetic

dbt:                ## build dbt models and run data-quality tests
	TTC_DATA_DIR=$(CURDIR)/data TTC_DUCKDB_PATH=$(CURDIR)/data/warehouse.duckdb \
	  dbt build --project-dir dbt --profiles-dir dbt

train:              ## train + compare models
	python -m ttc.train

pipeline:           ## ingest (real data) -> dbt -> train
	python -m ttc.pipeline

pipeline-synthetic: ## same, on synthetic data
	python -m ttc.pipeline --synthetic

serve:              ## run the API + dashboard on :8000
	uvicorn api.main:app --reload --port 8000

test:
	pytest -q

lint:
	ruff check .

docker-up:
	docker compose up --build
