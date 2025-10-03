.PHONY: up down build init-vectorstore

up:
	docker compose up -d

down:
	docker compose down

build:
	docker compose build

init-vectorstore:
	docker compose up -d qdrant
	docker compose run --rm api uv run python -m app.vector_dbs.init_vectorstore all
