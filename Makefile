.PHONY: build remove

# Use a portable project name for Docker image/container naming.
COMPOSE_PROJECT_NAME ?= pdf-rag
export COMPOSE_PROJECT_NAME

build:
	docker compose up --build

build_d:
	docker compose up --build -d 

# Stop the services and delete their volumes. This permanently deletes the database.
remove:
	docker compose down --volumes
