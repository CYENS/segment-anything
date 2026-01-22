# SAM3 Image Service

Typed, queued image segmentation service using FastAPI + Celery + Redis + SQLite.

## Requirements

- Python env with CUDA-enabled PyTorch
- Redis (host or container)
- SAM3 code available in this repo root (imports: `sam3.*`)

## Install Python deps

```bash
pip install fastapi uvicorn sqlmodel celery redis python-multipart pillow numpy
```

## Environment variables

```bash
export REDIS_URL=redis://localhost:6379/0
export SAM3_DATA_DIR=service_data
export SAM3_DB_PATH=service_data/db.sqlite
export SAM3_DEVICE=cuda
export SAM3_CHECKPOINT=/path/to/sam3_checkpoint.pth
```

## Run Redis

Example (local):

```bash
redis-server
```

## Start the worker (one per GPU)

```bash
celery -A service.tasks.celery_app worker -l info
```

## Start the API

```bash
uvicorn service.app:app --host 0.0.0.0 --port 8000
```

## API

- `POST /tasks/image` (multipart: `image`, `prompt`)
- `GET /tasks/{id}`
- `GET /tasks/{id}/mask`

## Example request

```bash
curl -F "prompt=a black dog" -F "image=@/path/to/image.jpg" http://localhost:8000/tasks/image
```
