from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from .config import get_settings
from .db import Task, TaskStatus, get_engine, get_session
from .schemas import TaskResponse, TaskSubmitResponse
from .tasks import process_image

settings = get_settings()
app = FastAPI(title="SAM3 Image Service")


@app.on_event("startup")
def _startup() -> None:
    get_engine()
    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.data_dir, "inputs").mkdir(parents=True, exist_ok=True)
    Path(settings.data_dir, "outputs").mkdir(parents=True, exist_ok=True)


@app.post("/tasks/image", response_model=TaskSubmitResponse)
def submit_image_task(
    prompt: str = Form(...),
    image: UploadFile = File(...),
) -> TaskSubmitResponse:
    task_id = uuid4().hex
    inputs_dir = Path(settings.data_dir) / "inputs"
    suffix = Path(image.filename or "input.jpg").suffix or ".jpg"
    input_path = inputs_dir / f"{task_id}{suffix}"

    with input_path.open("wb") as f:
        f.write(image.file.read())

    task = Task(
        id=task_id,
        status=TaskStatus.queued,
        prompt=prompt,
        input_path=str(input_path),
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )

    with get_session() as session:
        session.add(task)
        session.commit()

    process_image.delay(task_id)
    return TaskSubmitResponse(id=task_id, status=TaskStatus.queued)


@app.get("/tasks/{task_id}", response_model=TaskResponse)
def get_task(task_id: str, request: Request) -> TaskResponse:
    with get_session() as session:
        task = session.get(Task, task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")

    mask_url = None
    if task.status == TaskStatus.done and task.output_path:
        mask_url = str(request.url_for("get_task_mask", task_id=task_id))

    return TaskResponse(
        id=task.id,
        status=task.status,
        prompt=task.prompt,
        input_path=task.input_path,
        output_path=task.output_path,
        error=task.error,
        created_at=task.created_at,
        updated_at=task.updated_at,
        mask_url=mask_url,
    )


@app.get("/tasks/{task_id}/mask", name="get_task_mask")
def get_task_mask(task_id: str) -> FileResponse:
    with get_session() as session:
        task = session.get(Task, task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        if task.status != TaskStatus.done or not task.output_path:
            raise HTTPException(status_code=409, detail="Mask not ready")

    if not os.path.exists(task.output_path):
        raise HTTPException(status_code=404, detail="Mask file missing")

    return FileResponse(task.output_path, media_type="image/png")
