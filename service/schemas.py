from __future__ import annotations

from datetime import datetime
from pydantic import BaseModel

from .db import TaskStatus


class TaskResponse(BaseModel):
    id: str
    status: TaskStatus
    prompt: str
    input_path: str
    output_path: str | None
    error: str | None
    created_at: datetime
    updated_at: datetime
    mask_url: str | None = None


class TaskSubmitResponse(BaseModel):
    id: str
    status: TaskStatus
