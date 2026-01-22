from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime
from enum import Enum
from typing import Iterator

from sqlmodel import Field, Session, SQLModel, create_engine

from .config import get_settings


class TaskStatus(str, Enum):
    queued = "queued"
    running = "running"
    done = "done"
    error = "error"


class Task(SQLModel, table=True):
    id: str = Field(primary_key=True)
    status: TaskStatus = Field(default=TaskStatus.queued)
    prompt: str
    input_path: str
    output_path: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        os.makedirs(os.path.dirname(settings.db_path), exist_ok=True)
        _engine = create_engine(
            f"sqlite:///{settings.db_path}",
            connect_args={"check_same_thread": False},
        )
        SQLModel.metadata.create_all(_engine)
    return _engine


@contextmanager
def get_session() -> Iterator[Session]:
    engine = get_engine()
    with Session(engine) as session:
        yield session
