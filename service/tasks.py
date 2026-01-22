from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from celery import Celery
from PIL import Image

from .config import get_settings
from .db import Task, TaskStatus, get_session

# SAM3 imports are expected to be available from the repo root.
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


_settings = get_settings()
celery_app = Celery("sam3_service", broker=_settings.redis_url, backend=_settings.redis_url)

_processor: Sam3Processor | None = None


def _load_processor() -> Sam3Processor:
    global _processor
    if _processor is not None:
        return _processor

    if _settings.sam3_checkpoint:
        model = build_sam3_image_model(checkpoint=_settings.sam3_checkpoint)
    else:
        model = build_sam3_image_model()

    model.to(_settings.device)
    _processor = Sam3Processor(model)
    return _processor


def _normalize_mask(masks: Any) -> np.ndarray:
    if torch.is_tensor(masks):
        masks = masks.detach().cpu().numpy()

    if isinstance(masks, list):
        masks = masks[0]

    if masks.ndim == 3:
        mask = masks[0]
    elif masks.ndim == 2:
        mask = masks
    else:
        raise ValueError(f"Unexpected mask shape: {getattr(masks, 'shape', None)}")

    return mask


@celery_app.task(name="sam3.process_image")
def process_image(task_id: str) -> None:
    with get_session() as session:
        task = session.get(Task, task_id)
        if task is None:
            return
        task.status = TaskStatus.running
        task.updated_at = datetime.utcnow()
        session.add(task)
        session.commit()

    try:
        processor = _load_processor()
        image = Image.open(task.input_path).convert("RGB")
        with torch.inference_mode():
            state = processor.set_image(image)
            output = processor.set_text_prompt(state=state, prompt=task.prompt)

        mask = _normalize_mask(output["masks"])
        mask_img = Image.fromarray((mask > 0).astype(np.uint8) * 255)

        outputs_dir = Path(_settings.data_dir) / "outputs"
        outputs_dir.mkdir(parents=True, exist_ok=True)
        output_path = outputs_dir / f"{task.id}.png"
        mask_img.save(output_path)

        with get_session() as session:
            task = session.get(Task, task_id)
            if task is None:
                return
            task.status = TaskStatus.done
            task.output_path = str(output_path)
            task.updated_at = datetime.utcnow()
            session.add(task)
            session.commit()
    except Exception as exc:  # noqa: BLE001
        with get_session() as session:
            task = session.get(Task, task_id)
            if task is None:
                return
            task.status = TaskStatus.error
            task.error = str(exc)
            task.updated_at = datetime.utcnow()
            session.add(task)
            session.commit()
        raise
