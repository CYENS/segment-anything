import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    data_dir: str
    db_path: str
    redis_url: str
    device: str
    sam3_checkpoint: str | None


def get_settings() -> Settings:
    data_dir = os.getenv("SAM3_DATA_DIR", "service_data")
    db_path = os.getenv("SAM3_DB_PATH", os.path.join(data_dir, "db.sqlite"))
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    device = os.getenv("SAM3_DEVICE", "cuda")
    sam3_checkpoint = os.getenv("SAM3_CHECKPOINT")
    return Settings(
        data_dir=data_dir,
        db_path=db_path,
        redis_url=redis_url,
        device=device,
        sam3_checkpoint=sam3_checkpoint,
    )
