from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path
from typing import List
import secrets


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    APP_NAME: str = "SentinelAI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    SECRET_KEY: str = Field(default_factory=lambda: secrets.token_hex(32))
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 480

    # Database
    DATABASE_URL: str = "sqlite:///./sentinelai.db"

    # CORS
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000"

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",")]

    # File storage
    EVIDENCE_DIR: str = "../media/evidence"
    UPLOAD_DIR: str = "../media/uploads"
    CLIPS_DIR: str = "../media/clips"
    MODELS_DIR: str = "../models"

    # AI / Computer vision
    MODEL_PATH: str = "../models/yolo26n.pt"
    CONFIDENCE_THRESHOLD: float = 0.45
    IOU_THRESHOLD: float = 0.45
    INFERENCE_WIDTH: int = Field(default=416, ge=320, le=416)
    CPU_THREADS: int = Field(default=4, ge=1)

    # Camera capture and live-view quality
    CAMERA_WIDTH: int = Field(default=1280, ge=320, le=3840)
    CAMERA_HEIGHT: int = Field(default=720, ge=240, le=2160)
    CAMERA_FPS: int = Field(default=30, ge=1, le=30)
    STREAM_FPS: int = Field(default=30, ge=1, le=60)
    STREAM_JPEG_QUALITY: int = Field(default=85, ge=40, le=100)

    # Performance
    FRAME_SKIP: int = Field(default=1, ge=1)
    INFERENCE_FPS: float = Field(default=5.0, ge=0.1, le=30.0)
    USE_GPU: bool = False

    # Tracking
    MAX_TRACK_AGE: int = 30

    # Fire / smoke detection (separate model, runs on its own slow schedule)
    FIRE_DETECTION_ENABLED: bool = True
    FIRE_MODEL_PATH: str = "../models/fire_smoke.pt"
    FIRE_CONFIDENCE_THRESHOLD: float = Field(default=0.40, ge=0.05, le=0.99)
    FIRE_INFERENCE_WIDTH: int = Field(default=640, ge=320, le=1280)
    # Seconds between fire checks per camera (fire changes over seconds, not frames)
    FIRE_CHECK_INTERVAL: float = Field(default=1.0, ge=0.2)
    # Confirm when at least HITS of the last WINDOW checks saw the hazard,
    # spread over at least MIN_SECONDS (time-based, so it is FPS independent).
    FIRE_WINDOW: int = Field(default=5, ge=1)
    FIRE_MIN_HITS: int = Field(default=3, ge=1)
    FIRE_MIN_SECONDS: float = Field(default=2.0, ge=0.0)
    SMOKE_WINDOW: int = Field(default=8, ge=1)
    SMOKE_MIN_HITS: int = Field(default=6, ge=1)
    SMOKE_MIN_SECONDS: float = Field(default=6.0, ge=0.0)
    SMOKE_CONFIDENCE_THRESHOLD: float = Field(default=0.70, ge=0.05, le=0.99)
    # Ignore tiny boxes: minimum box area as a fraction of the frame area
    FIRE_MIN_AREA_FRACTION: float = Field(default=0.0005, ge=0.0, le=1.0)
    # Seconds before the same hazard type can raise another event on a camera
    FIRE_EVENT_COOLDOWN: int = Field(default=120, ge=0)

    # Surveillance rules
    LOITERING_THRESHOLD: int = 60
    CROWD_THRESHOLD: int = 10
    EVENT_COOLDOWN: int = 30
    ABANDONED_THRESHOLD: int = 120

    # Evidence
    SNAPSHOT_ENABLED: bool = True
    CLIP_ENABLED: bool = False
    EVIDENCE_RETENTION_DAYS: int = 30

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/sentinelai.log"

    def resolve_path(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return Path(__file__).resolve().parents[2] / path

    def get_evidence_path(self) -> Path:
        p = self.resolve_path(self.EVIDENCE_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_upload_path(self) -> Path:
        p = self.resolve_path(self.UPLOAD_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_model_path(self) -> Path:
        return self.resolve_path(self.MODEL_PATH)

    def get_fire_model_path(self) -> Path:
        return self.resolve_path(self.FIRE_MODEL_PATH)


# Singleton instance used throughout the application
settings = Settings()
