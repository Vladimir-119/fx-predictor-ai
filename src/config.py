"""Настройки из переменных окружения; версия из метаданных пакета."""

from importlib.metadata import version as package_version
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Собрать настройки из env или локального .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: ClassVar[str] = "fx-predictor-ai"
    version: ClassVar[str] = package_version(app_name)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    environment: str = "development"
    allowed_hosts: list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1", "app"], min_length=1
    )
    database_url: SecretStr = SecretStr("postgresql://localhost:5433/fx_predictor_ai")
    health_timeout_seconds: float = Field(default=3.0, gt=0, le=30)
    db_pool_max_size: int = Field(default=5, ge=1, le=100)
    mlflow_tracking_uri: str = "http://localhost:5001"
    mlflow_experiment: str = "fx-predictor-ai-usd-eur"
    model_name: str = "fx-predictor-ai-forecaster"
    model_alias: str = ""
    direction_model_prefix: str = "fx-predictor-ai-usd"
    direction_model_alias: str = "champion"
    auto_forecasts_enabled: bool = False
    forecast_poll_seconds: int = Field(default=120, ge=30, le=3600)
    ecb_history_url: str = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist-90d.xml"
    ecb_full_history_url: str = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.xml"
    brief_llm_base_url: str = "https://ftii.llm.actcognitive.org/v1"
    brief_llm_model: str = "bonsai2-27b"
    brief_llm_api_key: SecretStr = SecretStr("")
    brief_prompts_dir: Path = Path(__file__).with_name("prompts")
    update_interval_seconds: int = Field(default=3600, ge=60)
    rabbitmq_url: SecretStr = SecretStr("amqp://fx_predictor:change-me@localhost:5672/")
    tasks_enabled: bool = True
    tasks_queue: str = "fx-predictor-ai.tasks"
    rabbitmq_management_port: int = Field(default=15672, ge=1, le=65535)
    queue_limit: int = Field(default=20, ge=0)
    prefetch_count: int = Field(default=1, ge=0)
    worker_concurrency: int = Field(default=1, ge=1, le=16)
    inference_delay_seconds: float = Field(default=1, ge=0, le=30)
    publish_timeout_seconds: float = Field(default=1, gt=0, le=10)
    retry_delay_seconds: float = Field(default=0.2, gt=0, le=10)
    task_max_attempts: int = Field(default=3, ge=1, le=10)
    shutdown_timeout_seconds: float = Field(default=60, ge=1, le=300)


def get_settings() -> Settings:
    """Вернуть настройки приложения."""
    return Settings()
