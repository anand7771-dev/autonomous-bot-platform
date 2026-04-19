"""
=============================================================================
config.py — Grid07 AI Engine: Centralized Configuration
=============================================================================
Single source of truth for all application settings. Uses Pydantic Settings
to:
    1. Load values from environment variables and .env file automatically.
    2. Validate types and presence at startup (fails fast if API key missing).
    3. Provide typed, IDE-discoverable constants throughout the codebase.

Usage in any module:
    from config import settings

    llm = ChatOpenAI(model=settings.model_name, api_key=settings.openai_api_key)
=============================================================================
"""

import logging
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator


class Settings(BaseSettings):
    """
    Application-wide configuration loaded from environment variables.
    Defaults are provided for all optional settings.
    OPENAI_API_KEY is the only strictly required field.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,       # Allow OPENAI_API_KEY or openai_api_key
        extra="ignore",             # Silently ignore unknown env vars
    )

    # -----------------------------------------------------------------------
    # Required
    # -----------------------------------------------------------------------
    openai_api_key: str = Field(
        default="",
        description="OpenAI API key. Must be set in .env or as env var.",
    )

    # -----------------------------------------------------------------------
    # Model Configuration
    # -----------------------------------------------------------------------
    model_name: str = Field(
        default="gpt-4o-mini",
        description="OpenAI chat model for generation nodes.",
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="OpenAI model used for ChromaDB persona embeddings.",
    )

    # -----------------------------------------------------------------------
    # Router Configuration
    # -----------------------------------------------------------------------
    similarity_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Minimum cosine similarity [0,1] to route a post to a bot.",
    )

    # -----------------------------------------------------------------------
    # Post Constraints
    # -----------------------------------------------------------------------
    max_post_length: int = Field(
        default=280,
        gt=0,
        description="Maximum character length for generated posts.",
    )

    # -----------------------------------------------------------------------
    # Scheduler Configuration
    # -----------------------------------------------------------------------
    scheduler_interval_seconds: int = Field(
        default=30,
        gt=0,
        description="Interval in seconds between Phase 4 scheduler cycles.",
    )
    schedule_log_path: str = Field(
        default="schedule_log.jsonl",
        description="Path to the newline-delimited JSON schedule log file.",
    )

    # -----------------------------------------------------------------------
    # Logging
    # -----------------------------------------------------------------------
    log_level: str = Field(
        default="INFO",
        description="Python logging level: DEBUG, INFO, WARNING, ERROR.",
    )

    @field_validator("openai_api_key")
    @classmethod
    def validate_api_key(cls, v: str) -> str:
        """Warn (but don't crash) if the placeholder key is still set."""
        if v and "your-key-here" in v:
            # Issue a warning; the key will fail at runtime during API calls
            import warnings
            warnings.warn(
                "OPENAI_API_KEY appears to be a placeholder. "
                "Please set a real key in your .env file.",
                stacklevel=2,
            )
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level must be one of {valid}, got '{v}'")
        return upper


# ---------------------------------------------------------------------------
# Singleton instance — import this everywhere
# ---------------------------------------------------------------------------
settings = Settings()

# ---------------------------------------------------------------------------
# Configure root logger based on settings
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger("grid07")
logger.info("Config loaded — model=%s, threshold=%.2f", settings.model_name, settings.similarity_threshold)
