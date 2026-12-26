"""Configuration from environment variables and an optional ``.env`` file.

Secrets are only ever read from the environment; nothing is hard-coded or logged.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5"}
DEFAULT_BASE_URLS = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
}


@dataclass(frozen=True)
class LengthPreset:
    """How many sentences each part of a summary gets."""

    abstract: int
    key_points: int
    detail: int
    conclusions: int


LENGTH_PRESETS: dict[str, LengthPreset] = {
    "short": LengthPreset(abstract=2, key_points=4, detail=5, conclusions=1),
    "medium": LengthPreset(abstract=3, key_points=6, detail=8, conclusions=2),
    "long": LengthPreset(abstract=5, key_points=10, detail=14, conclusions=3),
}
METHODS = ("hierarchical", "single_pass")
BACKENDS = ("extractive", "ai")


def load_dotenv(path: Path | None = None) -> None:
    """Load ``KEY=VALUE`` lines into ``os.environ`` without overriding variables already set."""
    path = path or PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        logging.getLogger(__name__).warning("Ignoring invalid %s; using %s", name, default)
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Construct with :func:`get_settings`."""

    ai_provider: str = ""
    ai_api_key: str = ""
    ai_model: str = ""
    ai_base_url: str = ""
    ai_timeout: int = 60
    max_upload_bytes: int = 5 * 1024 * 1024
    chunk_words: int = 250
    log_level: str = "INFO"

    @property
    def ai_enabled(self) -> bool:
        return self.ai_provider in DEFAULT_BASE_URLS and bool(self.ai_api_key) and bool(self.ai_model)

    def __repr__(self) -> str:  # never print the key
        return (f"Settings(ai_provider={self.ai_provider!r}, ai_model={self.ai_model!r}, "
                f"ai_api_key={'set' if self.ai_api_key else 'unset'}, chunk_words={self.chunk_words})")


def get_settings() -> Settings:
    """Read settings from the environment (after loading ``.env`` if present)."""
    load_dotenv()
    provider = os.environ.get("AI_PROVIDER", "").strip().lower()
    return Settings(
        ai_provider=provider,
        ai_api_key=os.environ.get("AI_API_KEY", "").strip(),
        ai_model=os.environ.get("AI_MODEL", "").strip() or DEFAULT_MODELS.get(provider, ""),
        ai_base_url=(os.environ.get("AI_BASE_URL", "").strip() or DEFAULT_BASE_URLS.get(provider, "")).rstrip("/"),
        ai_timeout=_int_env("AI_TIMEOUT", 60),
        max_upload_bytes=_int_env("MAX_UPLOAD_MB", 5) * 1024 * 1024,
        chunk_words=max(50, _int_env("CHUNK_WORDS", 250)),
        log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    )


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level, logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
