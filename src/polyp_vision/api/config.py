"""Configuration for SORCE Polyp Vision local FastAPI sidecar."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Runtime settings loaded from environment / optional `.env` file."""

    model_config = SettingsConfigDict(
        env_file=str(_DEFAULT_REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    repo_root: Path = Field(
        default=_DEFAULT_REPO_ROOT,
        validation_alias=AliasChoices("POLYP_REPO_ROOT", "repo_root"),
    )
    data_dir: Path = Field(
        default=Path(".polyp_vision_data"),
        validation_alias=AliasChoices("POLYP_DATA_DIR", "data_dir"),
    )
    models_dir: Path | None = Field(
        default=None,
        validation_alias=AliasChoices("POLYP_MODELS_DIR", "models_dir"),
    )
    api_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices("POLYP_API_TOKEN", "api_token"),
    )
    allowed_roots: list[Path] | None = Field(
        default=None,
        validation_alias=AliasChoices("POLYP_ALLOWED_ROOTS", "allowed_roots"),
    )
    slm_url: str = Field(
        default="http://127.0.0.1:11434/v1",
        validation_alias=AliasChoices("POLYP_SLM_URL", "slm_url"),
    )
    slm_model: str = Field(
        default="sorce-coral-triage",
        validation_alias=AliasChoices("POLYP_SLM_MODEL", "slm_model"),
    )
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY", "gemini_api_key"),
    )
    gradium_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GRADIUM_API_KEY", "gradium_api_key"),
    )
    version: str = "0.1.0"

    @field_validator("api_token", "gemini_api_key", "gradium_api_key", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("allowed_roots", mode="before")
    @classmethod
    def _parse_allowed_roots(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        if isinstance(value, str):
            sep = os.pathsep if os.pathsep in value and "," not in value else ","
            parts = [p.strip() for p in value.split(sep) if p.strip()]
            return [Path(p) for p in parts]
        if isinstance(value, (list, tuple)):
            return [Path(p) for p in value]
        return value

    @property
    def resolved_repo_root(self) -> Path:
        return self.repo_root.expanduser().resolve()

    @property
    def resolved_data_dir(self) -> Path:
        p = self.data_dir.expanduser()
        if not p.is_absolute():
            p = self.resolved_repo_root / p
        return p.resolve()

    @property
    def resolved_models_dir(self) -> Path:
        if self.models_dir is not None:
            p = self.models_dir.expanduser()
            if not p.is_absolute():
                p = self.resolved_repo_root / p
            return p.resolve()
        return (self.resolved_repo_root / "models").resolve()

    @property
    def db_path(self) -> Path:
        return self.resolved_data_dir / "polyp_vision.db"

    @property
    def masks_dir(self) -> Path:
        return self.resolved_data_dir / "masks"

    @property
    def crops_dir(self) -> Path:
        return self.resolved_data_dir / "crops"

    @property
    def uploads_dir(self) -> Path:
        return self.resolved_data_dir / "uploads"

    @property
    def adapters_dir(self) -> Path:
        return self.resolved_data_dir / "adapters"

    @property
    def analytics_dir(self) -> Path:
        return self.resolved_data_dir / "analytics"

    @property
    def effective_gemini_key(self) -> str | None:
        key = self.gemini_api_key
        if key and key.strip():
            return key.strip()
        return None

    def get_allowed_roots(self) -> list[Path]:
        """Return canonicalized allowed filesystem roots for folder scan & batch jobs.

        Includes symlink-resolved ``Data/`` so Orca shared worktree symlinks work cleanly
        while blocking traversal outside configured roots.
        """
        raw_roots: list[Path]
        if self.allowed_roots is not None:
            raw_roots = list(self.allowed_roots)
            # Always permit runtime data_dir (uploads) so upload -> batch works
            raw_roots.append(self.resolved_data_dir)
        else:
            raw_roots = [
                self.resolved_repo_root,
                self.resolved_repo_root / "Data",
                self.resolved_data_dir,
            ]

        resolved: list[Path] = []
        seen: set[Path] = set()
        for root in raw_roots:
            p = root.expanduser()
            if not p.is_absolute():
                p = self.resolved_repo_root / p
            canon = p.resolve()
            if canon not in seen:
                seen.add(canon)
                resolved.append(canon)
        return resolved

    def ensure_dirs(self) -> None:
        """Create local runtime directories if missing."""
        for d in (
            self.resolved_data_dir,
            self.masks_dir,
            self.crops_dir,
            self.uploads_dir,
            self.adapters_dir,
            self.analytics_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


_current_settings: Settings | None = None


def get_settings() -> Settings:
    """Return active global Settings instance (lazily constructed)."""
    global _current_settings
    if _current_settings is None:
        _current_settings = Settings()
    return _current_settings


def set_settings(settings: Settings | None) -> Settings:
    """Override active global Settings (used by create_app and isolated pytest fixtures)."""
    global _current_settings
    _current_settings = settings if settings is not None else Settings()
    return _current_settings
