"""Typed environment and YAML configuration loading for kidstube."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.schemas.config import (
    AssetsConfig,
    BlocklistConfig,
    CharacterBible,
    FestivalsCatalog,
    FormatsCatalog,
    LanguagesCatalog,
    SettingsConfig,
    TrendsConfig,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


class EnvSettings(BaseSettings):
    """Environment-backed secrets and runtime overrides (loaded from .env)."""

    model_config = SettingsConfigDict(
        env_file=str(PACKAGE_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"
    database_url: str = f"sqlite:///{(PACKAGE_ROOT / 'data' / 'kidstube.db').as_posix()}"

    llm_provider: str | None = None
    tts_provider: str | None = None
    image_provider: str | None = None
    youtube_provider: str | None = None

    youtube_default_privacy: str = "private"
    youtube_self_declared_made_for_kids: bool = True
    publish_mode: str = "review_required"

    # Optional alternate settings YAML (e.g. config/settings.kaggle.yaml)
    kidstube_settings_file: str = ""

    # Optional Kaggle metadata (KAGGLE_USERNAME is not secret; CLI auth uses
    # ~/.kaggle/access_token, KAGGLE_API_TOKEN, `kaggle auth login`, or legacy kaggle.json)
    kaggle_username: str = ""
    kaggle_kernel_slug: str = ""

    # Optional future-phase secrets (never hardcoded; unused in mock mode)
    openai_api_key: str = ""
    gemini_api_key: str = ""
    elevenlabs_api_key: str = ""
    youtube_client_secrets_file: str = ""
    youtube_token_file: str = ""


@dataclass(frozen=True)
class ConfigBundle:
    """Validated configuration bundle loaded from .env and config/*.yaml."""

    root_dir: Path
    config_dir: Path
    env: EnvSettings
    settings: SettingsConfig
    character_bible: CharacterBible
    formats: FormatsCatalog
    languages: LanguagesCatalog
    festivals: FestivalsCatalog
    blocklist: BlocklistConfig
    assets: AssetsConfig
    trends: TrendsConfig = field(default_factory=TrendsConfig)

    @property
    def artifacts_dir(self) -> Path:
        raw = Path(self.settings.storage.artifacts_dir)
        return raw if raw.is_absolute() else (self.root_dir / raw)

    @property
    def data_dir(self) -> Path:
        raw = Path(self.settings.storage.data_dir)
        return raw if raw.is_absolute() else (self.root_dir / raw)

    @property
    def assets_dir(self) -> Path:
        raw = Path(self.settings.storage.assets_dir)
        return raw if raw.is_absolute() else (self.root_dir / raw)

    @property
    def effective_llm_provider(self) -> str:
        return self.env.llm_provider or self.settings.providers.llm

    @property
    def effective_tts_provider(self) -> str:
        return self.env.tts_provider or self.settings.providers.tts

    @property
    def effective_image_provider(self) -> str:
        return self.env.image_provider or self.settings.providers.image

    @property
    def effective_youtube_provider(self) -> str:
        return self.env.youtube_provider or self.settings.providers.youtube


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at top level of {path}")
    return data


def load_config(
    root_dir: Path | None = None,
    config_dir: Path | None = None,
    env_settings: EnvSettings | None = None,
    settings_file: Path | None = None,
) -> ConfigBundle:
    """Load and validate all YAML configurations alongside .env settings."""
    resolved_root = (root_dir or PACKAGE_ROOT).resolve()
    resolved_config_dir = (config_dir or (resolved_root / "config")).resolve()
    env = env_settings or EnvSettings()

    if settings_file is not None:
        resolved_settings_path = settings_file.resolve()
    elif env.kidstube_settings_file:
        candidate = Path(env.kidstube_settings_file)
        resolved_settings_path = (
            candidate if candidate.is_absolute() else (resolved_root / candidate)
        ).resolve()
    else:
        resolved_settings_path = resolved_config_dir / "settings.yaml"

    settings = SettingsConfig.model_validate(_read_yaml(resolved_settings_path))
    character_bible = CharacterBible.model_validate(
        _read_yaml(resolved_config_dir / "character_bible.yaml")
    )
    formats = FormatsCatalog.model_validate(_read_yaml(resolved_config_dir / "formats.yaml"))
    languages = LanguagesCatalog.model_validate(_read_yaml(resolved_config_dir / "languages.yaml"))
    festivals = FestivalsCatalog.model_validate(_read_yaml(resolved_config_dir / "festivals.yaml"))
    blocklist_path = resolved_config_dir / "blocklist.yaml"
    if not blocklist_path.exists():
        blocklist_path = PACKAGE_ROOT / "config" / "blocklist.yaml"
    blocklist = (
        BlocklistConfig.model_validate(_read_yaml(blocklist_path))
        if blocklist_path.exists()
        else BlocklistConfig()
    )
    assets_path = resolved_config_dir / "assets.yaml"
    if not assets_path.exists():
        assets_path = PACKAGE_ROOT / "config" / "assets.yaml"
    assets = (
        AssetsConfig.model_validate(_read_yaml(assets_path))
        if assets_path.exists()
        else AssetsConfig()
    )
    trends_path = resolved_config_dir / "trends.yaml"
    if not trends_path.exists():
        trends_path = PACKAGE_ROOT / "config" / "trends.yaml"
    trends = (
        TrendsConfig.model_validate(_read_yaml(trends_path))
        if trends_path.exists()
        else TrendsConfig()
    )

    return ConfigBundle(
        root_dir=resolved_root,
        config_dir=resolved_config_dir,
        env=env,
        settings=settings,
        character_bible=character_bible,
        formats=formats,
        languages=languages,
        festivals=festivals,
        blocklist=blocklist,
        assets=assets,
        trends=trends,
    )
