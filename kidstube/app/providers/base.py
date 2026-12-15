"""Abstract provider base classes for LLM, TTS, Image, and YouTube services."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from app.schemas.config import AudienceSettings, CharacterBible, CharacterProfile, FormatConfig
from app.schemas.pipeline import (
    SafetyJudgeVerdict,
    SceneLine,
    ScriptDraft,
    TopicCandidate,
    UploadRequest,
    UploadResult,
    VisualAsset,
    VoiceSynthesisResult,
)


class LLMProvider(ABC):
    """Abstract interface for script generation and theme extraction."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the concrete LLM provider."""

    @abstractmethod
    def generate_script(
        self,
        topic: TopicCandidate,
        format_cfg: FormatConfig,
        bible: CharacterBible,
        audience: AudienceSettings,
        language: str = "en",
        feedback: str | None = None,
    ) -> tuple[ScriptDraft, str]:
        """Generate a structured Shorts script and return (ScriptDraft, prompt_used)."""

    @abstractmethod
    def extract_theme(self, raw_trend_text: str) -> str:
        """Extract an original, child-safe theme from a raw trend signal."""

    def judge_script_safety(
        self,
        script: ScriptDraft,
        bible: CharacterBible,
        audience: AudienceSettings,
        judge_prompt: str,
    ) -> SafetyJudgeVerdict:
        """Optionally run an LLM safety/factuality check returning a structured verdict."""
        return SafetyJudgeVerdict(verdict="pass")


class TTSProvider(ABC):
    """Abstract interface for character-voiced speech synthesis with word timings."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the concrete TTS provider."""

    @abstractmethod
    def synthesize_script(
        self,
        script: ScriptDraft,
        bible: CharacterBible,
        output_dir: Path,
    ) -> VoiceSynthesisResult:
        """Synthesize full script voice audio and return combined audio + word timings."""


class ImageProvider(ABC):
    """Abstract interface for generating scene illustrations and title/thumbnail cards."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the concrete image provider."""

    @abstractmethod
    def generate_scene_image(
        self,
        scene: SceneLine,
        bible: CharacterBible,
        output_path: Path,
        width: int = 1080,
        height: int = 1920,
    ) -> VisualAsset:
        """Generate a single 9:16 scene illustration."""

    @abstractmethod
    def generate_title_card(
        self,
        title: str,
        characters: list[CharacterProfile],
        bible: CharacterBible,
        output_path: Path,
        width: int = 1080,
        height: int = 1920,
    ) -> VisualAsset:
        """Generate a 9:16 title/thumbnail card showcasing featured characters."""


class YouTubeProvider(ABC):
    """Abstract interface for YouTube upload and analytics APIs."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the concrete YouTube provider."""

    @abstractmethod
    def upload_video(self, request: UploadRequest) -> UploadResult:
        """Upload video with private default and Made-for-Kids metadata."""

    @abstractmethod
    def fetch_analytics(self, external_video_id: str) -> dict[str, Any]:
        """Retrieve video performance metrics."""
