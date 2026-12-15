"""Provider factory resolving LLM, TTS, Image, and YouTube providers from config."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import ConfigBundle
from app.providers.base import ImageProvider, LLMProvider, TTSProvider, YouTubeProvider
from app.providers.mock_image import MockImageProvider
from app.providers.mock_llm import MockLLMProvider
from app.providers.mock_tts import MockTTSProvider
from app.providers.mock_youtube import MockYouTubeProvider


@dataclass(frozen=True)
class ProviderRegistry:
    """Resolved runtime providers for the pipeline."""

    llm: LLMProvider
    tts: TTSProvider
    image: ImageProvider
    youtube: YouTubeProvider


def build_providers(config: ConfigBundle) -> ProviderRegistry:
    """Instantiate configured providers (mock providers enabled for Phase 1)."""
    llm_name = config.effective_llm_provider.lower()
    tts_name = config.effective_tts_provider.lower()
    image_name = config.effective_image_provider.lower()
    yt_name = config.effective_youtube_provider.lower()

    if llm_name != "mock":
        raise NotImplementedError(
            f"LLM provider '{llm_name}' is not active in Phase 1 (scheduled for Phase 2). "
            "Set providers.llm: mock in settings.yaml or LLM_PROVIDER=mock."
        )
    if tts_name != "mock":
        raise NotImplementedError(
            f"TTS provider '{tts_name}' is not active in Phase 1 (scheduled for Phase 3). "
            "Set providers.tts: mock in settings.yaml or TTS_PROVIDER=mock."
        )
    if image_name != "mock":
        raise NotImplementedError(
            f"Image provider '{image_name}' is not active in Phase 1 (scheduled for Phase 3). "
            "Set providers.image: mock in settings.yaml or IMAGE_PROVIDER=mock."
        )
    if yt_name != "mock":
        raise NotImplementedError(
            f"YouTube provider '{yt_name}' is not active in Phase 1 (scheduled for Phase 4). "
            "Set providers.youtube: mock in settings.yaml or YOUTUBE_PROVIDER=mock."
        )

    return ProviderRegistry(
        llm=MockLLMProvider(),
        tts=MockTTSProvider(),
        image=MockImageProvider(),
        youtube=MockYouTubeProvider(),
    )
