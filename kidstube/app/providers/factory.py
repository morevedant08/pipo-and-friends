"""Provider factory resolving LLM, TTS, Image, and YouTube providers from config."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import ConfigBundle
from app.providers.base import ImageProvider, LLMProvider, TTSProvider, YouTubeProvider
from app.providers.local_hf_llm import LocalHF4BitLLMProvider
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
    """Instantiate configured providers (mock and Phase 2 local_hf_4bit LLM)."""
    llm_name = config.effective_llm_provider.lower()
    tts_name = config.effective_tts_provider.lower()
    image_name = config.effective_image_provider.lower()
    yt_name = config.effective_youtube_provider.lower()

    if llm_name == "mock":
        llm_provider: LLMProvider = MockLLMProvider()
    elif llm_name == "local_hf_4bit":
        llm_provider = LocalHF4BitLLMProvider(
            model_id=config.settings.kaggle.llm_model_id,
            load_in_4bit=config.settings.kaggle.llm_load_in_4bit,
            config_dir=config.config_dir,
        )
    else:
        raise NotImplementedError(
            f"LLM provider '{llm_name}' is not supported. "
            "Use 'mock' or 'local_hf_4bit'."
        )
    if tts_name != "mock":
        raise NotImplementedError(
            f"TTS provider '{tts_name}' is not active in Phase 2 (scheduled for Phase 3). "
            "Set providers.tts: mock in settings.yaml or TTS_PROVIDER=mock."
        )
    if image_name != "mock":
        raise NotImplementedError(
            f"Image provider '{image_name}' is not active in Phase 2 (scheduled for Phase 3). "
            "Set providers.image: mock in settings.yaml or IMAGE_PROVIDER=mock."
        )
    if yt_name != "mock":
        raise NotImplementedError(
            f"YouTube provider '{yt_name}' is not active in Phase 2 (scheduled for Phase 4). "
            "Set providers.youtube: mock in settings.yaml or YOUTUBE_PROVIDER=mock."
        )

    return ProviderRegistry(
        llm=llm_provider,
        tts=MockTTSProvider(),
        image=MockImageProvider(),
        youtube=MockYouTubeProvider(),
    )
