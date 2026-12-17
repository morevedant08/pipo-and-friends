"""Provider factory resolving LLM, TTS, Image, and YouTube providers from config."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import ConfigBundle
from app.providers.base import ImageProvider, LLMProvider, TTSProvider, YouTubeProvider
from app.providers.flux_image import Flux2KleinImageProvider
from app.providers.kokoro_tts import KokoroTTSProvider
from app.providers.local_hf_llm import LocalHF4BitLLMProvider
from app.providers.mock_image import MockImageProvider
from app.providers.mock_llm import MockLLMProvider
from app.providers.mock_tts import MockTTSProvider
from app.providers.mock_youtube import MockYouTubeProvider
from app.providers.youtube_api import YouTubeAPIProvider


@dataclass(frozen=True)
class ProviderRegistry:
    """Resolved runtime providers for the pipeline."""

    llm: LLMProvider
    tts: TTSProvider
    image: ImageProvider
    youtube: YouTubeProvider


def build_providers(config: ConfigBundle) -> ProviderRegistry:
    """Instantiate configured providers (mock, Phase 2 LLM, and Phase 3 TTS/Image)."""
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
            f"LLM provider '{llm_name}' is not supported. Use 'mock' or 'local_hf_4bit'."
        )

    if tts_name == "mock":
        tts_provider: TTSProvider = MockTTSProvider()
    elif tts_name == "kokoro":
        tts_provider = KokoroTTSProvider(
            model_id=config.settings.kaggle.tts_model_id,
            languages=config.languages,
        )
    else:
        raise NotImplementedError(
            f"TTS provider '{tts_name}' is not supported. Use 'mock' or 'kokoro'."
        )

    if image_name == "mock":
        image_provider: ImageProvider = MockImageProvider()
    elif image_name == "flux2_klein":
        image_provider = Flux2KleinImageProvider(
            model_id=config.settings.kaggle.image_model_id,
        )
    else:
        raise NotImplementedError(
            f"Image provider '{image_name}' is not supported. Use 'mock' or 'flux2_klein'."
        )

    if yt_name == "mock":
        youtube_provider: YouTubeProvider = MockYouTubeProvider()
    elif yt_name in {"youtube_api", "youtube_oauth"}:
        youtube_provider = YouTubeAPIProvider(config=config)
    else:
        raise NotImplementedError(
            f"YouTube provider '{yt_name}' is not supported. Use 'mock' or 'youtube_api'."
        )

    return ProviderRegistry(
        llm=llm_provider,
        tts=tts_provider,
        image=image_provider,
        youtube=youtube_provider,
    )
