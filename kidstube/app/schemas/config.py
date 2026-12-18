"""Pydantic schemas for YAML configuration and character bible validation."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ArtStyleConfig(BaseModel):
    """Global visual style applied to all generated character/scene prompts."""

    name: str
    prompt_suffix: str
    negative_prompt: str


class VoiceStyleConfig(BaseModel):
    """Voice profile metadata for TTS and mock audio synthesis."""

    tone: str
    pitch_hz: int = Field(ge=80, le=800)
    speaking_rate_wpm: int = Field(ge=80, le=220)
    kokoro_voice: str = "af_heart"
    kokoro_voice_options: list[str] = Field(default_factory=list)
    kokoro_speed: float | None = Field(default=None, ge=0.5, le=2.0)


class CharacterPalette(BaseModel):
    """Hex color palette for visually consistent flat 2D rendering."""

    primary: str
    secondary: str
    accent: str
    outline: str


class CharacterProfile(BaseModel):
    """Single character entry in the Pipo & Friends character bible."""

    id: str
    name: str
    role: str
    is_optional: bool = False
    appearance: str
    fixed_image_prompt: str
    personality: str
    voice_style: VoiceStyleConfig
    catchphrase: str
    behaviour_represented: str
    palette: CharacterPalette


class CharacterBible(BaseModel):
    """Complete cast definition with strict max-cast and originality rules."""

    channel_name: str
    max_characters: int = Field(default=6, le=6)
    art_style: ArtStyleConfig
    rules: list[str]
    characters: list[CharacterProfile]

    @field_validator("characters")
    @classmethod
    def validate_cast_limit(cls, chars: list[CharacterProfile]) -> list[CharacterProfile]:
        if not chars:
            raise ValueError("Character bible must define at least one character.")
        if len(chars) > 6:
            raise ValueError("Character bible cast cannot exceed 6 characters.")
        return chars

    def get_character(self, character_id: str) -> CharacterProfile:
        for char in self.characters:
            if char.id == character_id:
                return char
        raise KeyError(f"Unknown character id '{character_id}' in character bible.")

    def character_ids(self) -> set[str]:
        return {char.id for char in self.characters}


class FormatConfig(BaseModel):
    """Single content format rotation entry."""

    id: str
    name: str
    description: str
    target_duration_sec: tuple[int, int]
    word_count_range: tuple[int, int]
    rotation_weight: float = Field(gt=0)
    preferred_characters: list[str]
    structure: list[str]


class FormatsCatalog(BaseModel):
    """Collection of supported Shorts formats."""

    formats: list[FormatConfig]

    def get_format(self, format_id: str) -> FormatConfig:
        for fmt in self.formats:
            if fmt.id == format_id:
                return fmt
        raise KeyError(f"Unknown format id '{format_id}' in formats.yaml.")


class LanguageConfig(BaseModel):
    """Language configuration for script generation and TTS."""

    name: str
    enabled: bool
    phase: int
    target_countries: list[str]
    words_per_minute: int = Field(ge=80, le=220)
    caption_font_hint: str
    kokoro_lang_code: str = "a"
    kokoro_voices: dict[str, str] = Field(default_factory=dict)


class LanguagesCatalog(BaseModel):
    """Supported channel languages."""

    default_language: str
    languages: dict[str, LanguageConfig]


class FestivalConfig(BaseModel):
    """Seasonal or regional festival topic calendar entry."""

    id: str
    name: str
    month: int = Field(ge=1, le=12)
    day: int = Field(ge=1, le=31)
    lead_days: int = Field(ge=0, le=60)
    countries: list[str]
    theme_prompt: str
    suggested_format: str


class FestivalsCatalog(BaseModel):
    """Festival calendar list."""

    festivals: list[FestivalConfig]


class ChannelSettings(BaseModel):
    name: str
    codename: str
    default_language: str = "en"


class AudienceSettings(BaseModel):
    target_age_min: int = Field(default=4, ge=2, le=12)
    target_age_max: int = Field(default=7, ge=3, le=14)
    reading_level: str = "ages_4_7_simple"
    max_words_per_sentence: int = Field(default=10, ge=4, le=25)
    min_spoken_words: int = Field(default=68, ge=30, le=200)
    max_spoken_words: int = Field(default=100, ge=60, le=250)
    min_scenes: int = Field(default=8, ge=3, le=16)
    max_scenes: int = Field(default=10, ge=4, le=20)
    max_hook_words: int = Field(default=8, ge=2, le=16)
    max_first_scene_words: int = Field(default=8, ge=2, le=16)


class ProviderSelection(BaseModel):
    llm: str = "mock"
    tts: str = "mock"
    image: str = "mock"
    youtube: str = "mock"


class KaggleSettings(BaseModel):
    """Remote Kaggle compute and local fetch paths."""

    kernel_slug: str = ""
    remote_output_dir: str = "/kaggle/working/kidstube_batch"
    local_fetch_dir: str = "data/fetched_batches"
    llm_model_id: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_load_in_4bit: bool = True
    tts_model_id: str = "hexgrad/Kokoro-82M"
    image_model_id: str = "black-forest-labs/FLUX.2-klein-4B"


class TrendSourcesConfig(BaseModel):
    """Toggle switches for Phase 5 free public trend collectors."""

    festival_calendar: bool = True
    youtube_suggest: bool = True
    google_trends_rss: bool = True


class TrendsConfig(BaseModel):
    """Configuration for trend discovery, kids' safety filtering, and format routing."""

    enabled: bool = True
    countries: list[str] = Field(default_factory=lambda: ["US", "GB", "CA", "AU", "IN"])
    request_timeout_sec: int = Field(default=8, ge=1, le=30)
    max_signals_per_source: int = Field(default=15, ge=1, le=50)
    max_feed_items_per_country: int = Field(default=20, ge=1, le=50)
    sources: TrendSourcesConfig = Field(default_factory=TrendSourcesConfig)
    youtube_suggest_stems: list[str] = Field(default_factory=list)
    kids_positive_keywords: list[str] = Field(default_factory=list)
    excluded_news_keywords: list[str] = Field(default_factory=list)
    format_keywords: dict[str, list[str]] = Field(default_factory=dict)


class TopicSeedConfig(BaseModel):
    id: str
    title: str
    theme: str
    format: str
    category: str = "evergreen"
    hook_type_hint: str | None = None


class TopicsSettings(BaseModel):
    mix_weights: dict[str, float]
    evergreen_seeds: list[TopicSeedConfig]
    pool_file: str = "config/trend_pool.yaml"
    dedup_similarity_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    recent_topic_window: int = Field(default=30, ge=1, le=200)
    enable_live_trends_in_batch: bool = False


class RenderSettings(BaseModel):
    width: int = 1080
    height: int = 1920
    fps: int = 24
    min_duration_sec: int = 30
    max_duration_sec: int = 45
    title_card_sec: float = 0.0
    outro_card_sec: float = 0.8
    initial_silence_sec: float = 0.15
    inter_speaker_pause_sec: float = 0.20
    same_speaker_pause_sec: float = 0.10
    final_pause_sec: float = 0.25
    voice_speed_multiplier: float = 1.0
    caption_style: str = "highlight_pill_safe"
    caption_max_words_per_chunk: int = 3
    caption_safe_left_frac: float = 0.04
    caption_safe_right_frac: float = 0.82
    caption_safe_top_frac: float = 0.10
    caption_safe_bottom_frac: float = 0.78
    motion_style: str = "bob_squash_sway"
    speaking_bob_px: float = 12.0
    speaking_squash_amp: float = 0.075
    speaking_sway_px: float = 12.0
    listener_dim_factor: float = 0.68
    listener_scale_factor: float = 0.78
    scene_transition_sec: float = 0.20
    bgm_volume_db: float = -20.0
    bgm_style: str = "auto"
    bgm_target_below_voice_db: float | None = 20.0
    min_voice_over_bgm_db: float = 6.0
    enable_bgm_ducking: bool = True
    sfx_enabled: bool = True
    sfx_volume_db: float = -15.0
    target_audio_sample_rate: int = 24000
    video_codec: str = "libx264"
    audio_codec: str = "aac"
    crf: int = 21
    preset: str = "veryfast"
    ffmpeg_threads: int = 0
    test_max_duration_sec: float | None = None


class SafetySettings(BaseModel):
    max_script_retries: int = Field(default=3, ge=1, le=10)
    block_copyrighted_terms: bool = True
    require_human_review_on_flag: bool = True
    similarity_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    similarity_window: int = Field(default=25, ge=1)
    hook_diversity_max_count: int = Field(default=3, ge=1)
    hook_diversity_window: int = Field(default=10, ge=1)
    enable_llm_safety_judge: bool = True


class BlocklistConfig(BaseModel):
    """Externalized copyrighted IP, brand, safety, PII, and fact-flag rules."""

    copyrighted_ip: list[str] = Field(default_factory=list)
    brands: list[str] = Field(default_factory=list)
    violence: list[str] = Field(default_factory=list)
    fear: list[str] = Field(default_factory=list)
    insults: list[str] = Field(default_factory=list)
    adult_themes: list[str] = Field(default_factory=list)
    unsafe_acts: list[str] = Field(default_factory=list)
    pii_patterns: list[str] = Field(default_factory=list)
    uncertain_fact_patterns: list[str] = Field(default_factory=list)


class PublishSettings(BaseModel):
    default_privacy_status: str = "private"
    self_declared_made_for_kids: bool = True
    publish_mode: str = "review_required"
    category_id: str = "27"
    default_language: str = "en"
    daily_upload_cap: int = Field(default=3, ge=1, le=100)
    enable_caption_track_upload: bool = False
    enable_thumbnail_upload: bool = True
    contains_synthetic_media: bool = True
    expected_channel_title: str = "Pipo & Friends"
    expected_channel_id: str = ""
    client_secrets_path: str = "~/.kidstube/youtube/client_secret.json"
    token_path: str = "~/.kidstube/youtube/token.json"
    resumable_chunk_size_mb: int = Field(default=4, ge=1, le=64)
    max_upload_retries: int = Field(default=5, ge=1, le=10)

    @field_validator("default_privacy_status")
    @classmethod
    def ensure_private_default(cls, value: str) -> str:
        if value != "private":
            raise ValueError("Default upload privacy status must be 'private' for safety.")
        return value

    @field_validator("self_declared_made_for_kids")
    @classmethod
    def ensure_made_for_kids(cls, value: bool) -> bool:
        if not value:
            raise ValueError("self_declared_made_for_kids must be True.")
        return value


class RewardWeightsConfig(BaseModel):
    """Weights shaping the Phase 6 Shorts bandit reward score."""

    pct_viewed: float = Field(default=0.40, ge=0.0, le=1.0)
    hook_hold: float = Field(default=0.35, ge=0.0, le=1.0)
    engagement: float = Field(default=0.15, ge=0.0, le=1.0)
    views_bonus: float = Field(default=0.10, ge=0.0, le=1.0)


class AnalyticsSettings(BaseModel):
    """Settings for Phase 6 analytics ingestion, reward calculation, and bandit optimization."""

    lookback_days: int = Field(default=14, ge=1, le=365)
    min_views_for_update: int = Field(default=20, ge=0, le=100000)
    target_pct_viewed: float = Field(default=95.0, ge=10.0, le=200.0)
    views_baseline_scale: int = Field(default=500, ge=10, le=1000000)
    use_optimizer_in_selection: bool = True
    bandit_explore_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    experiment_min_samples: int = Field(default=3, ge=1, le=100)
    experiment_min_uplift: float = Field(default=0.08, ge=0.0, le=1.0)
    reward_weights: RewardWeightsConfig = Field(default_factory=RewardWeightsConfig)


class StorageSettings(BaseModel):
    artifacts_dir: str = "artifacts"
    data_dir: str = "data"
    assets_dir: str = "assets"


class CharacterPoseSpec(BaseModel):
    """Single character pose definition for the asset library."""

    id: str
    prompt_hint: str


class BackgroundSpec(BaseModel):
    """Single background environment definition for the asset library."""

    id: str
    prompt: str
    keywords: list[str] = Field(default_factory=list)


class AssetsConfig(BaseModel):
    """Configuration for generated character pose and background asset libraries."""

    max_character_dim: int = Field(default=768, ge=128, le=2048)
    background_width: int = Field(default=720, ge=240, le=1080)
    background_height: int = Field(default=1280, ge=426, le=1920)
    generation_width: int = Field(default=768, ge=256, le=1536)
    generation_height: int = Field(default=768, ge=256, le=1536)
    bg_generation_width: int = Field(default=720, ge=256, le=1080)
    bg_generation_height: int = Field(default=1280, ge=426, le=1920)
    base_seed: int = 4200
    character_poses: list[CharacterPoseSpec] = Field(default_factory=list)
    backgrounds: list[BackgroundSpec] = Field(default_factory=list)


class SettingsConfig(BaseModel):
    """Top-level settings.yaml schema."""

    channel: ChannelSettings
    audience: AudienceSettings
    providers: ProviderSelection
    kaggle: KaggleSettings = Field(default_factory=KaggleSettings)
    topics: TopicsSettings
    render: RenderSettings
    safety: SafetySettings
    publish: PublishSettings
    analytics: AnalyticsSettings = Field(default_factory=AnalyticsSettings)
    storage: StorageSettings
