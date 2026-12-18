"""Pydantic schemas for the end-to-end Shorts generation pipeline."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class TopicCandidate(BaseModel):
    """Selected topic feeding script generation."""

    topic_key: str
    title: str
    theme: str
    format_id: str
    category: Literal["evergreen", "trend_seasonal", "experiment"] = "evergreen"
    source: str = "evergreen_seed"
    score: float = 1.0
    language: str = "en"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SceneLine(BaseModel):
    """Single dialogue/visual beat inside a Short script."""

    model_config = ConfigDict(extra="ignore")

    scene_number: int = Field(ge=1)
    speaker_id: str
    speaker_name: str = ""
    line: str = Field(min_length=3)
    on_screen_caption: str = Field(min_length=2)
    emotion: str = "happy"
    location: str = "garden"
    visual_prompt: str = ""
    action_hint: str = "cheerful"
    motion_effect: Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "bounce"] = "zoom_in"


class ScriptDraft(BaseModel):
    """Structured script output produced by an LLMProvider."""

    model_config = ConfigDict(extra="ignore")

    title: str = Field(min_length=5, max_length=100)
    format_id: str
    language: str = "en"
    hook: str = Field(min_length=5)
    hook_type: str = "curiosity_question"
    scenes: list[SceneLine] = Field(min_length=3, max_length=16)
    lesson_or_fact: str = Field(min_length=5)
    description: str = Field(min_length=10)
    hashtags: list[str] = Field(min_length=2, max_length=8)
    estimated_duration_sec: float = Field(default=42.0, ge=30.0, le=60.0)

    @property
    def all_spoken_text(self) -> str:
        return " ".join([self.hook] + [scene.line for scene in self.scenes])

    @property
    def spoken_word_count(self) -> int:
        return len(self.all_spoken_text.split())

    @property
    def characters_used(self) -> list[str]:
        seen: list[str] = []
        for scene in self.scenes:
            if scene.speaker_id not in seen:
                seen.append(scene.speaker_id)
        return seen


class WordTiming(BaseModel):
    """Word-level audio timestamp for burned-in caption synchronization."""

    word: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    scene_number: int = Field(ge=0)
    speaker_id: str


class SceneAudioTiming(BaseModel):
    """Start/end bounds for a scene or hook audio segment."""

    scene_number: int = Field(ge=0)
    speaker_id: str
    audio_path: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)


class VoiceLineMetric(BaseModel):
    """Per-line loudness and duration metrics recorded after TTS synthesis."""

    scene_number: int = Field(ge=0)
    speaker_id: str
    voice_id: str = ""
    word_count: int = Field(ge=0)
    duration_sec: float = Field(ge=0.0)
    peak: float = Field(ge=0.0)
    rms: float = Field(ge=0.0)
    peak_db: float = -120.0
    rms_db: float = -120.0
    sample_rate: int = 24000


class VoiceSynthesisResult(BaseModel):
    """Full synthesized voice track and word timings for a script."""

    combined_audio_path: str
    duration_sec: float = Field(gt=0.0)
    word_timings: list[WordTiming]
    scene_timings: list[SceneAudioTiming]
    provider_name: str
    language: str = "en"
    sample_rate: int = 24000
    line_metrics: list[VoiceLineMetric] = Field(default_factory=list)
    voice_ids_used: dict[str, str] = Field(default_factory=dict)
    voice_speeds_used: dict[str, float] = Field(default_factory=dict)


class VisualAsset(BaseModel):
    """Generated scene image or title/thumbnail card."""

    scene_number: int = Field(ge=0)
    image_path: str
    prompt_used: str
    character_ids: list[str]
    motion_effect: Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "bounce"] = "zoom_in"
    provider_name: str
    composition_details: dict[str, Any] = Field(default_factory=dict)


class RenderResult(BaseModel):
    """Rendered 9:16 MP4 video and thumbnail artifacts."""

    video_path: str
    thumbnail_path: str
    bgm_audio_path: str
    duration_sec: float = Field(gt=0.0, le=60.0)
    width: int = 1080
    height: int = 1920
    fps: int = 24
    captions_count: int = 0
    ffmpeg_command: str = ""
    audio_debug_dir: str = ""
    audio_report_path: str = ""
    music_style: str = "playful_marimba"
    motion_style: str = "bob_squash_sway"
    caption_style: str = "highlight_pill_safe"
    camera_sequence: list[str] = Field(default_factory=list)
    sfx_events: list[dict[str, Any]] = Field(default_factory=list)


class SafetyCheckResult(BaseModel):
    """Safety validation report for script or visual frames."""

    stage: Literal["script", "frames"]
    passed: bool
    flagged_for_review: bool = False
    reasons: list[str] = Field(default_factory=list)


class SafetyJudgeVerdict(BaseModel):
    """Structured verdict returned by the LLM script safety/factuality judge."""

    verdict: Literal["pass", "flag", "fail"]
    reasons: list[str] = Field(default_factory=list)
    uncertain_factual_claims: list[str] = Field(default_factory=list)


class ScriptValidationResult(BaseModel):
    """Validation and variety-check outcome for a generated script draft."""

    passed: bool
    hard_errors: list[str] = Field(default_factory=list)
    review_flags: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    max_similarity: float = 0.0
    similar_script_title: str | None = None
    hook_type_count_in_window: int = 0


class UploadRequest(BaseModel):
    """YouTube upload payload enforcing Private + Made-for-Kids defaults."""

    video_path: str
    thumbnail_path: str | None = None
    title: str
    description: str
    tags: list[str] = Field(default_factory=list)
    language: str = "en"
    category_id: str = "27"
    privacy_status: Literal["private", "unlisted", "public"] = "private"
    allow_explicit_public: bool = False
    self_declared_made_for_kids: bool = True
    contains_synthetic_media: bool = True
    scheduled_publish_at: datetime | None = None
    enable_thumbnail_upload: bool = True
    enable_caption_track_upload: bool = False
    caption_srt_path: str | None = None
    request_hash: str = ""
    api_body: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_privacy_guardrails(self) -> UploadRequest:
        if self.privacy_status != "private":
            if not (self.allow_explicit_public and self.privacy_status == "public"):
                raise ValueError(
                    "Uploads are strictly 'private' by default (including scheduled publishAt); "
                    "pass --public explicitly to upload publicly."
                )
            if self.scheduled_publish_at is not None:
                raise ValueError(
                    "Scheduled uploads with publishAt must remain 'private' until publish time."
                )
        return self

    @field_validator("self_declared_made_for_kids")
    @classmethod
    def require_made_for_kids(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Every upload must set self_declared_made_for_kids=True.")
        return value


class UploadResult(BaseModel):
    """Response from YouTubeProvider upload."""

    external_video_id: str | None = None
    youtube_video_id: str | None = None
    url: str | None = None
    status: Literal[
        "skipped_phase_1",
        "pending_review",
        "uploaded_private",
        "uploaded_public",
        "scheduled",
        "dry_run",
        "failed",
    ] = "skipped_phase_1"
    privacy_status: Literal["private", "unlisted", "public"] = "private"
    publish_at: datetime | None = None
    self_declared_made_for_kids: bool = True
    synthetic_media_flag: bool = True
    request_hash: str = ""
    provider_name: str
    thumbnail_uploaded: bool = False
    caption_uploaded: bool = False
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class MockRunSummary(BaseModel):
    """Complete result returned after running the Phase 1 local mock pipeline."""

    run_id: str
    topic_id: int
    script_id: int
    video_id: int
    render_job_id: int
    title: str
    format_id: str
    language: str
    spoken_word_count: int
    video_path: str
    thumbnail_path: str
    combined_audio_path: str
    duration_sec: float
    width: int
    height: int
    characters_used: list[str]
    upload_status: str


class BatchVideoMetadata(BaseModel):
    """Portable per-video metadata JSON written alongside each MP4 in batch outputs."""

    batch_index: int = Field(ge=0)
    run_id: str
    topic_key: str
    topic_seed_id: str | None = None
    title: str
    description: str
    hashtags: list[str]
    format_id: str
    category: str
    language: str
    hook: str
    hook_type: str
    lesson_or_fact: str
    spoken_word_count: int
    duration_sec: float
    width: int
    height: int
    fps: int
    characters_used: list[str]
    scenes: list[SceneLine]
    video_filename: str
    thumbnail_filename: str
    providers: dict[str, str]
    privacy_status: Literal["private", "unlisted", "public"] = "private"
    self_declared_made_for_kids: bool = True
    safety_flagged: bool = False
    safety_reasons: list[str] = Field(default_factory=list)
    stage_timings: dict[str, float] = Field(default_factory=dict)
    scene_timings: list[dict[str, Any]] = Field(default_factory=list)
    caption_timings: list[dict[str, Any]] = Field(default_factory=list)
    scene_composition: list[dict[str, Any]] = Field(default_factory=list)
    quality_tags: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class BatchCheckpointItem(BaseModel):
    """Completed video record tracked inside checkpoint.json for resumability."""

    batch_index: int = Field(ge=0)
    run_id: str
    topic_seed_id: str | None = None
    format_id: str
    title: str
    video_path: str
    thumbnail_path: str
    metadata_path: str
    status: Literal["completed"] = "completed"


class BatchCheckpoint(BaseModel):
    """Resumable checkpoint persisted after every completed video in a batch."""

    batch_id: str
    target_n: int = Field(ge=1)
    completed_indices: list[int] = Field(default_factory=list)
    items: list[BatchCheckpointItem] = Field(default_factory=list)
    failed_indices: dict[str, str] = Field(default_factory=dict)
    skipped_indices: dict[str, str] = Field(default_factory=dict)
    skip_counts_by_reason: dict[str, int] = Field(default_factory=dict)
    too_short_expanded: int = 0
    failure_artifacts: dict[str, list[dict[str, str]]] = Field(default_factory=dict)
    updated_at: str


class BatchRunSummary(BaseModel):
    """Summary returned by `python -m app.cli batch --n N --out DIR`."""

    batch_id: str
    out_dir: str
    checkpoint_path: str
    requested_n: int
    newly_rendered: int
    resumed_skipped: int
    total_completed: int
    skipped_count: int = 0
    skip_counts_by_reason: dict[str, int] = Field(default_factory=dict)
    too_short_expanded: int = 0
    stage_timings_sec: dict[str, float] = Field(default_factory=dict)
    model_load_timings_sec: dict[str, float] = Field(default_factory=dict)
    items: list[BatchCheckpointItem]


class ScriptEvalItemResult(BaseModel):
    """Single-topic evaluation outcome from `kidstube eval-scripts`."""

    index: int
    topic_key: str
    format_id: str
    passed: bool
    skipped: bool = False
    attempts: int
    too_short_expanded: bool = False
    hook_type: str | None = None
    max_similarity: float = 0.0
    flagged_for_review: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)
    review_flags: list[str] = Field(default_factory=list)


class ScriptEvalReport(BaseModel):
    """Aggregate summary emitted by `kidstube eval-scripts`."""

    provider_name: str
    is_mock: bool
    notice: str
    requested_n: int
    passed_count: int
    skipped_count: int
    pass_rate: float
    avg_attempts: float
    flagged_count: int
    too_short_expanded: int = 0
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    variety_stats: dict[str, Any] = Field(default_factory=dict)
    items: list[ScriptEvalItemResult] = Field(default_factory=list)


class FetchSummary(BaseModel):
    """Summary returned by `python -m app.cli fetch` after importing Kaggle outputs."""

    source: str
    dest_dir: str
    imported_count: int
    skipped_existing_count: int
    imported_video_ids: list[int] = Field(default_factory=list)
    imported_assets_count: int = 0
    skipped_existing_assets_count: int = 0
    audio_debug_count: int = 0


class MockPurgeSummary(BaseModel):
    """Summary returned by `kidstube purge-mock`."""

    dry_run: bool = False
    confirmed: bool = True
    matched_count: int = 0
    deleted_video_ids: list[int] = Field(default_factory=list)
    deleted_titles: list[str] = Field(default_factory=list)


class KagglePushSummary(BaseModel):
    """Summary returned by `kidstube kaggle push` after pushing a parameterized notebook."""

    kernel_slug: str
    mode: Literal["assets", "batch", "check"]
    batch_n: int | None = None
    metadata_path: str
    notebook_path: str
    output: str = ""


class KaggleStatusSummary(BaseModel):
    """Summary returned by `kidstube kaggle status`."""

    kernel_slug: str
    status_output: str


class ReviewDecisionResult(BaseModel):
    """Outcome of approving or rejecting a video in the Mac review queue."""

    video_id: int
    run_id: str
    title: str
    review_status: Literal["pending_review", "approved", "rejected"]
    safety_cleared: bool = False
    notes: str = ""


class PublishBatchSummary(BaseModel):
    """Summary returned by `python -m app.cli publish`."""

    attempted_count: int
    published_count: int
    dry_run: bool = False
    results: list[dict[str, Any]] = Field(default_factory=list)


class AssetRecord(BaseModel):
    """Single generated character pose or background asset tracked in assets/manifest.json."""

    asset_id: str
    kind: Literal["character", "background"]
    character_id: str | None = None
    pose: str | None = None
    name: str
    relative_path: str
    prompt: str
    seed: int
    model: str
    status: Literal["pending", "approved", "rejected"] = "pending"
    notes: str = ""
    created_at: str
    updated_at: str


class AssetManifest(BaseModel):
    """Curated asset library manifest stored at assets/manifest.json."""

    version: int = 1
    assets: list[AssetRecord] = Field(default_factory=list)
    updated_at: str


class AssetBuildSummary(BaseModel):
    """Summary emitted by `kidstube build-assets`."""

    assets_dir: str
    manifest_path: str
    provider_name: str
    model_id: str
    newly_generated: int
    skipped_existing: int
    total_assets: int
    pending_count: int
    approved_count: int
    rejected_count: int


class AssetDecisionResult(BaseModel):
    """Outcome of approving, rejecting, or regenerating an asset."""

    asset_id: str
    kind: Literal["character", "background"]
    name: str
    status: Literal["pending", "approved", "rejected"]
    relative_path: str
    seed: int
    notes: str = ""


class TrendSignal(BaseModel):
    """Raw candidate signal collected from festivals, YouTube Suggest, or public RSS."""

    raw_title: str
    raw_description: str = ""
    source: str
    country: str = "US"
    signal_score: float = Field(default=0.5, ge=0.0, le=1.0)
    suggested_format: str | None = None
    category: Literal["evergreen", "trend_seasonal", "experiment"] = "trend_seasonal"
    metadata: dict[str, Any] = Field(default_factory=dict)


class TrendCandidateRecord(BaseModel):
    """Scored, safety-checked, deduplicated topic candidate stored in DB or trend_pool.yaml."""

    topic_key: str
    title: str
    theme: str
    format_id: str
    category: Literal["evergreen", "trend_seasonal", "experiment"] = "trend_seasonal"
    source: str
    language: str = "en"
    score: float = Field(default=0.5, ge=0.0, le=1.0)
    status: Literal["candidate", "selected", "skipped", "rejected"] = "candidate"
    rejection_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TrendRefreshSummary(BaseModel):
    """Summary returned by `kidstube topics refresh` or `POST /topics/refresh`."""

    fetched_signals: int
    accepted_candidates: int
    rejected_safety: int
    rejected_offtopic: int
    deduplicated: int
    saved_to_db: int
    pool_file: str | None = None
    warnings: list[str] = Field(default_factory=list)
    candidates: list[TrendCandidateRecord] = Field(default_factory=list)


class TopicPlanSummary(BaseModel):
    """Preview of mix-weighted N-topic selection returned by `kidstube topics plan`."""

    requested_n: int
    mix_weights: dict[str, float]
    category_counts: dict[str, int] = Field(default_factory=dict)
    selected: list[TopicCandidate] = Field(default_factory=list)


class AnalyticsSyncSummary(BaseModel):
    """Summary emitted by `kidstube analytics sync` or `kidstube analytics import-csv`."""

    source: str
    videos_checked: int
    rows_upserted: int
    warnings: list[str] = Field(default_factory=list)
    synced_video_ids: list[int] = Field(default_factory=list)


class OptimizerArmSummary(BaseModel):
    """Single Beta-Bernoulli arm posterior for an attribute variant."""

    arm_key: str
    attribute_type: str
    variant: str
    alpha: float
    beta: float
    pulls: int
    reward_sum: float
    mean_reward: float


class ExperimentRecord(BaseModel):
    """Tracked A/B or bandit experiment across an attribute key."""

    id: int
    name: str
    hypothesis: str
    attribute_key: str
    variant_a: str
    variant_b: str
    status: str
    winner: str | None = None
    variant_a_pulls: int = 0
    variant_a_mean: float = 0.0
    variant_b_pulls: int = 0
    variant_b_mean: float = 0.0


class AnalyticsReportSummary(BaseModel):
    """Consolidated analytics, optimizer posteriors, and experiment summary."""

    total_uploaded_videos: int
    total_metric_rows: int
    total_views: int
    avg_pct_viewed: float
    avg_pct_swiped_away: float
    analytics_scope_granted: bool
    top_videos: list[dict[str, Any]] = Field(default_factory=list)
    arms: list[OptimizerArmSummary] = Field(default_factory=list)
    experiments: list[ExperimentRecord] = Field(default_factory=list)
