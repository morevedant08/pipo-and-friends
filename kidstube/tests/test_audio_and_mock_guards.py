"""Tests for Kokoro local/HF loading, audio mix/guards, audio_debug, check mode, and mock purge."""

from __future__ import annotations

import json
import math
import shutil
import sys
import wave
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.main import create_app
from app.cli import main as cli_main
from app.core.config import PACKAGE_ROOT, ConfigBundle
from app.db.models import ContentAttribute, RenderJob, SafetyResult, Script, Topic, Upload, Video
from app.pipeline.runner import execute_single_video_job
from app.providers.factory import ProviderRegistry, build_providers
from app.providers.kokoro_tts import (
    KokoroTTSProvider,
    _to_pcm16_samples,
    run_kokoro_character_voice_check,
)
from app.providers.mock_llm import MockLLMProvider
from app.publish.kaggle_fetch import import_batch_directory
from app.publish.publisher import publish_approved_videos
from app.publish.review_queue import (
    MOCK_BADGE_LABEL,
    MockVideoError,
    list_review_items,
    set_review_decision,
)
from app.render.audio_metrics import (
    AudioValidationError,
    measure_media_audio_stats,
    measure_wav_stats,
    probe_audio_stream,
)
from app.render.ffmpeg_renderer import render_short_video
from app.schemas.pipeline import BatchVideoMetadata, SceneLine, TopicCandidate


def _sample_script(test_config: ConfigBundle):
    topic = TopicCandidate(
        topic_key="audio_guard_test",
        title="Why Do Stars Twinkle?",
        theme="Air bends starlight",
        format_id="fun_fact",
    )
    fmt = test_config.formats.get_format("fun_fact")
    draft, _ = MockLLMProvider().generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )
    return draft


def _modulated_speech_bursts(
    duration_sec: float, sample_rate: int = 24000, amplitude: float = 0.3
) -> list[float]:
    """Generate speech-like amplitude-modulated float32 bursts peaking near `amplitude`."""
    total = max(int(duration_sec * sample_rate), 1)
    out: list[float] = []
    for i in range(total):
        t = i / sample_rate
        # Syllable modulation ~4 Hz over 220 Hz + 440 Hz carrier
        syllable_env = 0.55 + 0.45 * math.sin(2.0 * math.pi * 4.0 * t)
        carrier = 0.72 * math.sin(2.0 * math.pi * 220.0 * t) + 0.28 * math.sin(
            2.0 * math.pi * 440.0 * t
        )
        out.append(round(amplitude * syllable_env * carrier, 6))
    return out


class _FakeGPUTensor:
    """Minimal torch.Tensor lookalike living on a simulated GPU."""

    def __init__(self, data: list[float], dtype: str = "torch.float32") -> None:
        self._data = data
        self.dtype = dtype
        self._on_cpu = False

    def detach(self) -> _FakeGPUTensor:
        return self

    def cpu(self) -> _FakeGPUTensor:
        copied = _FakeGPUTensor(self._data, dtype=self.dtype)
        copied._on_cpu = True
        return copied

    def float(self) -> _FakeGPUTensor:
        return self

    def tolist(self) -> list[float]:
        assert self._on_cpu, "GPU tensor must be moved via .cpu() before .tolist()"
        return list(self._data)


def test_float_to_int16_scaling_overshoot_nan_and_gpu_tensor() -> None:
    # Float values > 1.5 must clamp & scale uniformly, NEVER collapse to unscaled int `2`
    pcm = _to_pcm16_samples([0.5, 1.8, -1.8, float("nan"), float("inf")])
    assert pcm[0] == 16384
    assert pcm[1] == 32767
    assert pcm[2] == -32767
    assert pcm[3] == 0
    assert pcm[4] == 0

    # Explicit int list stays unscaled clamped PCM16
    assert _to_pcm16_samples([12000, -40000]) == [12000, -32767]

    # Fake GPU bfloat16 tensor moves to CPU and scales to [-32767, 32767]
    tensor = _FakeGPUTensor([0.0, 0.3, -0.3], dtype="torch.bfloat16")
    t_pcm = _to_pcm16_samples(tensor)
    assert t_pcm == [0, 9830, -9830]


def test_kokoro_loads_local_dir_with_kmodel_or_hf_repo_and_validates_files(
    test_config: ConfigBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/espeak-ng")

    # Fake numpy, soundfile, torch, kokoro
    for mod_name in ("numpy", "soundfile"):
        monkeypatch.setitem(sys.modules, mod_name, ModuleType(mod_name))

    fake_torch = ModuleType("torch")
    fake_cuda = ModuleType("torch.cuda")
    fake_cuda.is_available = lambda: False  # type: ignore[attr-defined]
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    kmodel_calls: list[dict[str, Any]] = []
    kpipeline_calls: list[dict[str, Any]] = []
    voice_args_seen: list[str] = []

    class _FakeKModel:
        def __init__(
            self,
            repo_id: str | None = None,
            config: str | None = None,
            model: str | None = None,
        ) -> None:
            kmodel_calls.append({"repo_id": repo_id, "config": config, "model": model})
            self.device = "cpu"

        def to(self, device: str) -> _FakeKModel:
            self.device = device
            return self

        def eval(self) -> _FakeKModel:
            return self

    class _FakeKPipeline:
        def __init__(
            self,
            lang_code: str,
            repo_id: str | None = None,
            model: Any = True,
        ) -> None:
            kpipeline_calls.append({"lang_code": lang_code, "repo_id": repo_id, "model": model})

        def __call__(self, text: str, voice: str, speed: float):
            voice_args_seen.append(voice)
            # Yield 2 chunks per line to test multi-chunk concatenation
            half = max(0.6, len(text.split()) * 0.15)
            yield ("gs1", "ps1", _modulated_speech_bursts(half, 24000, amplitude=0.3))
            yield ("gs2", "ps2", _modulated_speech_bursts(half, 24000, amplitude=0.3))

    fake_kokoro = ModuleType("kokoro")
    fake_kokoro.KModel = _FakeKModel  # type: ignore[attr-defined]
    fake_kokoro.KPipeline = _FakeKPipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro", fake_kokoro)

    draft = _sample_script(test_config)
    models_root = tmp_path / "models"
    local_dir = models_root / "tts_kokoro"
    (local_dir / "voices").mkdir(parents=True)

    # 1. Incomplete local dir gives explicit missing-file errors
    provider_missing_cfg = KokoroTTSProvider(
        models_dir=models_root, languages=test_config.languages
    )
    with pytest.raises(RuntimeError, match="config.json"):
        provider_missing_cfg.synthesize_script(
            draft, test_config.character_bible, tmp_path / "o1"
        )

    (local_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="kokoro-v1_0.pth"):
        provider_missing_cfg.synthesize_script(draft, test_config.character_bible, tmp_path / "o2")

    (local_dir / "kokoro-v1_0.pth").write_bytes(b"weights")
    with pytest.raises(RuntimeError, match="voices"):
        provider_missing_cfg.synthesize_script(draft, test_config.character_bible, tmp_path / "o3")

    # Populate voice files except one character voice -> missing voice error
    (local_dir / "voices" / "am_puck.pt").write_bytes(b"v")
    with pytest.raises(RuntimeError, match="voice file not found"):
        provider_missing_cfg.synthesize_script(draft, test_config.character_bible, tmp_path / "o4")

    # Populate all voice files -> loads KModel locally and never passes folder path as repo_id!
    for vid in test_config.languages.languages["en"].kokoro_voices.values():
        (local_dir / "voices" / f"{vid}.pt").write_bytes(b"v")

    kmodel_calls.clear()
    kpipeline_calls.clear()
    voice_args_seen.clear()
    provider_local = KokoroTTSProvider(models_dir=models_root, languages=test_config.languages)
    res_local = provider_local.synthesize_script(
        draft, test_config.character_bible, tmp_path / "ok"
    )
    assert res_local.sample_rate == 24000
    assert Path(res_local.combined_audio_path).exists()
    assert len(kmodel_calls) == 1
    assert kmodel_calls[0]["config"] == str(local_dir / "config.json")
    assert kmodel_calls[0]["model"] == str(local_dir / "kokoro-v1_0.pth")
    assert kmodel_calls[0]["repo_id"] == "hexgrad/Kokoro-82M"
    assert kpipeline_calls[0]["repo_id"] == "hexgrad/Kokoro-82M"
    assert isinstance(kpipeline_calls[0]["model"], _FakeKModel)
    assert all(v.endswith(".pt") and str(local_dir / "voices") in v for v in voice_args_seen)

    # 2. When local dir is absent -> loads from HF repo_id directly
    kmodel_calls.clear()
    kpipeline_calls.clear()
    voice_args_seen.clear()
    provider_hf = KokoroTTSProvider(
        models_dir=tmp_path / "empty_models", languages=test_config.languages
    )
    provider_hf.synthesize_script(draft, test_config.character_bible, tmp_path / "hf")
    assert kmodel_calls == []
    assert kpipeline_calls[0]["repo_id"] == "hexgrad/Kokoro-82M"
    assert all(not v.endswith(".pt") for v in voice_args_seen)


def test_silent_voice_guard_triggers_before_padding(
    test_config: ConfigBundle, tmp_path: Path
) -> None:
    draft = _sample_script(test_config)

    # 1. Peak < 0.02 even across normal length
    def silent_factory(_lang: str):
        return lambda text, voice, speed: [("g", "p", [0.005] * (24000 * 2))]

    with pytest.raises(AudioValidationError, match=r"\[silent_voice\]"):
        KokoroTTSProvider(
            languages=test_config.languages, pipeline_factory=silent_factory
        ).synthesize_script(draft, test_config.character_bible, tmp_path / "s1")

    # 2. Empty generator (0 samples)
    def empty_factory(_lang: str):
        return lambda text, voice, speed: iter(())

    with pytest.raises(AudioValidationError, match=r"\[silent_voice\]"):
        KokoroTTSProvider(
            languages=test_config.languages, pipeline_factory=empty_factory
        ).synthesize_script(draft, test_config.character_bible, tmp_path / "s2")

    # 3. Implausibly short duration for word count (e.g. 0.05s burst at full peak)
    def tiny_dur_factory(_lang: str):
        return lambda text, voice, speed: [("g", "p", _modulated_speech_bursts(0.05, 24000, 0.5))]

    with pytest.raises(AudioValidationError, match=r"\[silent_voice\]"):
        KokoroTTSProvider(
            languages=test_config.languages, pipeline_factory=tiny_dur_factory
        ).synthesize_script(draft, test_config.character_bible, tmp_path / "s3")


def test_voice_inaudible_guard_on_loud_bgm_vs_normal_mix(
    tiny_test_config: ConfigBundle, tmp_path: Path
) -> None:
    draft = _sample_script(tiny_test_config)

    def good_kokoro(_lang: str):
        def _pipe(text: str, voice: str, speed: float):
            dur = max(1.0, len(text.split()) * 0.25)
            yield ("g", "p", _modulated_speech_bursts(dur, 24000, amplitude=0.3))

        return _pipe

    tts = KokoroTTSProvider(languages=tiny_test_config.languages, pipeline_factory=good_kokoro)
    voice_res = tts.synthesize_script(draft, tiny_test_config.character_bible, tmp_path / "v")
    assert len(voice_res.line_metrics) == 1 + len(draft.scenes)
    assert all(m.sample_rate == 24000 and m.peak >= 0.02 for m in voice_res.line_metrics)

    from app.schemas.pipeline import VisualAsset

    card_path = tmp_path / "card.png"
    Image.new("RGB", (270, 480), (40, 120, 200)).save(card_path)
    title_asset = VisualAsset(
        scene_number=0,
        image_path=str(card_path),
        prompt_used="title",
        character_ids=["pipo"],
        provider_name="mock_image",
    )
    scene_assets = [
        VisualAsset(
            scene_number=s.scene_number,
            image_path=str(card_path),
            prompt_used="scene",
            character_ids=[s.speaker_id],
            provider_name="mock_image",
        )
        for s in draft.scenes
    ]

    # Overpowering BGM triggers [voice_inaudible]
    loud_bgm_cfg = replace(
        tiny_test_config,
        settings=tiny_test_config.settings.model_copy(
            update={
                "render": tiny_test_config.settings.render.model_copy(
                    update={
                        "bgm_target_below_voice_db": None,
                        "bgm_volume_db": 10.0,
                        "enable_bgm_ducking": False,
                    }
                )
            }
        ),
    )
    with pytest.raises(AudioValidationError, match=r"\[voice_inaudible\]"):
        render_short_video(
            title_asset=title_asset,
            scene_assets=scene_assets,
            voice=voice_res,
            config=loud_bgm_cfg,
            output_dir=tmp_path / "loud_bgm_fail",
        )


@pytest.mark.slow
def test_local_fake_kokoro_render_speech_audible_and_louder_than_bgm(
    tiny_test_config: ConfigBundle,
    db_session: Session,
    tmp_path: Path,
) -> None:
    def fake_kokoro_factory(_lang: str):
        def _pipe(text: str, voice: str, speed: float):
            dur = max(1.0, len(text.split()) * 0.25)
            yield ("gs", "ps", _modulated_speech_bursts(dur, 24000, amplitude=0.3))

        return _pipe

    base_providers = build_providers(tiny_test_config)
    kokoro_tts = KokoroTTSProvider(
        languages=tiny_test_config.languages,
        pipeline_factory=fake_kokoro_factory,
        sample_rate=24000,
    )
    custom_providers = ProviderRegistry(
        llm=base_providers.llm,
        tts=kokoro_tts,
        image=base_providers.image,
        youtube=base_providers.youtube,
    )

    execution = execute_single_video_job(
        config=tiny_test_config,
        session=db_session,
        topic_seed_id="why_stars_twinkle",
        work_root_dir=tmp_path / "work",
        providers=custom_providers,
    )

    mp4_path = Path(execution.render.video_path)
    debug_dir = Path(execution.render.audio_debug_dir)
    voice_wav = debug_dir / "voice.wav"
    bgm_wav = debug_dir / "bgm.wav"
    report_json = debug_dir / "audio_report.json"

    assert mp4_path.exists()
    assert voice_wav.exists() and bgm_wav.exists() and report_json.exists()

    with wave.open(str(voice_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000

    stream_info = probe_audio_stream(mp4_path)
    assert stream_info.get("codec_name") == "aac"
    assert int(stream_info["sample_rate"]) == 24000

    mp4_stats = measure_media_audio_stats(mp4_path)
    voice_stats = measure_wav_stats(voice_wav)
    bgm_stats = measure_wav_stats(bgm_wav)
    report = json.loads(report_json.read_text(encoding="utf-8"))

    # Speech is genuinely audible in the final MP4 and well above BGM
    assert mp4_stats["mean_volume_db"] > -30.0
    assert mp4_stats["rms_db"] > -30.0
    assert (voice_stats.active_rms_db or voice_stats.rms_db) - bgm_stats.rms_db >= 6.0
    assert mp4_stats["rms_db"] > bgm_stats.rms_db + 6.0
    assert report["mix"]["amix_normalize"] is False
    assert report["mix"]["voice_over_bgm_db"] >= 6.0
    assert report["sample_rates"]["debug_wav_hz"] == 24000


def test_mode_check_character_voices_and_script_updates(
    test_config: ConfigBundle, tmp_path: Path
) -> None:
    def fake_kokoro(_lang: str):
        def _pipe(text: str, voice: str, speed: float):
            yield ("g", "p", _modulated_speech_bursts(1.6, 24000, amplitude=0.3))

        return _pipe

    provider = KokoroTTSProvider(languages=test_config.languages, pipeline_factory=fake_kokoro)
    out_dir = tmp_path / "kidstube_check"
    report = run_kokoro_character_voice_check(
        bible=test_config.character_bible,
        languages=test_config.languages,
        out_dir=out_dir,
        provider=provider,
    )
    assert report["voice_count"] == len(test_config.character_bible.characters)
    assert report["all_audible"] is True
    assert (out_dir / "voice_check_report.json").exists()
    for char in test_config.character_bible.characters:
        voice_id = provider.resolve_voice_id(char, "en")
        wav_file = out_dir / f"{char.id}_{voice_id}.wav"
        assert wav_file.exists()
        with wave.open(str(wav_file), "rb") as wf:
            assert wf.getframerate() == 24000
            assert wf.getnchannels() == 1

    script_src = (PACKAGE_ROOT / "kaggle" / "run_batch_kaggle.py").read_text(encoding="utf-8")
    assert '"voice-check"' in script_src
    assert 'CHECK_OUT_DIR = WORKING_ROOT / "kidstube_check"' in script_src
    sec3 = script_src.split("# ## 3.", 1)[1].split("# ## 4.", 1)[0]
    check_dl_block = sec3.split('if MODE == "check":', 1)[1].split(
        "elif not USE_MOCK_PROVIDERS:", 1
    )[0]
    assert '"tts_kokoro"' in check_dl_block
    assert '"llm_4bit"' not in check_dl_block
    assert '"image_flux2_klein_4b"' not in check_dl_block


def test_mock_labelling_refusals_and_purge_mock_cli(
    test_config: ConfigBundle,
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_dir = tmp_path / "mixed_batch"
    debug_dir = batch_dir / "audio_debug" / "video_002_real"
    debug_dir.mkdir(parents=True)
    mp4_a = batch_dir / "video_001_mock.mp4"
    mp4_b = batch_dir / "video_002_real.mp4"
    thumb_a = batch_dir / "video_001_mock_thumb.png"
    thumb_b = batch_dir / "video_002_real_thumb.png"
    mp4_a.write_bytes(b"mp4a")
    mp4_b.write_bytes(b"mp4b")
    Image.new("RGB", (16, 16), (255, 0, 0)).save(thumb_a)
    Image.new("RGB", (16, 16), (0, 255, 0)).save(thumb_b)
    (debug_dir / "voice.wav").write_bytes(b"RIFF")
    (debug_dir / "audio_report.json").write_text('{"ok": true}', encoding="utf-8")

    scene = SceneLine(
        scene_number=1,
        speaker_id="pipo",
        speaker_name="Pipo",
        line="Look up at the bright twinkling stars in the night sky!",
        on_screen_caption="Twinkling stars!",
        visual_prompt="Pipo smiling",
    )
    meta_mock = BatchVideoMetadata(
        batch_index=0,
        run_id="mock_run_1",
        topic_key="mock_topic_1",
        title="Mock Test Video",
        description="Mock desc",
        hashtags=["#kids"],
        format_id="moral_mini_story",
        category="evergreen",
        language="en",
        hook="Look up!",
        hook_type="curiosity_question",
        lesson_or_fact="Be kind.",
        spoken_word_count=85,
        duration_sec=35.0,
        width=1080,
        height=1920,
        fps=30,
        characters_used=["pipo"],
        scenes=[scene],
        video_filename=mp4_a.name,
        thumbnail_filename=thumb_a.name,
        providers={
            "llm": "mock_llm",
            "tts": "mock_tts",
            "image": "mock_image",
            "render": "mock_ffmpeg_tiny",
            "youtube": "mock",
        },
        created_at="2026-12-15T00:00:00Z",
    )
    meta_real = meta_mock.model_copy(
        update={
            "batch_index": 1,
            "run_id": "real_run_2",
            "topic_key": "real_topic_2",
            "title": "Real Kaggle Video",
            "video_filename": mp4_b.name,
            "thumbnail_filename": thumb_b.name,
            "providers": {
                "llm": "local_hf_4bit",
                "tts": "kokoro",
                "image": "flux2_klein",
                "render": "ffmpeg",
                "youtube": "mock",
            },
        }
    )
    (batch_dir / "video_001_mock.json").write_text(meta_mock.model_dump_json(), encoding="utf-8")
    (batch_dir / "video_002_real.json").write_text(meta_real.model_dump_json(), encoding="utf-8")

    fetch_summary = import_batch_directory(batch_dir, db_session, assets_dir=tmp_path / "assets")
    assert fetch_summary.imported_count == 2
    assert fetch_summary.audio_debug_count == 1
    assert (debug_dir / "audio_report.json").exists()

    queue = list_review_items(db_session)
    mock_item = next(item for item in queue if item["run_id"] == "mock_run_1")
    real_item = next(item for item in queue if item["run_id"] == "real_run_2")

    assert mock_item["is_mock"] is True
    assert mock_item["mock_badge_label"] == MOCK_BADGE_LABEL
    assert mock_item["providers"]["tts"] == "mock_tts"
    assert real_item["is_mock"] is False
    assert real_item["providers"] == {
        "llm": "local_hf_4bit",
        "tts": "kokoro",
        "image": "flux2_klein",
        "render": "ffmpeg",
    }

    with pytest.raises(MockVideoError, match=MOCK_BADGE_LABEL):
        set_review_decision(db_session, int(mock_item["video_id"]), "approved")
    with pytest.raises(MockVideoError, match=MOCK_BADGE_LABEL):
        publish_approved_videos(
            config=test_config, session=db_session, video_id=int(mock_item["video_id"])
        )

    app = create_app(config=test_config)
    with TestClient(app) as client:
        html = client.get("/review").text
        assert "MOCK - test audio/art" in html
        resp = client.post(f"/review/{mock_item['video_id']}/approve", json={})
        assert resp.status_code == 400
        assert "MOCK - test audio/art" in resp.json()["detail"]

    # Interactive decline keeps mock video intact; confirmation deletes ONLY mock video
    monkeypatch.setattr("app.cli.load_config", lambda settings_file=None: test_config)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "n")
    assert cli_main(["purge-mock"]) == 1
    assert db_session.get(Video, int(mock_item["video_id"])) is not None

    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")
    assert cli_main(["purge-mock"]) == 0
    db_session.expire_all()
    assert db_session.get(Video, int(mock_item["video_id"])) is None
    assert db_session.get(Video, int(real_item["video_id"])) is not None
    assert db_session.scalar(select(Topic).where(Topic.topic_key == "mock_topic_1")) is None
    assert db_session.scalar(select(Topic).where(Topic.topic_key == "real_topic_2")) is not None
    assert db_session.scalars(
        select(Upload).where(Upload.video_id == int(mock_item["video_id"]))
    ).all() == []
    assert db_session.scalars(
        select(RenderJob).where(RenderJob.video_id == int(mock_item["video_id"]))
    ).all() == []
    assert db_session.scalars(
        select(ContentAttribute).where(ContentAttribute.video_id == int(mock_item["video_id"]))
    ).all() == []
    assert db_session.scalars(
        select(SafetyResult).where(SafetyResult.video_id == int(mock_item["video_id"]))
    ).all() == []
    assert db_session.scalar(select(Script).where(Script.title == "Mock Test Video")) is None


def test_batch_stages_llm_once_and_unloads_before_tts(
    tiny_test_config: ConfigBundle,
    db_session: Session,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    base = build_providers(tiny_test_config)

    class _TrackingLLM(type(base.llm)):  # type: ignore[misc]
        def __init__(self) -> None:
            self._delegate = MockLLMProvider()
            self.last_model_load_sec = 1.25

        @property
        def provider_name(self) -> str:
            return "mock_llm"

        def generate_script(self, *args: Any, **kwargs: Any):
            events.append("llm_generate")
            return self._delegate.generate_script(*args, **kwargs)

        def unload(self) -> None:
            events.append("llm_unload")

    class _TrackingTTS(type(base.tts)):  # type: ignore[misc]
        def __init__(self) -> None:
            self._delegate = base.tts

        @property
        def provider_name(self) -> str:
            return "mock_tts"

        def synthesize_script(self, *args: Any, **kwargs: Any):
            events.append("tts_synth")
            return self._delegate.synthesize_script(*args, **kwargs)

    # Avoid real FFmpeg render during fast order verification; mock render_short_video
    from app.pipeline import batch as batch_mod
    from app.pipeline import runner as runner_mod
    from app.schemas.pipeline import RenderResult

    def _fast_render(
        title_asset: Any, scene_assets: Any, voice: Any, config: Any, output_dir: Path
    ):
        events.append("render")
        mp4 = output_dir / "short.mp4"
        thumb = output_dir / "thumb.png"
        bgm = output_dir / "audio" / "bgm.wav"
        dbg = output_dir / "audio_debug"
        dbg.mkdir(parents=True, exist_ok=True)
        bgm.parent.mkdir(parents=True, exist_ok=True)
        mp4.write_bytes(b"mp4")
        Image.new("RGB", (16, 16), (0, 200, 100)).save(thumb)
        bgm.write_bytes(b"RIFF")
        (dbg / "voice.wav").write_bytes(b"RIFF")
        (dbg / "bgm.wav").write_bytes(b"RIFF")
        (dbg / "audio_report.json").write_text('{"ok": true}', encoding="utf-8")
        return (
            RenderResult(
                video_path=str(mp4),
                thumbnail_path=str(thumb),
                bgm_audio_path=str(bgm),
                duration_sec=32.0,
                width=270,
                height=480,
                fps=10,
                captions_count=2,
                audio_debug_dir=str(dbg),
                audio_report_path=str(dbg / "audio_report.json"),
            ),
            [],
        )

    orig_render = runner_mod.render_short_video
    runner_mod.render_short_video = _fast_render  # type: ignore[assignment]
    try:
        summary = batch_mod.run_batch_pipeline(
            config=tiny_test_config,
            session=db_session,
            n=2,
            out_dir=tmp_path / "staged_out",
            providers=ProviderRegistry(
                llm=_TrackingLLM(),
                tts=_TrackingTTS(),
                image=base.image,
                youtube=base.youtube,
            ),
        )
    finally:
        runner_mod.render_short_video = orig_render  # type: ignore[assignment]

    assert summary.newly_rendered == 2
    assert summary.model_load_timings_sec["llm_load_sec"] == 1.25
    assert events == [
        "llm_generate",
        "llm_generate",
        "llm_unload",
        "tts_synth",
        "render",
        "tts_synth",
        "render",
    ]


def test_verify_batch_pass_and_fail_reports_and_contact_sheet(
    test_config: ConfigBundle,
    tmp_path: Path,
) -> None:
    import struct
    import subprocess

    from app.publish.verify import format_verify_batch_table, verify_batch_directory
    from app.schemas.pipeline import AssetManifest, AssetRecord

    draft = _sample_script(test_config)
    speakers_needed = sorted({s.speaker_id for s in draft.scenes} | {"pipo"})

    # Prepare approved manifest matching test_config
    assets_dir = tmp_path / "assets"
    (assets_dir / "backgrounds").mkdir(parents=True)
    Image.new("RGB", (32, 32), (100, 200, 255)).save(
        assets_dir / "backgrounds" / "garden.png"
    )
    asset_records: list[AssetRecord] = [
        AssetRecord(
            asset_id="bg__garden",
            kind="background",
            character_id=None,
            pose=None,
            name="garden",
            relative_path="backgrounds/garden.png",
            prompt="garden",
            seed=2,
            model="flux2_klein",
            status="approved",
            created_at="2026-12-16T00:00:00Z",
            updated_at="2026-12-16T00:00:00Z",
        ),
    ]
    for idx, cid in enumerate(speakers_needed, start=1):
        (assets_dir / cid).mkdir(parents=True)
        Image.new("RGBA", (32, 32), (255, 200, 0, 255)).save(assets_dir / cid / "happy.png")
        asset_records.append(
            AssetRecord(
                asset_id=f"{cid}__happy",
                kind="character",
                character_id=cid,
                pose="happy",
                name=f"{cid} (happy)",
                relative_path=f"{cid}/happy.png",
                prompt=cid,
                seed=idx,
                model="flux2_klein",
                status="approved",
                created_at="2026-12-16T00:00:00Z",
                updated_at="2026-12-16T00:00:00Z",
            )
        )
    manifest = AssetManifest(
        updated_at="2026-12-16T00:00:00Z",
        assets=asset_records,
    )
    (assets_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    updated_storage = test_config.settings.storage.model_copy(
        update={"assets_dir": str(assets_dir)}
    )
    cfg = replace(
        test_config,
        settings=test_config.settings.model_copy(update={"storage": updated_storage}),
    )

    batch_dir = tmp_path / "verify_batch"
    debug_dir = batch_dir / "audio_debug" / "video_001_good"
    debug_dir.mkdir(parents=True)
    mp4_path = batch_dir / "video_001_good.mp4"
    thumb_path = batch_dir / "video_001_good_thumb.png"
    Image.new("RGB", (64, 64), (40, 120, 200)).save(thumb_path)

    # Render fast 5-fps 1080x1920 31s animated MP4 (testsrc2) with -18 dB sine audio
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1080x1920:rate=5:duration=31.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:sample_rate=24000:duration=31.0",
            "-filter_complex",
            "[1:a]volume=1.0[aout]",
            "-map",
            "0:v",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "24000",
            "-ac",
            "1",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
    )

    # Write voice.wav (-18 dB) and bgm.wav (-38 dB)
    sr = 24000
    voice_pcm = [int(4500 * math.sin(2 * math.pi * 220 * i / sr)) for i in range(sr * 31)]
    bgm_pcm = [int(400 * math.sin(2 * math.pi * 440 * i / sr)) for i in range(sr * 31)]
    for wav_p, pcm in ((debug_dir / "voice.wav", voice_pcm), (debug_dir / "bgm.wav", bgm_pcm)):
        with wave.open(str(wav_p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))

    line_metrics = [
        {
            "scene_number": i,
            "speaker_id": "pipo",
            "voice_id": "am_puck",
            "word_count": 12,
            "duration_sec": 4.5,
            "peak": 0.25,
            "rms": 0.10,
            "peak_db": -12.0,
            "rms_db": -20.0,
            "sample_rate": sr,
        }
        for i in range(1 + len(draft.scenes))
    ]
    (debug_dir / "audio_report.json").write_text(
        json.dumps({"line_metrics": line_metrics}, indent=2), encoding="utf-8"
    )
    caption_timings = [
        {
            "text": f"Caption {i}",
            "speaker_name": "Pipo",
            "start_sec": round(i * 4.4, 2),
            "end_sec": round(i * 4.4 + 4.1, 2),
            "bbox": [43, 1280, 885, 1480],
        }
        for i in range(1 + len(draft.scenes))
    ]
    scene_timings = [
        {
            "scene_number": i,
            "speaker_id": "pipo",
            "start_sec": round(i * 4.5, 2),
            "end_sec": round((i + 1) * 4.5, 2),
        }
        for i in range(1 + len(draft.scenes))
    ]
    scene_comp = [
        {
            "scene_number": s.scene_number,
            "speaker_id": s.speaker_id,
            "requested_emotion": s.emotion,
            "used_pose": "happy",
            "character_asset_id": f"{s.speaker_id}__happy",
            "background_asset_id": "bg__garden",
            "used_background": "garden",
            "fallbacks": [],
        }
        for s in draft.scenes
    ]
    good_meta = BatchVideoMetadata(
        batch_index=0,
        run_id="good_run_01",
        topic_key="stars_good",
        title=draft.title,
        description=draft.description,
        hashtags=draft.hashtags,
        format_id=draft.format_id,
        category="evergreen",
        language=draft.language,
        hook=draft.hook,
        hook_type=draft.hook_type,
        lesson_or_fact=draft.lesson_or_fact,
        spoken_word_count=draft.spoken_word_count,
        duration_sec=31.0,
        width=1080,
        height=1920,
        fps=30,
        characters_used=draft.characters_used,
        scenes=[
            sc.model_copy(
                update={
                    "emotion": "happy",
                    "location": "garden",
                }
            )
            for sc in draft.scenes
        ],
        video_filename=mp4_path.name,
        thumbnail_filename=thumb_path.name,
        providers={
            "llm": "local_hf_4bit",
            "tts": "kokoro",
            "image": "flux2_klein",
            "render": "ffmpeg",
            "youtube": "mock",
        },
        scene_timings=scene_timings,
        caption_timings=caption_timings,
        scene_composition=scene_comp,
        created_at="2026-12-16T00:00:00Z",
    )
    (batch_dir / "video_001_good.json").write_text(
        good_meta.model_dump_json(indent=2), encoding="utf-8"
    )

    reports_out = tmp_path / "reports"
    report = verify_batch_directory(batch_dir, cfg, reports_dir=reports_out)
    table_text = format_verify_batch_table(report)
    assert report.all_passed is True
    assert report.passed_videos == 1
    assert Path(report.contact_sheet_path).exists()
    assert Path(report.audio_summary_path).exists()
    assert "Overall: PASS" in table_text

    # Mutate providers to mock -> verify-batch catches failure on check (a)
    bad_meta = good_meta.model_copy(
        update={
            "providers": {
                "llm": "mock_llm",
                "tts": "kokoro",
                "image": "flux2_klein",
                "render": "ffmpeg",
            }
        }
    )
    (batch_dir / "video_001_good.json").write_text(
        bad_meta.model_dump_json(indent=2), encoding="utf-8"
    )
    fail_report = verify_batch_directory(batch_dir, cfg, reports_dir=reports_out)
    assert fail_report.all_passed is False
    assert fail_report.videos[0].checks["a_providers"].passed is False
