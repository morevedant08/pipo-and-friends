"""Phase 3 tests: flux2_klein fake pipeline, cutout fallback, asset curation, and SceneComposer."""

from __future__ import annotations

import builtins
import json
import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy.orm import Session

from app.api.main import create_app
from app.core.config import ConfigBundle
from app.pipeline.batch import run_batch_pipeline
from app.providers.factory import build_providers
from app.providers.flux_image import Flux2KleinImageProvider
from app.providers.mock_llm import MockLLMProvider
from app.render.composer import SceneComposer
from app.render.ffmpeg_renderer import render_short_video
from app.schemas.pipeline import TopicCandidate
from app.visuals.assets import (
    approve_asset,
    assert_approved_assets_available,
    build_asset_library,
    load_asset_manifest,
    reject_asset,
    validate_asset_prompt,
)
from app.visuals.cutout import PINNED_REMBG_MODEL, cutout_character_rgba


def test_factory_registers_flux2_klein_without_eager_import(test_config: ConfigBundle) -> None:
    cfg = replace(
        test_config,
        env=test_config.env.model_copy(update={"image_provider": "flux2_klein"}),
    )
    registry = build_providers(cfg)
    assert isinstance(registry.image, Flux2KleinImageProvider)
    assert "diffusers" not in sys.modules


def test_flux2_klein_t4_fp16_cpu_offload_and_missing_kaggle_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider_missing = Flux2KleinImageProvider()
    real_import = builtins.__import__

    def fail_diffusers_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"torch", "diffusers"}:
            raise ImportError(f"Simulated missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_diffusers_import)
    with pytest.raises(RuntimeError, match=r"\.\[kaggle\]"):
        provider_missing.generate_raw_image("A cute yellow fox", 512, 512, seed=42)

    # Now test with fake torch + fake diffusers modules confirming T4 float16 & CPU offload
    monkeypatch.setattr(builtins, "__import__", real_import)
    recorded: dict[str, Any] = {"offload_called": False, "seed": None}

    class _FakeGenerator:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device

        def manual_seed(self, seed: int) -> _FakeGenerator:
            recorded["seed"] = seed
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "fake_float16"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "fake_bfloat16"  # type: ignore[attr-defined]
    fake_torch.Generator = _FakeGenerator  # type: ignore[attr-defined]

    class _FakePipeInstance:
        def enable_model_cpu_offload(self) -> None:
            recorded["offload_called"] = True

        def __call__(self, **kwargs: Any) -> Any:
            recorded["call_kwargs"] = kwargs
            img = Image.new("RGB", (kwargs["width"], kwargs["height"]), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.ellipse([(150, 150), (360, 360)], fill=(255, 183, 3))
            return types.SimpleNamespace(images=[img])

    class _FakeFlux2KleinPipeline:
        @classmethod
        def from_pretrained(cls, source: str, torch_dtype: Any = None) -> _FakePipeInstance:
            recorded["source"] = source
            recorded["torch_dtype"] = torch_dtype
            return _FakePipeInstance()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.Flux2KleinPipeline = _FakeFlux2KleinPipeline  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    provider = Flux2KleinImageProvider(enable_cpu_offload=True)
    out = provider.generate_character_pose(
        prompt="Pipo smiling on white background",
        raw_path=tmp_path / "raw.png",
        output_path=tmp_path / "out.png",
        gen_width=512,
        gen_height=512,
        seed=777,
    )
    assert out[0].exists()
    assert recorded["torch_dtype"] == "fake_float16"
    assert recorded["torch_dtype"] != "fake_bfloat16"
    assert recorded["offload_called"] is True
    assert recorded["seed"] == 777


def test_cutout_colour_key_primary_and_pinned_rembg_fallback() -> None:
    assert PINNED_REMBG_MODEL == "u2net"

    # 1. Clean solid white background + interior white eyes preserved by flood-fill colour key
    clean_img = Image.new("RGB", (320, 320), (255, 255, 255))
    draw = ImageDraw.Draw(clean_img)
    draw.ellipse([(60, 50), (260, 270)], fill=(255, 183, 3), outline=(43, 45, 66), width=8)
    draw.ellipse([(110, 110), (145, 145)], fill=(255, 255, 255))  # Interior white eye
    draw.ellipse([(175, 110), (210, 145)], fill=(255, 255, 255))

    fallback_called = False

    def _fail_if_called(img: Image.Image) -> Image.Image:
        nonlocal fallback_called
        fallback_called = True
        return img.convert("RGBA")

    cutout_ok, method_ok = cutout_character_rgba(
        clean_img, max_dim=320, rembg_remover=_fail_if_called
    )
    assert method_ok == "colour_key"
    assert fallback_called is False
    # Corners transparent; interior white eye remains opaque!
    assert cutout_ok.getpixel((0, 0))[3] == 0
    cx, cy = cutout_ok.width // 2, cutout_ok.height // 2
    assert cutout_ok.getpixel((cx, cy))[3] > 200

    # 2. Non-uniform busy background triggers rembg pinned u2net fallback
    busy_img = Image.new("RGB", (200, 200), (255, 255, 255))
    bdraw = ImageDraw.Draw(busy_img)
    for x in range(0, 200, 20):
        bdraw.rectangle([(x, 0), (x + 10, 200)], fill=(40, 180, 90))
    bdraw.ellipse([(50, 50), (150, 150)], fill=(255, 120, 0))

    def _fake_rembg(img: Image.Image) -> Image.Image:
        nonlocal fallback_called
        fallback_called = True
        rgba = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(rgba)
        d.ellipse([(50, 50), (150, 150)], fill=(255, 120, 0, 255))
        return rgba

    cutout_fb, method_fb = cutout_character_rgba(
        busy_img, max_dim=200, rembg_remover=_fake_rembg
    )
    assert fallback_called is True
    assert method_fb == "rembg_u2net"
    assert cutout_fb.getpixel((0, 0))[3] == 0


@pytest.mark.slow
def test_asset_prompt_blocklist_and_two_stage_curation_and_fetch(
    test_config: ConfigBundle, db_session: Session, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="blocklist"):
        validate_asset_prompt("Peppa Pig holding a Nike ball", test_config)

    # 1. Build mock asset library -> every asset starts status="pending" under pending/
    summary = build_asset_library(config=test_config, force_mock=True)
    assert summary.total_assets == (
        len(test_config.character_bible.characters) * len(test_config.assets.character_poses)
        + len(test_config.assets.backgrounds)
    )
    assert summary.pending_count == summary.total_assets
    assert summary.approved_count == 0

    manifest = load_asset_manifest(test_config.assets_dir)
    for rec in manifest.assets:
        assert rec.status == "pending"
        assert rec.relative_path.startswith("pending/")
        p = test_config.assets_dir / rec.relative_path
        assert p.exists()
        with Image.open(p) as im:
            if rec.kind == "character":
                assert max(im.size) <= test_config.assets.max_character_dim
                assert im.mode == "RGBA"
            else:
                assert im.size == (
                    test_config.assets.background_width,
                    test_config.assets.background_height,
                )

    # 2. Approval gating: SceneComposer & batch must fail EARLY before any assets are approved
    with pytest.raises(RuntimeError, match="approved"):
        assert_approved_assets_available(test_config)
    with pytest.raises(RuntimeError, match="approved"):
        SceneComposer.from_assets_dir(test_config)

    kaggle_cfg = replace(
        test_config,
        env=test_config.env.model_copy(update={"image_provider": "flux2_klein"}),
    )
    with pytest.raises(RuntimeError, match="approved"):
        run_batch_pipeline(
            config=kaggle_cfg,
            session=db_session,
            n=1,
            out_dir=tmp_path / "fail_early_batch",
        )

    # 3. Curate via FastAPI /assets endpoints: approve, reject, regenerate
    app = create_app(config=test_config)
    with TestClient(app) as client:
        html_resp = client.get("/assets")
        assert html_resp.status_code == 200
        assert "Asset Curation" in html_resp.text

        items_resp = client.get("/assets/items?status=pending")
        assert items_resp.status_code == 200
        assert len(items_resp.json()) == summary.total_assets

        media_resp = client.get("/assets/media/pipo__happy")
        assert media_resp.status_code == 200

        # Reject and regenerate pipo__sad
        rej_resp = client.post("/assets/pipo__sad/reject")
        assert rej_resp.status_code == 200
        assert rej_resp.json()["status"] == "rejected"
        assert rej_resp.json()["relative_path"].startswith("rejected/")

        regen_resp = client.post("/assets/pipo__sad/regenerate")
        assert regen_resp.status_code == 200
        assert regen_resp.json()["status"] == "pending"
        assert regen_resp.json()["seed"] > 4200

    # Approve Pipo, Luna, Bobo happy/talking + garden & night_sky backgrounds
    for aid in ["pipo__happy", "pipo__talking", "luna__talking", "bobo__happy", "bg__garden"]:
        res = approve_asset(test_config.assets_dir, aid)
        assert res.status == "approved"
        assert not res.relative_path.startswith("pending/")
        assert (test_config.assets_dir / res.relative_path).exists()

    # Verify SceneComposer strictly ignores pending/rejected assets (Grumpo not approved yet!)
    composer = SceneComposer.from_assets_dir(test_config)
    reject_asset(test_config.assets_dir, "grumpo__happy")
    fmt = test_config.formats.get_format("fun_fact")
    topic = TopicCandidate(
        topic_key="compose_test",
        title="Why Do Stars Twinkle?",
        theme="Starlight",
        format_id="fun_fact",
    )
    draft, _ = MockLLMProvider().generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )
    title_asset, scene_assets = composer.compose_script(draft, tmp_path / "composed_run")
    assert Path(title_asset.image_path).exists()
    assert len(scene_assets) == len(draft.scenes)
    for asset in [title_asset, *scene_assets]:
        with Image.open(asset.image_path) as im:
            assert im.size == (1080, 1920)
        assert "bg=garden" in asset.prompt_used

    # 4. End-to-end FFmpeg render check with composed scenes + captions (tiny 270x480 / 2.5s)
    from app.providers.mock_tts import MockTTSProvider

    voice = MockTTSProvider().synthesize_script(draft, test_config.character_bible, tmp_path / "v")
    tiny_cfg = replace(
        test_config,
        settings=test_config.settings.model_copy(
            update={
                "render": test_config.settings.render.model_copy(
                    update={
                        "width": 270,
                        "height": 480,
                        "fps": 10,
                        "preset": "ultrafast",
                        "ffmpeg_threads": 2,
                        "test_max_duration_sec": 2.5,
                    }
                )
            }
        ),
    )
    render_res, overlays = render_short_video(
        title_asset=title_asset,
        scene_assets=scene_assets,
        voice=voice,
        config=tiny_cfg,
        output_dir=tmp_path / "composed_run",
    )
    assert Path(render_res.video_path).exists()
    assert len(overlays) > 0

    # 5. Fetch Kaggle asset outputs into a fresh Mac assets_dir (stays pending!)
    from app.publish.kaggle_fetch import fetch_kaggle_batch

    mac_assets = tmp_path / "mac_assets"
    fetch_summary = fetch_kaggle_batch(
        config=replace(
            test_config,
            settings=test_config.settings.model_copy(
                update={
                    "storage": test_config.settings.storage.model_copy(
                        update={"assets_dir": str(mac_assets)}
                    )
                }
            ),
        ),
        session=db_session,
        from_dir=test_config.assets_dir,
    )
    assert fetch_summary.imported_assets_count == summary.total_assets
    fetched_manifest = load_asset_manifest(mac_assets)
    # Every fetched asset on Mac stays status="pending" until curated via /assets
    assert all(r.status == "pending" for r in fetched_manifest.assets)
    assert json.loads((mac_assets / "manifest.json").read_text(encoding="utf-8"))["assets"]
