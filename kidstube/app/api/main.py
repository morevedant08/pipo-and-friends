"""FastAPI server exposing health, config inspection, review queue UI, and mock runs."""

from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import ConfigBundle, load_config
from app.core.logging import setup_logging
from app.db.models import Video
from app.db.session import create_db_engine, create_session_factory, get_session, init_db
from app.pipeline.runner import run_mock_pipeline
from app.publish.review_queue import (
    MockVideoError,
    clear_video_safety_flag,
    list_review_items,
    set_review_decision,
)
from app.schemas.pipeline import AssetDecisionResult, MockRunSummary, ReviewDecisionResult
from app.topics.selector import select_batch_topics
from app.topics.trends import list_topic_records, refresh_trend_candidates
from app.visuals.assets import (
    approve_asset,
    list_asset_records,
    load_asset_manifest,
    regenerate_asset,
    reject_asset,
)


class MockRunRequest(BaseModel):
    """Optional overrides when triggering a Phase 1 mock run via HTTP."""

    topic_seed_id: str | None = None
    format_override: str | None = None


class ReviewActionRequest(BaseModel):
    """Optional review notes and safety clearance passed when reviewing a video."""

    notes: str = ""
    clear_safety_flag: bool = False


def get_config_dep(request: Request) -> ConfigBundle:
    """Resolve the application's ConfigBundle from FastAPI app state."""
    return request.app.state.config  # type: ignore[no-any-return]


def get_db_dep(request: Request) -> Generator[Session, None, None]:
    """Yield a scoped database session from FastAPI app state."""
    yield from get_session(request.app.state.session_factory)


ConfigDep = Annotated[ConfigBundle, Depends(get_config_dep)]
DbDep = Annotated[Session, Depends(get_db_dep)]


def create_app(config: ConfigBundle | None = None) -> FastAPI:
    """Create and configure the kidstube FastAPI application."""
    cfg = config or load_config()
    setup_logging(cfg.env.log_level)

    engine = create_db_engine(cfg.env.database_url)
    session_factory = create_session_factory(engine)
    scheduler = BackgroundScheduler()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        init_db(engine)
        application.state.config = cfg
        application.state.engine = engine
        application.state.session_factory = session_factory
        application.state.scheduler = scheduler
        yield
        if scheduler.running:
            scheduler.shutdown(wait=False)
        engine.dispose()

    app = FastAPI(
        title="Pipo & Friends (kidstube) API",
        version="0.1.0",
        description="Automated AI kids' educational & entertainment Shorts system",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(bundle: ConfigDep) -> dict[str, Any]:
        return {
            "status": "ok",
            "channel": bundle.settings.channel.name,
            "codename": bundle.settings.channel.codename,
            "phase": 4,
            "providers": {
                "llm": bundle.effective_llm_provider,
                "tts": bundle.effective_tts_provider,
                "image": bundle.effective_image_provider,
                "youtube": bundle.effective_youtube_provider,
            },
            "publish_guardrails": {
                "default_privacy_status": bundle.settings.publish.default_privacy_status,
                "self_declared_made_for_kids": bundle.settings.publish.self_declared_made_for_kids,
            },
        }

    @app.get("/characters")
    def list_characters(bundle: ConfigDep) -> dict[str, Any]:
        return bundle.character_bible.model_dump()

    @app.get("/formats")
    def list_formats(bundle: ConfigDep) -> dict[str, Any]:
        return bundle.formats.model_dump()

    @app.get("/topics")
    def list_topics(
        db: DbDep,
        status: str | None = None,
        category: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        return list_topic_records(
            db,
            status_filter=status,
            category_filter=category,
            limit=limit,
        )

    @app.post("/topics/refresh")
    def refresh_topics_endpoint(
        bundle: ConfigDep,
        db: DbDep,
        offline: bool = True,
        save_pool: bool = False,
    ) -> dict[str, Any]:
        return refresh_trend_candidates(
            bundle,
            db,
            offline=offline,
            save_pool=save_pool,
        ).model_dump()

    @app.get("/topics/plan")
    def plan_topics_endpoint(
        bundle: ConfigDep,
        db: DbDep,
        n: int = 6,
        format_override: str | None = None,
    ) -> dict[str, Any]:
        return select_batch_topics(
            bundle,
            db,
            n=n,
            format_override=format_override,
        ).model_dump()

    @app.get("/videos")
    def list_videos(db: DbDep) -> list[dict[str, Any]]:
        rows = db.scalars(select(Video).order_by(Video.id.desc())).all()
        return [
            {
                "id": v.id,
                "run_id": v.run_id,
                "title": v.title,
                "format_id": v.format_id,
                "language": v.language,
                "video_path": v.video_path,
                "thumbnail_path": v.thumbnail_path,
                "duration_sec": v.duration_sec,
                "width": v.width,
                "height": v.height,
                "status": v.status,
                "created_at": v.created_at.isoformat(),
            }
            for v in rows
        ]

    @app.post("/runs/mock", response_model=MockRunSummary)
    def trigger_mock_run(
        bundle: ConfigDep,
        db: DbDep,
        payload: MockRunRequest | None = None,
    ) -> MockRunSummary:
        req = payload or MockRunRequest()
        try:
            return run_mock_pipeline(
                config=bundle,
                session=db,
                topic_seed_id=req.topic_seed_id,
                format_override=req.format_override,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/review", response_class=HTMLResponse)
    def review_ui(bundle: ConfigDep) -> HTMLResponse:
        ui_path = bundle.root_dir / "review" / "index.html"
        if not ui_path.exists():
            raise HTTPException(status_code=404, detail="Review UI template not found.")
        return HTMLResponse(ui_path.read_text(encoding="utf-8"))

    @app.get("/review/items")
    def get_review_items(db: DbDep, status: str | None = None) -> list[dict[str, Any]]:
        return list_review_items(session=db, status_filter=status)

    @app.get("/review/media/{video_id}/video")
    def stream_review_video(video_id: int, db: DbDep) -> FileResponse:
        video = db.get(Video, video_id)
        if video is None or not Path(video.video_path).exists():
            raise HTTPException(status_code=404, detail="Video file not found.")
        return FileResponse(video.video_path, media_type="video/mp4")

    @app.get("/review/media/{video_id}/thumb")
    def stream_review_thumb(video_id: int, db: DbDep) -> FileResponse:
        video = db.get(Video, video_id)
        if video is None or not Path(video.thumbnail_path).exists():
            raise HTTPException(status_code=404, detail="Thumbnail file not found.")
        return FileResponse(video.thumbnail_path, media_type="image/png")

    @app.post("/review/{video_id}/approve", response_model=ReviewDecisionResult)
    def approve_video(
        video_id: int,
        db: DbDep,
        payload: ReviewActionRequest | None = None,
    ) -> ReviewDecisionResult:
        try:
            return set_review_decision(
                session=db,
                video_id=video_id,
                decision="approved",
                notes=payload.notes if payload else "",
                clear_safety_flag=payload.clear_safety_flag if payload else False,
            )
        except MockVideoError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/review/{video_id}/clear-safety", response_model=ReviewDecisionResult)
    def clear_safety_endpoint(
        video_id: int,
        db: DbDep,
        payload: ReviewActionRequest | None = None,
    ) -> ReviewDecisionResult:
        try:
            return clear_video_safety_flag(
                session=db,
                video_id=video_id,
                notes=payload.notes if payload else "",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/review/{video_id}/reject", response_model=ReviewDecisionResult)
    def reject_video(
        video_id: int,
        db: DbDep,
        payload: ReviewActionRequest | None = None,
    ) -> ReviewDecisionResult:
        try:
            return set_review_decision(
                session=db,
                video_id=video_id,
                decision="rejected",
                notes=payload.notes if payload else "",
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/assets", response_class=HTMLResponse)
    def assets_ui(bundle: ConfigDep) -> HTMLResponse:
        ui_path = bundle.root_dir / "review" / "assets.html"
        if not ui_path.exists():
            raise HTTPException(status_code=404, detail="Assets UI template not found.")
        return HTMLResponse(ui_path.read_text(encoding="utf-8"))

    @app.get("/assets/items")
    def get_asset_items(
        bundle: ConfigDep,
        status: str | None = None,
        kind: str | None = None,
    ) -> list[dict[str, Any]]:
        return list_asset_records(
            assets_dir=bundle.assets_dir,
            status_filter=status,
            kind_filter=kind,
        )

    @app.get("/assets/media/{asset_id}")
    def stream_asset_image(asset_id: str, bundle: ConfigDep) -> FileResponse:
        try:
            manifest = load_asset_manifest(bundle.assets_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        rec = next((a for a in manifest.assets if a.asset_id == asset_id), None)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")
        base_dir = bundle.assets_dir.resolve()
        candidate = (base_dir / rec.relative_path).resolve()
        if not candidate.is_relative_to(base_dir) or not candidate.exists():
            raise HTTPException(status_code=404, detail="Asset PNG file not found.")
        return FileResponse(candidate, media_type="image/png")

    @app.post("/assets/{asset_id}/approve", response_model=AssetDecisionResult)
    def approve_asset_endpoint(
        asset_id: str,
        bundle: ConfigDep,
        payload: ReviewActionRequest | None = None,
    ) -> AssetDecisionResult:
        try:
            return approve_asset(
                assets_dir=bundle.assets_dir,
                asset_id=asset_id,
                notes=payload.notes if payload else "",
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/assets/{asset_id}/reject", response_model=AssetDecisionResult)
    def reject_asset_endpoint(
        asset_id: str,
        bundle: ConfigDep,
        payload: ReviewActionRequest | None = None,
    ) -> AssetDecisionResult:
        try:
            return reject_asset(
                assets_dir=bundle.assets_dir,
                asset_id=asset_id,
                notes=payload.notes if payload else "",
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/assets/{asset_id}/regenerate", response_model=AssetDecisionResult)
    def regenerate_asset_endpoint(
        asset_id: str,
        bundle: ConfigDep,
    ) -> AssetDecisionResult:
        try:
            return regenerate_asset(config=bundle, asset_id=asset_id)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
