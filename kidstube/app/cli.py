"""Command-line entrypoint for kidstube (Mac review/publish & Kaggle batch execution)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from app.analytics.ingest import import_studio_csv, ingest_youtube_analytics
from app.analytics.optimizer import (
    build_analytics_report,
    create_experiment,
    evaluate_experiments,
    sync_optimizer_state,
)
from app.core.config import ConfigBundle, load_config
from app.core.logging import setup_logging
from app.db.session import create_db_engine, create_session_factory, init_db
from app.pipeline.batch import run_batch_pipeline
from app.pipeline.runner import run_mock_pipeline
from app.providers.kokoro_tts import (
    KokoroTTSProvider,
    run_kokoro_character_voice_check,
    run_voice_lab,
)
from app.providers.youtube_api import YouTubeAPIProvider, YouTubeUploadError
from app.publish.kaggle_fetch import (
    fetch_kaggle_batch,
    get_kaggle_kernel_status,
    push_kaggle_notebook,
)
from app.publish.publisher import PublishRefusedError, publish_approved_videos
from app.publish.review_queue import (
    clear_video_safety_flag,
    find_mock_videos,
    list_review_items,
    purge_mock_videos,
    set_review_decision,
)
from app.publish.verify import format_verify_batch_table, verify_batch_directory
from app.publish.youtube_auth import (
    YouTubeAuthError,
    get_authenticated_channel,
    run_oauth_local_flow,
    run_youtube_doctor,
)
from app.scripts.eval import format_eval_report, run_script_evaluation
from app.scripts.generator import format_script_replay_report, replay_raw_script
from app.topics.selector import select_batch_topics
from app.topics.trends import (
    add_manual_topic,
    list_topic_records,
    refresh_trend_candidates,
    set_topic_status,
)
from app.visuals.assets import (
    approve_asset,
    build_asset_library,
    list_asset_records,
    regenerate_asset,
    reject_asset,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kidstube",
        description="Pipo & Friends — Automated AI kids' Shorts pipeline CLI",
    )
    parser.add_argument(
        "--settings",
        default=None,
        help="Optional path to alternate settings YAML (e.g. config/settings.kaggle.yaml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Create database tables if they do not exist")

    run_mock = sub.add_parser(
        "run-mock",
        help="Execute one local mock pipeline run and render a 9:16 MP4",
    )
    run_mock.add_argument(
        "--seed",
        default=None,
        help="Optional evergreen seed ID from config/settings.yaml (e.g. sharing_blocks)",
    )
    run_mock.add_argument(
        "--format",
        dest="format_override",
        default=None,
        help="Optional format ID override from config/formats.yaml (e.g. fun_fact, quiz_time)",
    )

    batch_cmd = sub.add_parser(
        "batch",
        help="Render N Shorts resumably into --out DIR (mock locally, real models on Kaggle)",
    )
    batch_cmd.add_argument("--n", type=int, required=True, help="Number of Shorts to generate")
    batch_cmd.add_argument("--out", required=True, help="Output directory for MP4 + JSON files")
    batch_cmd.add_argument(
        "--format",
        dest="format_override",
        default=None,
        help="Optional format override for all videos in the batch",
    )
    batch_cmd.add_argument(
        "--keep-work",
        action="store_true",
        help="Keep intermediate scene/audio working directories under <out>/_work",
    )
    batch_cmd.add_argument(
        "--settings",
        default=argparse.SUPPRESS,
        help="Optional path to alternate settings YAML (e.g. config/settings.kaggle.yaml)",
    )

    fetch_cmd = sub.add_parser(
        "fetch",
        help="Download Kaggle batch outputs via Kaggle API (or --from-dir) into local review queue",
    )
    fetch_cmd.add_argument("--kernel", default=None, help="Kaggle kernel slug (owner/notebook)")
    fetch_cmd.add_argument("--out", default=None, help="Local destination directory")
    fetch_cmd.add_argument(
        "--from-dir",
        default=None,
        help="Import already-downloaded batch folder without invoking Kaggle API",
    )

    review_cmd = sub.add_parser(
        "review",
        help="Start lightweight Mac review UI or inspect/approve/reject videos via CLI",
    )
    review_cmd.add_argument("--host", default="127.0.0.1")
    review_cmd.add_argument("--port", type=int, default=8000)
    review_cmd.add_argument("--list", action="store_true", help="Print review queue as JSON")
    review_cmd.add_argument("--status", default=None, help="Filter --list by review status")
    review_cmd.add_argument("--approve", type=int, default=None, help="Approve video ID")
    review_cmd.add_argument("--reject", type=int, default=None, help="Reject video ID")
    review_cmd.add_argument(
        "--clear-safety-flag",
        action="store_true",
        help="Explicitly clear a review safety/factual flag when approving with --approve",
    )
    review_cmd.add_argument(
        "--clear-safety",
        type=int,
        default=None,
        help="Clear safety/factual review flag on video ID without changing review decision",
    )
    review_cmd.add_argument("--notes", default="", help="Optional review decision notes")

    publish_cmd = sub.add_parser(
        "publish",
        help="Upload approved videos to YouTube (Private + Made for Kids by default)",
    )
    publish_cmd.add_argument(
        "--video-id",
        type=int,
        default=None,
        help="Publish a specific approved video ID (otherwise publishes all approved videos)",
    )
    publish_cmd.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all refusal checks and print exact videos.insert request body without uploading",
    )
    publish_cmd.add_argument(
        "--schedule",
        default=None,
        help="Schedule private video release in UTC ISO 8601 (e.g. 2026-12-20T09:00:00Z)",
    )
    publish_cmd.add_argument(
        "--public",
        action="store_true",
        help=(
            "Explicitly upload with privacyStatus='public' (cannot be combined with --schedule; "
            "default remains 'private')"
        ),
    )
    publish_cmd.add_argument(
        "--daily-cap",
        type=int,
        default=None,
        help="Override daily_upload_cap for this run only (YouTube upload bucket is 100/day)",
    )

    purge_mock_cmd = sub.add_parser(
        "purge-mock",
        help="Delete mock-generated videos from the review queue and database (with confirmation)",
    )
    purge_mock_cmd.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip interactive confirmation prompt and delete matched mock videos",
    )
    purge_mock_cmd.add_argument(
        "--dry-run",
        action="store_true",
        help="List mock videos that would be deleted without modifying the database",
    )

    serve = sub.add_parser("serve", help="Start the FastAPI server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    eval_cmd = sub.add_parser(
        "eval-scripts",
        help="Evaluate N scripts across validation, safety, retries, and variety stats",
    )
    eval_cmd.add_argument("--n", type=int, default=20, help="Number of scripts to evaluate")
    eval_cmd.add_argument(
        "--format",
        dest="format_override",
        default=None,
        help="Optional format ID override from config/formats.yaml",
    )
    eval_cmd.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit full JSON evaluation report",
    )
    eval_cmd.add_argument(
        "--out",
        default=None,
        help="Optional path to write the JSON evaluation report",
    )

    assets_build = sub.add_parser(
        "build-assets",
        help="Generate character pose cutouts and backgrounds into assets/ (status=pending)",
    )
    assets_build.add_argument(
        "--out",
        default=None,
        help="Optional output directory (defaults to config storage.assets_dir)",
    )
    assets_build.add_argument(
        "--only-missing",
        action="store_true",
        help="Generate only missing or rejected assets, preserving existing ones",
    )
    assets_build.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base seed override for deterministic generation",
    )
    assets_build.add_argument(
        "--mock",
        action="store_true",
        help="Force Pillow mock asset library generation without GPU/models",
    )
    assets_build.add_argument(
        "--asset-id",
        default=None,
        help="Regenerate a single asset by asset_id (e.g. pipo__happy or bg__garden)",
    )

    assets_cmd = sub.add_parser(
        "assets",
        help="Inspect, approve, or reject curated assets in assets/manifest.json",
    )
    assets_cmd.add_argument("--list", action="store_true", help="List assets as JSON")
    assets_cmd.add_argument("--status", default=None, help="Filter --list by status")
    assets_cmd.add_argument("--approve", default=None, help="Approve asset_id")
    assets_cmd.add_argument("--reject", default=None, help="Reject asset_id")
    assets_cmd.add_argument("--notes", default="", help="Optional review notes")

    kaggle_cmd = sub.add_parser(
        "kaggle",
        help="Push parameterized notebook runs to Kaggle or check remote kernel status",
    )
    kaggle_sub = kaggle_cmd.add_subparsers(dest="kaggle_action", required=True)

    kaggle_push = kaggle_sub.add_parser(
        "push",
        help="Generate kaggle/kernel-metadata.json and push a temporary notebook copy",
    )
    kaggle_push.add_argument(
        "--mode",
        required=True,
        choices=["assets", "batch", "check"],
        help="Execution mode baked into the pushed notebook copy",
    )
    kaggle_push.add_argument(
        "--n",
        type=int,
        default=None,
        help="Optional batch count N baked into the pushed notebook copy",
    )
    kaggle_push.add_argument(
        "--kernel",
        default=None,
        help="Optional Kaggle kernel slug override (<owner>/<slug> or <slug>)",
    )

    kaggle_status = kaggle_sub.add_parser(
        "status",
        help="Check remote kernel execution status via `kaggle kernels status`",
    )
    kaggle_status.add_argument(
        "--kernel",
        default=None,
        help="Optional Kaggle kernel slug override (<owner>/<slug> or <slug>)",
    )

    replay_parser = sub.add_parser(
        "script-replay",
        help="Replay a saved raw LLM script output file through the local parser and validator",
    )
    replay_parser.add_argument(
        "file",
        help="Path to raw LLM output text file (e.g. kidstube_batch/failures/<topic>_attempt1.txt)",
    )
    replay_parser.add_argument(
        "--format",
        dest="format_id",
        default=None,
        help="Optional format id override (e.g. moral_mini_story, fun_fact)",
    )
    replay_parser.add_argument(
        "--no-safety",
        action="store_true",
        help="Skip rule-based script safety checks during replay",
    )
    replay_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print structured JSON output instead of a formatted report",
    )

    voice_check_cmd = sub.add_parser(
        "voice-check",
        help="Synthesize one test sentence per character voice using Kokoro and write WAVs + stats",
    )
    voice_check_cmd.add_argument(
        "--out",
        required=True,
        help="Output directory for per-character WAV files and voice_check_report.json",
    )
    voice_check_cmd.add_argument(
        "--language",
        default=None,
        help="Language code override (defaults to settings.channel.default_language)",
    )

    voice_lab_cmd = sub.add_parser(
        "voice-lab",
        help="Render 1 sample sentence per character for all 3 Kokoro voice options",
    )
    voice_lab_cmd.add_argument(
        "--out",
        default=None,
        help="Output directory (defaults to data/voice_lab)",
    )
    voice_lab_cmd.add_argument(
        "--language",
        default=None,
        help="Language code override (defaults to settings.channel.default_language)",
    )
    voice_lab_cmd.add_argument(
        "--mock",
        action="store_true",
        help="Force offline mock voice previews instead of Kokoro",
    )
    voice_lab_cmd.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit full JSON voice-lab report",
    )

    verify_cmd = sub.add_parser(
        "verify-batch",
        help="Run automated acceptance checks (a-f) + contact_sheet.png on a batch folder",
    )
    verify_cmd.add_argument(
        "dir",
        help="Batch directory (e.g. data/fetched_batches/kidstube_batch)",
    )
    verify_cmd.add_argument(
        "--reports-dir",
        default=None,
        help="Optional directory to write contact_sheet.png and audio_summary.json",
    )
    verify_cmd.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit full structured JSON verification report",
    )

    youtube_cmd = sub.add_parser(
        "youtube",
        help="Authenticate, inspect channel identity, diagnose setup, and check YouTube uploads",
    )
    yt_sub = youtube_cmd.add_subparsers(dest="youtube_action", required=True)

    yt_auth = yt_sub.add_parser(
        "auth",
        help="Run Desktop OAuth browser login and store token outside repo (~/.kidstube/youtube/)",
    )
    yt_auth.add_argument("--port", type=int, default=0, help="Local redirect port (0 = auto)")
    yt_auth.add_argument(
        "--no-browser",
        action="store_true",
        help="Print auth URL instead of opening browser automatically",
    )
    yt_auth.add_argument(
        "--analytics",
        action="store_true",
        help="Also request yt-analytics.readonly scope for Phase 6 analytics ingestion",
    )

    yt_whoami = yt_sub.add_parser(
        "whoami",
        help="Show authenticated YouTube channel title/ID and verify it matches settings",
    )
    yt_whoami.add_argument("--json", dest="as_json", action="store_true")

    yt_doctor = yt_sub.add_parser(
        "doctor",
        help="Verify OAuth file permissions, refresh token, API reachability, defaults, and quota",
    )
    yt_doctor.add_argument("--json", dest="as_json", action="store_true")

    yt_status = yt_sub.add_parser(
        "status",
        help="Show recent DB uploads and their live privacy/processing status from YouTube API",
    )
    yt_status.add_argument("--limit", type=int, default=10, help="Max recent uploads to query")
    yt_status.add_argument("--json", dest="as_json", action="store_true")

    topics_cmd = sub.add_parser(
        "topics",
        help="Phase 5 Trend Engine: refresh free trends, inspect queue, plan mix, or curate",
    )
    topics_sub = topics_cmd.add_subparsers(dest="topics_action", required=True)

    topics_refresh = topics_sub.add_parser(
        "refresh",
        help=(
            "Collect festival windows + free YouTube Suggest / Google Trends RSS, "
            "filter, and score"
        ),
    )
    topics_refresh.add_argument(
        "--offline",
        action="store_true",
        help="Skip HTTP requests and collect only local festival_calendar signals",
    )
    topics_refresh.add_argument(
        "--geo",
        default=None,
        help="Comma-separated country codes for Google Trends RSS (e.g. US,IN,GB)",
    )
    topics_refresh.add_argument(
        "--save-pool",
        action="store_true",
        help="Also save accepted trend candidates to config/trend_pool.yaml for Kaggle sync",
    )
    topics_refresh.add_argument("--json", dest="as_json", action="store_true")

    topics_list = topics_sub.add_parser("list", help="List stored Topic rows by score/status")
    topics_list.add_argument(
        "--status",
        default=None,
        choices=["candidate", "selected", "skipped", "rejected"],
    )
    topics_list.add_argument(
        "--category",
        default=None,
        choices=["evergreen", "trend_seasonal", "experiment"],
    )
    topics_list.add_argument("--limit", type=int, default=30)
    topics_list.add_argument("--json", dest="as_json", action="store_true")

    topics_plan = topics_sub.add_parser(
        "plan",
        help="Preview the mix-weighted, deduplicated N-topic batch slate",
    )
    topics_plan.add_argument("--n", type=int, default=6)
    topics_plan.add_argument("--format", dest="format_override", default=None)
    topics_plan.add_argument("--json", dest="as_json", action="store_true")

    topics_reject = topics_sub.add_parser("reject", help="Mark a stored Topic id as rejected")
    topics_reject.add_argument("topic_id", type=int)

    topics_approve = topics_sub.add_parser(
        "approve",
        help="Mark a stored Topic id as an active candidate",
    )
    topics_approve.add_argument("topic_id", type=int)

    topics_add = topics_sub.add_parser("add", help="Manually add a safety-checked candidate topic")
    topics_add.add_argument("--title", required=True)
    topics_add.add_argument("--theme", required=True)
    topics_add.add_argument("--format", dest="format_override", required=True)
    topics_add.add_argument(
        "--category",
        default="trend_seasonal",
        choices=["evergreen", "trend_seasonal", "experiment"],
    )
    topics_add.add_argument("--hook-type", dest="hook_type_hint", default=None)

    dash_cmd = sub.add_parser(
        "dashboard",
        help="Launch the unified local Mac web control dashboard (/dashboard, /review, /assets)",
    )
    dash_cmd.add_argument("--host", default="127.0.0.1")
    dash_cmd.add_argument("--port", type=int, default=8000)

    analytics_cmd = sub.add_parser(
        "analytics",
        help="Phase 6: ingest YouTube/Studio metrics, run bandit optimizer, and evaluate A/B tests",
    )
    an_sub = analytics_cmd.add_subparsers(dest="analytics_action", required=True)

    an_sync = an_sub.add_parser("sync", help="Fetch metrics from YouTube Analytics/Data API")
    an_sync.add_argument("--days", type=int, default=None)
    an_sync.add_argument("--offline-mock", action="store_true")
    an_sync.add_argument("--json", dest="as_json", action="store_true")

    an_csv = an_sub.add_parser("import-csv", help="Import a YouTube Studio Analytics CSV export")
    an_csv.add_argument("csv_path", help="Path to YouTube Studio CSV file")
    an_csv.add_argument("--country", default="ALL")
    an_csv.add_argument("--json", dest="as_json", action="store_true")

    an_opt = an_sub.add_parser("optimize", help="Update Beta posteriors + evaluate experiments")
    an_opt.add_argument("--json", dest="as_json", action="store_true")

    an_rep = an_sub.add_parser("report", help="Print performance summary and optimizer weights")
    an_rep.add_argument("--json", dest="as_json", action="store_true")

    an_exp = an_sub.add_parser("experiment", help="Create or evaluate A/B attribute experiments")
    exp_sub = an_exp.add_subparsers(dest="exp_action", required=True)
    exp_create = exp_sub.add_parser("create", help="Register a new attribute A/B experiment")
    exp_create.add_argument("--name", required=True)
    exp_create.add_argument("--attribute", dest="attribute_key", required=True)
    exp_create.add_argument("--variant-a", required=True)
    exp_create.add_argument("--variant-b", required=True)
    exp_create.add_argument("--hypothesis", default="")

    exp_list = exp_sub.add_parser("list", help="List experiments with current arm means")
    exp_list.add_argument("--json", dest="as_json", action="store_true")

    exp_eval = exp_sub.add_parser("evaluate", help="Evaluate experiments and crown winners")
    exp_eval.add_argument("--json", dest="as_json", action="store_true")
    return parser


def _run_youtube_cli(args: argparse.Namespace, config: ConfigBundle) -> int:
    from sqlalchemy import desc, or_, select

    from app.db.models import Upload, Video

    action = args.youtube_action
    try:
        if action == "auth":
            token_path = run_oauth_local_flow(
                config,
                port=int(args.port),
                open_browser=not bool(args.no_browser),
                include_analytics=bool(args.analytics),
            )
            print(f"YouTube OAuth succeeded. Token saved securely (0600) at: {token_path}")
            return 0

        if action == "whoami":
            info = get_authenticated_channel(config)
            if args.as_json:
                print(json.dumps(info, indent=2))
            else:
                match_note = (
                    "MATCHES expected channel"
                    if info["matches_expected_channel"]
                    else f"MISMATCH (expected '{info['expected_channel_title']}')"
                )
                print(
                    f"Channel: {info['channel_title']} ({info['channel_id']}) | "
                    f"madeForKids={info['made_for_kids']} | {match_note}"
                )
            return 0 if info["matches_expected_channel"] else 1

        if action == "doctor":
            engine = create_db_engine(config.env.database_url)
            init_db(engine)
            SessionLocal = create_session_factory(engine)
            with SessionLocal() as session:
                report = run_youtube_doctor(config, session=session)
            if args.as_json:
                print(json.dumps(report, indent=2))
            else:
                status_word = "PASS" if report["healthy"] else "FAIL"
                print(f"=== kidstube youtube doctor ({status_word}) ===")
                print(f"Provider: {report['provider']} | Scopes: {', '.join(report['scopes'])}")
                for chk in report["checks"]:
                    tag = "PASS" if chk["ok"] else "FAIL"
                    print(f"  [{tag}] {chk['name']}: {chk['detail']}")
            return 0 if report["healthy"] else 1

        if action == "status":
            engine = create_db_engine(config.env.database_url)
            init_db(engine)
            SessionLocal = create_session_factory(engine)
            with SessionLocal() as session:
                stmt = (
                    select(Upload, Video)
                    .join(Video, Upload.video_id == Video.id)
                    .where(
                        or_(
                            Upload.youtube_video_id.is_not(None),
                            Upload.external_video_id.is_not(None),
                            Upload.error.is_not(None),
                        )
                    )
                    .order_by(desc(Upload.id))
                    .limit(max(1, int(args.limit)))
                )
                pairs = session.execute(stmt).all()
            yt_ids = [
                str(up.youtube_video_id or up.external_video_id)
                for up, _vid in pairs
                if (up.youtube_video_id or up.external_video_id)
            ]
            api_by_id: dict[str, dict[str, object]] = {}
            if yt_ids:
                provider = YouTubeAPIProvider(config=config)
                for item in provider.fetch_recent_statuses(yt_ids):
                    api_by_id[str(item["youtube_video_id"])] = item

            rows = []
            for up, vid in pairs:
                yt_id = up.youtube_video_id or up.external_video_id
                api_row = api_by_id.get(yt_id, {}) if yt_id else {}
                rows.append(
                    {
                        "video_id": vid.id,
                        "title": vid.title,
                        "youtube_video_id": yt_id,
                        "url": up.url or api_row.get("url"),
                        "privacy_status": api_row.get("privacy_status", up.privacy_status),
                        "publish_at": api_row.get(
                            "publish_at",
                            up.publish_at.isoformat() if up.publish_at else None,
                        ),
                        "upload_status": api_row.get("upload_status"),
                        "processing_status": api_row.get("processing_status"),
                        "made_for_kids": api_row.get("made_for_kids", up.made_for_kids),
                        "error": up.error or api_row.get("failure_reason"),
                    }
                )
            if args.as_json:
                print(json.dumps(rows, indent=2))
            else:
                if not rows:
                    print("No YouTube uploads recorded yet.")
                for row in rows:
                    print(
                        f"#{row['video_id']} '{row['title']}' -> id={row['youtube_video_id']} "
                        f"privacy={row['privacy_status']} proc={row['processing_status']} "
                        f"publishAt={row['publish_at']} err={row['error']}"
                    )
            return 0
    except (YouTubeAuthError, YouTubeUploadError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 1


def _run_topics_cli(args: argparse.Namespace, config: ConfigBundle) -> int:
    engine = create_db_engine(config.env.database_url)
    init_db(engine)
    SessionLocal = create_session_factory(engine)
    action = args.topics_action

    with SessionLocal() as session:
        if action == "refresh":
            geos = (
                [g.strip().upper() for g in str(args.geo).split(",") if g.strip()]
                if args.geo
                else None
            )
            summary = refresh_trend_candidates(
                config,
                session,
                offline=bool(args.offline),
                countries=geos,
                save_pool=bool(args.save_pool),
            )
            if args.as_json:
                print(summary.model_dump_json(indent=2))
            else:
                print(
                    f"=== kidstube topics refresh ===\n"
                    f"Fetched: {summary.fetched_signals} | Accepted: {summary.accepted_candidates}"
                    f" | Rejected safety: {summary.rejected_safety}"
                    f" | Off-topic: {summary.rejected_offtopic}"
                    f" | Deduplicated: {summary.deduplicated} | Saved to DB: {summary.saved_to_db}"
                )
                if summary.pool_file:
                    print(f"Pool synced: {summary.pool_file}")
                for warn in summary.warnings:
                    print(f"  [WARN] {warn}")
                for cand in summary.candidates[:15]:
                    print(
                        f"  - [{cand.score:.2f}] ({cand.source} -> {cand.format_id}) {cand.title}"
                    )
            return 0

        if action == "list":
            rows = list_topic_records(
                session,
                status_filter=args.status,
                category_filter=args.category,
                limit=int(args.limit),
            )
            if args.as_json:
                print(json.dumps(rows, indent=2))
            else:
                if not rows:
                    print("No topics stored matching filters.")
                for row in rows:
                    print(
                        f"#{row['id']} [{row['score']:.2f}] {row['status']:9s} "
                        f"{row['category']:14s} ({row['source']} -> {row['format_id']}) "
                        f"{row['title']}"
                    )
            return 0

        if action == "plan":
            plan = select_batch_topics(
                config,
                session,
                n=int(args.n),
                format_override=args.format_override,
            )
            if args.as_json:
                print(plan.model_dump_json(indent=2))
            else:
                print(
                    f"=== kidstube topics plan (n={plan.requested_n}) ===\n"
                    f"Mix counts: {plan.category_counts} (weights={plan.mix_weights})"
                )
                for idx, planned in enumerate(plan.selected, start=1):
                    print(
                        f"  {idx}. [{planned.category:14s} | {planned.format_id:17s} | "
                        f"{planned.source}] {planned.title}"
                    )
            return 0

        if action in {"reject", "approve"}:
            target_status = "rejected" if action == "reject" else "candidate"
            try:
                res = set_topic_status(session, int(args.topic_id), target_status)
            except ValueError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            print(json.dumps(res, indent=2))
            return 0

        if action == "add":
            try:
                res = add_manual_topic(
                    config,
                    session,
                    title=args.title,
                    theme=args.theme,
                    format_id=args.format_override,
                    category=args.category,
                    hook_type_hint=args.hook_type_hint,
                )
            except (ValueError, KeyError) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            print(json.dumps(res, indent=2))
            return 0

    return 1


def _run_analytics_cli(args: argparse.Namespace, config: ConfigBundle) -> int:
    engine = create_db_engine(config.env.database_url)
    init_db(engine)
    SessionLocal = create_session_factory(engine)
    action = args.analytics_action

    with SessionLocal() as session:
        if action == "sync":
            try:
                sync_res = ingest_youtube_analytics(
                    config,
                    session,
                    days=args.days,
                    offline_mock=bool(args.offline_mock),
                )
            except YouTubeAuthError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            if args.as_json:
                print(sync_res.model_dump_json(indent=2))
            else:
                print(
                    f"=== kidstube analytics sync ({sync_res.source}) ===\n"
                    f"Checked: {sync_res.videos_checked} | Upserted rows: {sync_res.rows_upserted}"
                )
                for w in sync_res.warnings:
                    print(f"  [WARN] {w}")
            return 0

        if action == "import-csv":
            try:
                csv_res = import_studio_csv(
                    session,
                    Path(args.csv_path),
                    country_code=args.country,
                )
            except FileNotFoundError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            if args.as_json:
                print(csv_res.model_dump_json(indent=2))
            else:
                print(
                    f"=== kidstube analytics import-csv ===\n"
                    f"Rows checked: {csv_res.videos_checked} | Upserted: {csv_res.rows_upserted}"
                )
                for w in csv_res.warnings:
                    print(f"  [WARN] {w}")
            return 0

        if action == "optimize":
            arms = sync_optimizer_state(session, config)
            exps = evaluate_experiments(session, config)
            payload = {
                "arms": [a.model_dump() for a in arms],
                "experiments": [e.model_dump() for e in exps],
            }
            if args.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"=== kidstube analytics optimize ({len(arms)} arm(s)) ===")
                for a in arms[:15]:
                    print(
                        f"  - {a.arm_key:32s} pulls={a.pulls:2d} "
                        f"mean={a.mean_reward:.3f} (a={a.alpha:.2f}, b={a.beta:.2f})"
                    )
            return 0

        if action == "report":
            report = build_analytics_report(session, config)
            if args.as_json:
                print(report.model_dump_json(indent=2))
            else:
                print(
                    f"=== kidstube analytics report ===\n"
                    f"Uploaded: {report.total_uploaded_videos} | Views: {report.total_views} | "
                    f"Avg viewed: {report.avg_pct_viewed:.1f}% | "
                    f"Avg swiped: {report.avg_pct_swiped_away:.1f}% | "
                    f"Analytics scope: {report.analytics_scope_granted}"
                )
                for vid in report.top_videos[:10]:
                    print(
                        f"  - #{vid['video_id']} '{vid['title']}' views={vid['views']} "
                        f"viewed={vid['pct_viewed']}% reward={vid['reward']}"
                    )
            return 0

        if action == "experiment":
            exp_action = args.exp_action
            if exp_action == "create":
                try:
                    rec = create_experiment(
                        session,
                        name=args.name,
                        hypothesis=args.hypothesis,
                        attribute_key=args.attribute_key,
                        variant_a=args.variant_a,
                        variant_b=args.variant_b,
                    )
                except ValueError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    return 1
                print(rec.model_dump_json(indent=2))
                return 0
            if exp_action in {"list", "evaluate"}:
                recs = evaluate_experiments(session, config)
                if args.as_json:
                    print(json.dumps([r.model_dump() for r in recs], indent=2))
                else:
                    if not recs:
                        print("No experiments recorded yet.")
                    for r in recs:
                        print(
                            f"#{r.id} '{r.name}' ({r.attribute_key}): "
                            f"{r.variant_a}={r.variant_a_mean:.3f}({r.variant_a_pulls}) vs "
                            f"{r.variant_b}={r.variant_b_mean:.3f}({r.variant_b_pulls}) -> "
                            f"status={r.status} winner={r.winner}"
                        )
                return 0

    return 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    settings_path = Path(args.settings) if args.settings else None
    config = load_config(settings_file=settings_path)
    setup_logging(config.env.log_level)

    if args.command == "init-db":
        engine = create_db_engine(config.env.database_url)
        init_db(engine)
        print(f"Database initialized at {config.env.database_url}")
        return 0

    if args.command == "run-mock":
        engine = create_db_engine(config.env.database_url)
        init_db(engine)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as session:
            summary = run_mock_pipeline(
                config=config,
                session=session,
                topic_seed_id=args.seed,
                format_override=args.format_override,
            )
        print(json.dumps(summary.model_dump(), indent=2))
        return 0

    if args.command == "batch":
        engine = create_db_engine(config.env.database_url)
        init_db(engine)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as session:
            batch_summary = run_batch_pipeline(
                config=config,
                session=session,
                n=args.n,
                out_dir=Path(args.out),
                format_override=args.format_override,
                keep_work_dirs=args.keep_work,
            )
        print(json.dumps(batch_summary.model_dump(), indent=2))
        return 0

    if args.command == "fetch":
        engine = create_db_engine(config.env.database_url)
        init_db(engine)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as session:
            fetch_summary = fetch_kaggle_batch(
                config=config,
                session=session,
                kernel_slug=args.kernel,
                out_dir=Path(args.out) if args.out else None,
                from_dir=Path(args.from_dir) if args.from_dir else None,
            )
        print(json.dumps(fetch_summary.model_dump(), indent=2))
        return 0

    if args.command == "review":
        if (
            args.list
            or args.approve is not None
            or args.reject is not None
            or args.clear_safety is not None
        ):
            engine = create_db_engine(config.env.database_url)
            init_db(engine)
            SessionLocal = create_session_factory(engine)
            with SessionLocal() as session:
                if args.approve is not None:
                    res = set_review_decision(
                        session=session,
                        video_id=args.approve,
                        decision="approved",
                        notes=args.notes,
                        clear_safety_flag=bool(args.clear_safety_flag),
                    )
                    print(json.dumps(res.model_dump(), indent=2))
                    return 0
                if args.reject is not None:
                    res = set_review_decision(
                        session=session,
                        video_id=args.reject,
                        decision="rejected",
                        notes=args.notes,
                    )
                    print(json.dumps(res.model_dump(), indent=2))
                    return 0
                if args.clear_safety is not None:
                    res = clear_video_safety_flag(
                        session=session,
                        video_id=args.clear_safety,
                        notes=args.notes,
                    )
                    print(json.dumps(res.model_dump(), indent=2))
                    return 0
                items = list_review_items(session=session, status_filter=args.status)
                print(json.dumps(items, indent=2))
                return 0

        print(
            f"Starting lightweight Mac Review & Control UI at "
            f"http://{args.host}:{args.port}/dashboard (and /review, /assets)"
        )
        uvicorn.run("app.api.main:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "dashboard":
        print(
            f"Starting Pipo & Friends Control Dashboard at "
            f"http://{args.host}:{args.port}/dashboard (and /review, /assets)"
        )
        uvicorn.run("app.api.main:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "publish":
        engine = create_db_engine(config.env.database_url)
        init_db(engine)
        SessionLocal = create_session_factory(engine)
        try:
            with SessionLocal() as session:
                pub_summary = publish_approved_videos(
                    config=config,
                    session=session,
                    video_id=args.video_id,
                    dry_run=bool(args.dry_run),
                    schedule_at=args.schedule,
                    public=bool(args.public),
                    daily_cap_override=args.daily_cap,
                )
        except (PublishRefusedError, YouTubeAuthError, YouTubeUploadError, ValueError) as exc:
            print(f"Publish error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(pub_summary.model_dump(), indent=2))
        return 0

    if args.command == "purge-mock":
        engine = create_db_engine(config.env.database_url)
        init_db(engine)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as session:
            matches = find_mock_videos(session)
            if not matches:
                print("No mock videos found in the review queue or database.")
                return 0
            print(f"Found {len(matches)} mock video(s):")
            for video, providers, reasons in matches:
                print(
                    f"  - #{video.id} '{video.title}' "
                    f"(providers={providers}, flags={reasons})"
                )
            if args.dry_run:
                dry_summary = purge_mock_videos(session, dry_run=True)
                print(json.dumps(dry_summary.model_dump(), indent=2))
                return 0
            if not args.yes:
                try:
                    answer = input(
                        f"Delete {len(matches)} mock video(s) from queue and DB? [y/N]: "
                    )
                except EOFError:
                    answer = ""
                if answer.strip().lower() not in {"y", "yes"}:
                    print("Aborted; no mock videos deleted.")
                    return 1
            purge_summary = purge_mock_videos(session, dry_run=False)
        print(json.dumps(purge_summary.model_dump(), indent=2))
        return 0

    if args.command == "serve":
        uvicorn.run("app.api.main:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "eval-scripts":
        report = run_script_evaluation(
            config=config,
            n=args.n,
            format_override=args.format_override,
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        if args.as_json:
            print(report.model_dump_json(indent=2))
        else:
            print(format_eval_report(report))
        return 0

    if args.command == "build-assets":
        target_dir = Path(args.out) if args.out else None
        if args.asset_id:
            regen_res = regenerate_asset(
                config=config,
                asset_id=args.asset_id,
                assets_dir=target_dir,
                seed=args.seed,
                force_mock=args.mock,
            )
            print(json.dumps(regen_res.model_dump(), indent=2))
            return 0
        asset_summary = build_asset_library(
            config=config,
            assets_dir=target_dir,
            only_missing=args.only_missing,
            base_seed=args.seed,
            force_mock=args.mock,
        )
        print(json.dumps(asset_summary.model_dump(), indent=2))
        return 0

    if args.command == "assets":
        if args.approve:
            dec_res = approve_asset(config.assets_dir, args.approve, notes=args.notes)
            print(json.dumps(dec_res.model_dump(), indent=2))
            return 0
        if args.reject:
            dec_res = reject_asset(config.assets_dir, args.reject, notes=args.notes)
            print(json.dumps(dec_res.model_dump(), indent=2))
            return 0
        records = list_asset_records(config.assets_dir, status_filter=args.status)
        print(json.dumps(records, indent=2))
        return 0

    if args.command == "script-replay":
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"Script replay file not found: {file_path}", file=sys.stderr)
            return 2
        raw_text = file_path.read_text(encoding="utf-8")
        replay_res = replay_raw_script(
            raw_text,
            config=config,
            format_id=args.format_id,
            run_safety=not args.no_safety,
        )
        if args.as_json:
            payload = {
                "file": str(file_path),
                "passed": replay_res.passed,
                "stage": replay_res.stage,
                "parse_errors": replay_res.parse_errors,
                "draft": replay_res.draft.model_dump() if replay_res.draft else None,
                "validation": (
                    replay_res.validation.model_dump() if replay_res.validation else None
                ),
                "safety": replay_res.safety.model_dump() if replay_res.safety else None,
            }
            print(json.dumps(payload, indent=2))
        else:
            print(format_script_replay_report(replay_res, source_name=str(file_path)))
        return 0 if replay_res.passed else 1

    if args.command == "kaggle":
        if args.kaggle_action == "push":
            push_summary = push_kaggle_notebook(
                config=config,
                mode=args.mode,
                batch_n=args.n,
                kernel_slug=args.kernel,
            )
            print(json.dumps(push_summary.model_dump(), indent=2))
            return 0
        if args.kaggle_action == "status":
            status_summary = get_kaggle_kernel_status(
                config=config,
                kernel_slug=args.kernel,
            )
            print(json.dumps(status_summary.model_dump(), indent=2))
            return 0

    if args.command == "voice-check":
        lang = args.language or config.settings.channel.default_language
        provider = KokoroTTSProvider(
            model_id=config.settings.kaggle.tts_model_id,
            languages=config.languages,
        )
        voice_report = run_kokoro_character_voice_check(
            bible=config.character_bible,
            languages=config.languages,
            out_dir=Path(args.out),
            language=lang,
            provider=provider,
        )
        print(json.dumps(voice_report, indent=2))
        return 0

    if args.command == "voice-lab":
        lang = args.language or config.settings.channel.default_language
        out_dir = Path(args.out) if args.out else (config.data_dir / "voice_lab")
        if args.mock:
            use_mock: bool | None = True
        elif config.effective_tts_provider == "mock":
            use_mock = True
        else:
            use_mock = None
        lab_provider: KokoroTTSProvider | None = (
            None
            if use_mock is True
            else KokoroTTSProvider(
                model_id=config.settings.kaggle.tts_model_id,
                languages=config.languages,
            )
        )
        lab_report = run_voice_lab(
            bible=config.character_bible,
            languages=config.languages,
            out_dir=out_dir,
            language=lang,
            provider=lab_provider,
            use_mock=use_mock,
            voice_speed_multiplier=config.settings.render.voice_speed_multiplier,
        )
        if args.as_json:
            print(json.dumps(lab_report, indent=2))
        else:
            print(
                f"=== kidstube voice-lab ({lab_report['provider']}) ===\n"
                f"Rendered {lab_report['total_samples']} samples across "
                f"{lab_report['characters']} characters -> {out_dir}\n"
                f"Player HTML: {lab_report['html_index']}\n"
                f"Report JSON: {lab_report['report_path']}"
            )
            for item in lab_report["entries"]:
                mark = " *DEFAULT*" if item["is_default"] else ""
                print(
                    f"  - {item['character_id']:14s} opt{item['option_index']} "
                    f"{item['voice_id']:10s} speed={item['speed']:.2f} "
                    f"dur={item['duration_sec']:.2f}s{mark} -> {item['rel_wav_path']}"
                )
        return 0

    if args.command == "verify-batch":
        report_dir = Path(args.reports_dir) if args.reports_dir else None
        verify_report = verify_batch_directory(
            Path(args.dir),
            config=config,
            reports_dir=report_dir,
        )
        if args.as_json:
            print(verify_report.model_dump_json(indent=2))
        else:
            print(format_verify_batch_table(verify_report))
        return 0 if verify_report.all_passed else 1

    if args.command == "youtube":
        return _run_youtube_cli(args, config)

    if args.command == "topics":
        return _run_topics_cli(args, config)

    if args.command == "analytics":
        return _run_analytics_cli(args, config)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
