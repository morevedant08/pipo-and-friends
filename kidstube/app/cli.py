"""Command-line entrypoint for kidstube (Mac review/publish & Kaggle batch execution)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from app.core.config import load_config
from app.core.logging import setup_logging
from app.db.session import create_db_engine, create_session_factory, init_db
from app.pipeline.batch import run_batch_pipeline
from app.pipeline.runner import run_mock_pipeline
from app.providers.kokoro_tts import KokoroTTSProvider, run_kokoro_character_voice_check
from app.publish.kaggle_fetch import (
    fetch_kaggle_batch,
    get_kaggle_kernel_status,
    push_kaggle_notebook,
)
from app.publish.publisher import publish_approved_videos
from app.publish.review_queue import (
    find_mock_videos,
    list_review_items,
    purge_mock_videos,
    set_review_decision,
)
from app.publish.verify import format_verify_batch_table, verify_batch_directory
from app.scripts.eval import format_eval_report, run_script_evaluation
from app.scripts.generator import format_script_replay_report, replay_raw_script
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
    return parser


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
        if args.list or args.approve is not None or args.reject is not None:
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
                items = list_review_items(session=session, status_filter=args.status)
                print(json.dumps(items, indent=2))
                return 0

        print(f"Starting lightweight Mac Review UI at http://{args.host}:{args.port}/review")
        uvicorn.run("app.api.main:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "publish":
        engine = create_db_engine(config.env.database_url)
        init_db(engine)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as session:
            pub_summary = publish_approved_videos(
                config=config,
                session=session,
                video_id=args.video_id,
            )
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

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
