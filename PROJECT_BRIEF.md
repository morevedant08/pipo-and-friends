# Pipo & Friends (`kidstube`) — Project Brief

## 1. Goal

Build an automated pipeline that creates original, AI-generated **30–60 second kids' Shorts** for the YouTube channel **Pipo & Friends**, powered by trend-based script generation and an analytics-driven optimizer.

---

## 2. Pipeline Steps

1. **Topic Engine** — Selects topics across evergreen seeds, trends/seasonal themes, and experiments.
2. **Script Generator + Validation** — Generates structured multi-scene scripts (`hook`, `scenes`, `lesson_or_fact`, `description`, `hashtags`) and validates schema, age-appropriateness, word count, and duration bounds.
3. **Voice** — Synthesizes per-character speech audio and word-level timings.
4. **Visuals** — Maintains an original character/background asset library and composes assets into scene frames.
5. **Render** — Combines scene visuals, motion effects, captions, voice audio, and background music via FFmpeg into vertical `1080x1920` Shorts and thumbnails.
6. **Safety Check** — Enforces kids' safety rules, blocks copyrighted/existing-IP terms, and flags scripts/videos for human review.
7. **Review Queue** — Holds rendered videos in a local review queue (web UI and CLI) for human approval or rejection before publishing.
8. **YouTube Upload** — Publishes approved videos via guarded YouTube upload logic.
9. **Analytics + Bandit Optimizer** — Tracks performance metrics and uses a multi-armed bandit optimizer to guide future topic, format, hook, and style choices.

---

## 3. Fixed Decisions

- **Open-source / free tools only:** No paid APIs.
- **Compute split (light Mac / heavy Kaggle):**
  - The **Mac** stays lightly loaded and only runs development with mock providers, the local review queue (`review`), Kaggle orchestration (`kaggle push`, `kaggle status`, `fetch` via optional `[tools]` extra + native `~/.kaggle/access_token` auth), and YouTube uploads (`publish`).
  - Heavy AI and media work (**LLM, TTS, visual asset generation, and FFmpeg rendering**) runs in a **Kaggle GPU notebook** (`kidstube/kaggle/`, supporting optional `GITHUB_TOKEN` Kaggle Secret for private repos and `HF_TOKEN`).
- **Mockable provider architecture:** Every provider (`llm`, `tts`, `image`, `youtube`) stays mockable; real providers are selected via `config/settings.yaml` (or preset files such as `config/settings.kaggle.yaml`).
  > **Implementation status note:** Real providers **`local_hf_4bit`** (Phase 2), **`kokoro`** (Phase 3), **`flux2_klein`** (Phase 3), and **`youtube_api`** (Phase 4) are **implemented** (heavy ML libs in `[kaggle]`, Google OAuth client in `[youtube]`, both lazily imported). `mock` remains the default in `config/settings.yaml` and `config/settings.kaggle.yaml`.
- **Explicit two-stage asset & batch workflow:**
  1. **Kaggle (`MODE=assets`)**: Run `build-assets` on GPU to generate pending character cutouts + backgrounds into `/kaggle/working/kidstube_assets/`.
  2. **Mac (`fetch` + `/assets` + `git push`)**: Download outputs with `kidstube fetch`, approve/reject/regenerate at `/assets`, and commit approved `assets/` (`assets/raw/`, `assets/pending/`, and `assets/rejected/` stay gitignored).
  3. **Kaggle (`MODE=batch`)**: Fails early if approved assets are missing; runs scripts, Kokoro TTS, `SceneComposer`, and FFmpeg render into `/kaggle/working/kidstube_batch/`.
- **Safety & upload defaults:** Uploads default to `private` and `self_declared_made_for_kids: true`, with the human `review_required` queue always kept on.
- **100% original content & characters:** All stories, scripts, visuals, and cast (e.g., Pipo, Luna, Bobo, Grumpo, Trixy, Professor Hoot) are original; no existing third-party IP.
- **Real content variety:** Content must have genuine variety across topics, hooks, formats, scenes, and lessons (not repetitive templates) to comply with YouTube's rules against repetitive/inauthentic content.

---

## 4. Phase List & Status

| Phase | Scope | Status |
| --- | --- | --- |
| **Phase 1** | Core project skeleton, config/character bible, SQLite ORM & Alembic schema, mock providers, safety checker, FFmpeg renderer, FastAPI + CLI | **Done** |
| **Compute Split** | Resumable `batch` CLI, `fetch`, `review` queue (UI + CLI), `publish` guardrails, and Kaggle GPU notebook/script (`kidstube/kaggle/`) | **Done** |
| **Phase 2** | Real LLM provider (`local_hf_4bit`), externalized prompt templates, validation + 3-attempt retries, variety guard, and rule + LLM/frame safety checks | **Done** |
| **Phase 3** | Kokoro TTS (`kokoro`), FLUX.2 Klein assets (`flux2_klein`), border colour-key + `rembg` (`u2net`) cutout, curated `/assets` UI, `SceneComposer`, and Kaggle `MODE=assets`/`MODE=batch` split | **Done** |
| **Phase 4** | YouTube Data API v3 upload (`youtube_api`), Desktop OAuth outside repo, `videos.insert` guardrails (`private`, `selfDeclaredMadeForKids`, `containsSyntheticMedia`), `--dry-run`/`--schedule`, upload tracking, and setup guide | **Done** |
| **Phase 5** | Trend engine (`topics refresh\|list\|plan\|add\|approve\|reject`, `config/trends.yaml` + `trend_pool.yaml`, free YouTube Suggest + Google Trends RSS + `festivals.yaml`, IP/safety filter, dedup, and `mix_weights` selector) | **Done** |
| **Phase 6** | Analytics ingestion + bandit optimizer (`analytics sync\|import-csv\|optimize\|report\|experiment`, YouTube Analytics API v2 + `videos.list` fallback + Studio CSV, idempotent Beta posteriors, selector integration, and unified `/dashboard` web control UI) | **Done** |
| **Phase 7** | Multilingual support and batch scaling | **Next** |

---

## 5. Working Rules

- Build **one phase at a time**.
- **Show the plan first** before implementing a phase.
- **Stop after each phase** for review before moving on.
- Keep **`ruff`**, **`mypy`**, and **`pytest`** green at all times (`ruff check app tests kaggle`, `mypy app`, `pytest -v`).
