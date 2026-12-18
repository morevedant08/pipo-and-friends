# Pipo & Friends (`kidstube`)

Automated, safety-first AI kids' educational and entertainment YouTube Shorts pipeline (**target ages 4–7**).

> **Compute Split Architecture:** Your **Mac** stays lightweight and runs ONLY mock development/testing, the local review UI (`review`), and YouTube uploads (`publish`). Heavy AI steps (LLM scripts, TTS, visual asset generation, FFmpeg rendering) run in a **Kaggle GPU notebook** (`kaggle/`) via the resumable `batch` CLI.

---

## Original Cast (`config/character_bible.yaml`)

Art style: **flat 2D storybook vector, thick outlines, solid colours, simple shapes** (100% original).

| Character | Design | Role | Catchphrase |
| --- | --- | --- | --- |
| **Pipo** | Round mango-yellow fox-cub, big white-tipped tail, small green explorer scarf | Curious, kind lead explorer | *"Ooh, let's find out!"* |
| **Luna** | Lavender bunny with a golden star mark on one ear | Clever friend who explains facts | *"Fun fact time!"* |
| **Bobo** | Plump soft grey-green hippo, gentle and clumsy | Big gentle helper teaching kindness | *"Oopsie! Let's help!"* |
| **Grumpo** | Spiky teal hedgehog-monster with a permanent frown | Learns to share instead of hoarding | *"Mine!"* |
| **Trixy** | Orange-and-violet raccoon with a striped tail | Playful prankster who learns honesty | *"Wasn't me... okay, it was me!"* |
| **Professor Hoot** | Wise owl in round glasses *(optional)* | Cheerful quizmaster | *"Hoo-hoo! Can you guess?"* |

---

## Prerequisites

- **Python 3.11+** (verified on Python 3.14.8)
- **FFmpeg** (`ffmpeg` and `ffprobe` on `PATH`; e.g., `brew install ffmpeg` on macOS)

---

## Setup & Installation

```bash
cd pipo-and-friends/kidstube

# Create and activate virtual environment (Python 3.14 recommended on macOS)
/usr/local/bin/python3.14 -m venv .venv
source .venv/bin/activate

# Install kidstube and dev tools (Mac stays light; heavy ML libs are excluded)
pip install -e ".[dev]"

# Optional on Mac: install Kaggle CLI tooling (`kaggle` + `six`) and YouTube uploader deps
# pip install -e ".[tools,youtube]"

# On Kaggle GPU only: install optional [kaggle] extra (torch, transformers, bitsandbytes, diffusers)
# pip install -c kaggle/constraints.txt -e ".[kaggle]"
# Optional fallback background removal (`rembg`, `onnxruntime`) lives in `[cutout]` and is
# installed lazily only if colour-key cutout fails its quality check:
# pip install -c kaggle/constraints.txt -e ".[cutout]"
# Note [kokoro]: `kokoro>=0.9.4` and `misaki 0.9.4` cap Requires-Python at <3.13, and
# `misaki[en]` backtracks through `spacy-curated-transformers` into prerelease `spacy` builds.
# On Kaggle Python 3.13, they are excluded from `[kaggle]` and installed cleanly via:
# pip install -c kaggle/constraints.txt --no-deps --ignore-requires-python "kokoro>=0.9.4" "misaki>=0.9.4"
# pip install -c kaggle/constraints.txt loguru addict regex num2words phonemizer-fork espeakng-loader huggingface-hub soundfile "spacy>=3.7,<4"

# Copy environment template (mock providers require zero API keys)
cp .env.example .env
```

> **`[kokoro]` note:** `kokoro>=0.9.4` and `misaki 0.9.4` declare `Requires-Python <3.13`, which causes `pip install -e ".[kaggle]"` to fail on Kaggle (Python 3.13), and `misaki[en]` triggers `spacy-curated-transformers` backtracking into `spacy` pre-releases. Therefore `kokoro` is excluded from `[kaggle]`, `[cutout]` (`rembg` + `onnxruntime`) is separate and lazy, and `kaggle/run_batch_kaggle.py` / `kaggle/pipo_friends_batch.ipynb` install with `kaggle/constraints.txt` (`numpy<2.4`, `spacy>=3.7,<4`) + `--no-deps --ignore-requires-python` for `kokoro`/`misaki` before running the preflight check.

---

## Mac & Kaggle Workflow Commands

### 1. Local mock single run (Mac)

```bash
python -m app.cli init-db
python -m app.cli run-mock
# Optional: --seed why_stars_twinkle --format fun_fact
```

### 2. Two-Stage Asset Library + Resumable Batch (`build-assets` & `batch`)
Scenes are composed by `SceneComposer` strictly from **approved** character poses and backgrounds in `assets/` (`assets/manifest.json`). Approved PNGs + `assets/manifest.json` are tracked in Git; `assets/raw/`, `assets/pending/`, and `assets/rejected/` are gitignored.

1. **Stage 1 — Build pending assets** (Kaggle `MODE=assets` with `flux2_klein`, or locally with `--mock`):
   ```bash
   # Local Mac mock asset library (Pillow sprites, status=pending):
   python -m app.cli build-assets --mock

   # Push and run on Kaggle GPU from Mac (uses temporary notebook copy; leaves repo unchanged):
   kidstube kaggle push --mode assets
   kidstube kaggle status
   ```
2. **Stage 2 — Fetch, curate at `/assets`, and commit approved assets** (Mac):
   ```bash
   python -m app.cli fetch --kernel <kaggle-username>/<kernel-slug>
   python -m app.cli review   # Open http://127.0.0.1:8000/assets to approve/reject/regenerate
   git add assets && git commit -m "Add curated approved assets" && git push
   ```
3. **Stage 3 — Run resumable batch** (fails early if real mode lacks approved assets; logs per-stage timings):
   ```bash
   # Local Mac (uses mock providers; uses ephemeral Pillow sprites if assets/ has no manifest yet):
   python -m app.cli batch --n 3 --out ./artifacts/batch_local

   # Push and run on Kaggle GPU from Mac (pulls approved assets/, runs LLM + Kokoro + SceneComposer + FFmpeg):
   kidstube kaggle push --mode batch --n 5
   kidstube kaggle status
   ```

See [kaggle/README.md](kaggle/README.md), [kaggle/run_batch_kaggle.py](kaggle/run_batch_kaggle.py), and [kaggle/pipo_friends_batch.ipynb](kaggle/pipo_friends_batch.ipynb) for the full Kaggle GPU notebook (`MODE=assets` and `MODE=batch`) and optional `GITHUB_TOKEN` Kaggle Secret setup for private repos. Model and cutout licences are documented in [config/licenses.md](config/licenses.md).

### 2b. Script Validation, Safety & Evaluation (`eval-scripts`)
Phase 2 adds externalized per-format prompts (`config/prompts/`), copyrighted IP/safety blocklists (`config/blocklist.yaml`), `local_hf_4bit` (`app/providers/local_hf_llm.py`, lazy-loaded from `[kaggle]`), a 3-attempt validation/safety retry loop, an n-gram variety guard (excluding cast names and catchphrases) + soft `hook_type` diversity rule, LLM + rule-based script safety, and a pre-render `FrameSafetyChecker` interface.

```bash
# Evaluate 20 scripts across validation, retries, safety, and variety stats (mock provider tests pipeline only):
kidstube eval-scripts --n 20
# Or:
python -m app.cli eval-scripts --n 20
```

### 3. Push, monitor & fetch Kaggle runs (`kaggle`, `fetch`)

Authenticate the Kaggle CLI (`pip install -e ".[tools]"`) using `~/.kaggle/access_token` (token starting with `KGAT_`), `KAGGLE_API_TOKEN`, `kaggle auth login`, or legacy `~/.kaggle/kaggle.json`. `KAGGLE_KEY` is not required; set only `KAGGLE_USERNAME` and `KAGGLE_KERNEL_SLUG` in `.env`:

```bash
# Push a parameterized temporary notebook copy to Kaggle (`kaggle/kernel-metadata.json` generated automatically):
kidstube kaggle push --mode check      # Downloads Kokoro only; checks env + synthesizes 1 WAV per character voice with peak/RMS
kidstube kaggle push --mode assets
kidstube kaggle push --mode batch --n 5
kidstube kaggle status

# Download outputs via Kaggle API (including failures/ and audio_debug/) and queue for review:
kidstube fetch
# Or override kernel explicitly:
python -m app.cli fetch --kernel <kaggle-username>/<kernel-slug>

# Import an already-downloaded local batch directory:
python -m app.cli fetch --from-dir ./artifacts/batch_local

# Run automated acceptance checks (a-f) + generate contact_sheet.png & audio_summary.json:
kidstube verify-batch data/fetched_batches/kidstube_batch
```

### 4. Review Queue UI & CLI (`review`)

```bash
# Start lightweight Mac web UI at http://127.0.0.1:8000/review (and /assets for asset curation)
python -m app.cli review

# Or approve/reject directly from the CLI:
python -m app.cli review --list
python -m app.cli review --approve 1
# Safety-flagged videos (e.g. fun_fact factual checks) require explicit flag clearance before publish:
python -m app.cli review --approve 2 --clear-safety-flag
python -m app.cli review --reject 3 --notes "Adjust pacing"

# Remove mock-generated test videos from the review queue and database (asks for confirmation):
kidstube purge-mock
```

> Videos made with mock providers (`mock_llm`, `mock_tts`, `mock_image`, or mock render) display provider badges and a red **`MOCK - test audio/art`** badge in `/review` and CLI queue listings, and cannot be approved or published. `/review` also shows live YouTube upload status badges (`YT: Private`, `YT: Scheduled`, `YT: Error`) and links once uploaded. Real renders run mandatory `[silent_voice]` and `[voice_inaudible]` audio guards and save `voice.wav` (24 kHz mono), `bgm.wav`, and `audio_report.json` under `<out>/audio_debug/`.

### 5. YouTube Setup & Publish (`youtube`, `publish`)

Follow [docs/YOUTUBE_SETUP.md](docs/YOUTUBE_SETUP.md) to configure Google Cloud Desktop OAuth (`~/.kidstube/youtube/client_secret.json`, outside the repo), enable **Made for Kids**, and set `YOUTUBE_PROVIDER=youtube_api` in `.env` (keep `settings.kaggle.yaml` on `mock`).

```bash
# Desktop OAuth login, channel check, and environment diagnostics:
kidstube youtube auth
kidstube youtube whoami
kidstube youtube doctor

# Inspect exact videos.insert request body & run every refusal guardrail (uploads nothing):
kidstube publish --video-id 1 --dry-run

# Upload strictly Private + Made-for-Kids + status.containsSyntheticMedia=true (daily cap=3):
kidstube publish --video-id 1

# Schedule a private video release in UTC ISO 8601 (`privacyStatus` stays `private`):
kidstube publish --video-id 2 --schedule 2026-12-20T09:00:00Z

# Check recent uploads' privacy and YouTube processing status:
kidstube youtube status
```

### 6. Phase 5 Trend Engine (`topics`)

Collects upcoming `config/festivals.yaml` events plus free public YouTube Suggest autocomplete queries and Google Trends Daily RSS feeds (no paid APIs), filters against `config/blocklist.yaml` + `config/trends.yaml`, converts vetted signals into 100% original age 4–7 themes, deduplicates against recent DB topics/scripts, and feeds `mix_weights` (`evergreen` / `trend_seasonal` / `experiment`) into `batch`:

```bash
# Collect free trends + festival windows on Mac, save to DB, and sync tracked pool for Kaggle:
kidstube topics refresh --save-pool
# Offline calendar-only refresh (no HTTP requests):
kidstube topics refresh --offline --save-pool

# Inspect stored candidates, preview the next N-topic batch slate, or manually curate:
kidstube topics list
kidstube topics plan --n 6
kidstube topics add --title "Why Fireflies Glow" --theme "Simple science on fireflies" --format fun_fact
kidstube topics reject 12
```

To push curated trends to Kaggle batch runs, commit `config/trend_pool.yaml` before `kidstube kaggle push --mode batch`.

### 7. Phase 6 Analytics, Bandit Optimizer & Control Dashboard (`dashboard`, `analytics`)

Launch the unified Mac web control center at `http://127.0.0.1:8000/dashboard` (linked with `/review` and `/assets`) to manage topics/trends, analytics syncing, Studio CSV imports, A/B experiments, Bandit Optimizer arms, diagnostics, and guarded publishing in one place:

```bash
# Start unified Control Dashboard (/dashboard, /review, /assets):
kidstube dashboard
# Or: kidstube review

# Optional: grant yt-analytics.readonly for YouTube Analytics API v2 reports (or use Studio CSV):
kidstube youtube auth --analytics

# Sync views/retention, import Studio CSV exports, update Thompson-sampling posteriors, & report:
kidstube analytics sync
kidstube analytics import-csv path/to/studio_export.csv
kidstube analytics optimize
kidstube analytics report
kidstube analytics experiment create --name fact_vs_rhyme --attribute format_id --variant-a fun_fact --variant-b rhyme_song
kidstube analytics experiment evaluate
```

---

## Testing

Fast unit/pipeline tests skip slow FFmpeg video renders and full-size `1080x1920` image generation by default so local Mac runs stay cool and fast while working. Run slow tests only before committing a phase:

```bash
# Fast tests (default while developing; skips @pytest.mark.slow)
pytest -v

# Slow FFmpeg & full-resolution image tests (run before committing a phase)
pytest -m slow -v

# Full suite (fast + slow)
pytest --run-slow -v

# Lint and type-check
ruff check app tests kaggle
mypy app
```
