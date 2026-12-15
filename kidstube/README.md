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

# On Kaggle GPU only: install optional [kaggle] extra (torch, transformers, bitsandbytes, kokoro, diffusers, rembg)
# pip install -e ".[kaggle]"

# Copy environment template (mock providers require zero API keys)
cp .env.example .env
```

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

1. **Stage 1 — Build pending assets** (Kaggle `KIDSTUBE_MODE=assets` with `flux2_klein`, or locally with `--mock`):
   ```bash
   # Local Mac mock asset library (Pillow sprites, status=pending):
   python -m app.cli build-assets --mock

   # On Kaggle GPU (KIDSTUBE_MODE=assets):
   python -m app.cli --settings config/settings.kaggle.yaml build-assets --only-missing --out /kaggle/working/kidstube_assets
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

   # On Kaggle GPU (KIDSTUBE_MODE=batch; pulls approved assets/, runs LLM + Kokoro + SceneComposer + FFmpeg):
   python -m app.cli --settings config/settings.kaggle.yaml batch --n 5 --out /kaggle/working/kidstube_batch
   ```

See [kaggle/README.md](kaggle/README.md), [kaggle/run_batch_kaggle.py](kaggle/run_batch_kaggle.py), and [kaggle/pipo_friends_batch.ipynb](kaggle/pipo_friends_batch.ipynb) for the full Kaggle GPU notebook (`MODE=assets` and `MODE=batch`). Model and cutout licences are documented in [config/licenses.md](config/licenses.md).

### 2b. Script Validation, Safety & Evaluation (`eval-scripts`)
Phase 2 adds externalized per-format prompts (`config/prompts/`), copyrighted IP/safety blocklists (`config/blocklist.yaml`), `local_hf_4bit` (`app/providers/local_hf_llm.py`, lazy-loaded from `[kaggle]`), a 3-attempt validation/safety retry loop, an n-gram variety guard (excluding cast names and catchphrases) + soft `hook_type` diversity rule, LLM + rule-based script safety, and a pre-render `FrameSafetyChecker` interface.

```bash
# Evaluate 20 scripts across validation, retries, safety, and variety stats (mock provider tests pipeline only):
kidstube eval-scripts --n 20
# Or:
python -m app.cli eval-scripts --n 20
```

### 3. Fetch Kaggle outputs onto your Mac (`fetch`)

```bash
# Download via Kaggle API (`kaggle` CLI + KAGGLE_USERNAME/KAGGLE_KEY in .env) and queue for review:
python -m app.cli fetch --kernel <kaggle-username>/<kernel-slug>

# Or import an already-downloaded local batch directory:
python -m app.cli fetch --from-dir ./artifacts/batch_local
```

### 4. Review Queue UI & CLI (`review`)

```bash
# Start lightweight Mac web UI at http://127.0.0.1:8000/review (and /assets for asset curation)
python -m app.cli review

# Or approve/reject directly from the CLI:
python -m app.cli review --list
python -m app.cli review --approve 1
python -m app.cli review --reject 2 --notes "Adjust pacing"
```

### 5. Publish approved videos (`publish`)

```bash
# Uploads ONLY approved videos; enforces privacy_status="private" and self_declared_made_for_kids=true
python -m app.cli publish
python -m app.cli publish --video-id 1
```

*(In Phase 3, `local_hf_4bit`, `kokoro`, and `flux2_klein` are implemented with lazy optional `[kaggle]` imports alongside `SceneComposer` and `/assets` curation; real YouTube OAuth upload arrives in Phase 4.)*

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
