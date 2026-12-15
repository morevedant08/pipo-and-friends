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

# Install kidstube and dev tools
pip install -e ".[dev]"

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

### 2. Environment-agnostic, resumable batch (`batch`)
Writes self-contained `MP4` + metadata `JSON` + thumbnail per video into `--out DIR` and updates `checkpoint.json` after every completed video. Re-running the exact same command skips already-completed videos cleanly.

```bash
# Local Mac (uses mock providers from config/settings.yaml):
python -m app.cli batch --n 3 --out ./artifacts/batch_local

# On Kaggle (selects real providers from config/settings.kaggle.yaml):
python -m app.cli --settings config/settings.kaggle.yaml batch --n 5 --out /kaggle/working/kidstube_batch
```

See [kaggle/README.md](kaggle/README.md), [kaggle/run_batch_kaggle.py](kaggle/run_batch_kaggle.py), and [kaggle/pipo_friends_batch.ipynb](kaggle/pipo_friends_batch.ipynb) for the full Kaggle GPU notebook (clones repo, installs deps, downloads 7–14B 4-bit LLM, Kokoro-82M TTS, and FLUX.2 Klein 4B for visual assets, and runs `batch`).

### 3. Fetch Kaggle outputs onto your Mac (`fetch`)

```bash
# Download via Kaggle API (`kaggle` CLI + KAGGLE_USERNAME/KAGGLE_KEY in .env) and queue for review:
python -m app.cli fetch --kernel <kaggle-username>/<kernel-slug>

# Or import an already-downloaded local batch directory:
python -m app.cli fetch --from-dir ./artifacts/batch_local
```

### 4. Review Queue UI & CLI (`review`)

```bash
# Start lightweight Mac web UI at http://127.0.0.1:8000/review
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

*(In Phase 1, `youtube: mock` logs the guarded upload check without calling YouTube; real OAuth upload arrives in Phase 4.)*

---

## Testing & Code Quality

```bash
pytest -v
ruff check app tests kaggle
mypy app
```
