# Kaggle GPU Runner (`kaggle/`)

To keep your Mac lightly loaded, heavy AI generation and FFmpeg rendering run on Kaggle GPU (`P100` / `T4 x2` / `L4`), while your Mac handles mock development, human curation (`/review` and `/assets`), and YouTube uploads (`publish`).

## Files
- `run_batch_kaggle.py`: Jupytext-compatible Kaggle script (`# %%` cells)
- `pipo_friends_batch.ipynb`: Ready-to-upload Kaggle notebook

## Models Used on Kaggle
1. **LLM (7–14B 4-bit)**: `Qwen/Qwen2.5-7B-Instruct` (or `14B` via `KIDSTUBE_LLM_MODEL`)
2. **TTS**: `hexgrad/Kokoro-82M`
3. **Asset Library Only**: `black-forest-labs/FLUX.2-klein-4B` (T4 `float16` + CPU offload; generates character poses & backgrounds once)

## Two-Stage Kaggle Workflow (`MODE=assets` -> Mac Curation -> `MODE=batch`)

1. **Stage 1 — Build Pending Assets (`KIDSTUBE_MODE=assets`)**:
   - Upload `pipo_friends_batch.ipynb` (or `run_batch_kaggle.py`) to Kaggle with GPU + Internet enabled and set `KIDSTUBE_MODE=assets` (plus optional Kaggle Secret `HF_TOKEN`).
   - Kaggle installs `[kaggle]` + `ffmpeg` + `espeak-ng`, runs `build-assets`, and saves pending PNGs + `manifest.json` to `/kaggle/working/kidstube_assets/`.
2. **Stage 2 — Fetch, Curate & Commit on Mac**:
   ```bash
   python -m app.cli fetch --kernel <your-kaggle-username>/<kernel-slug>
   python -m app.cli review   # Open http://127.0.0.1:8000/assets to approve/reject/regenerate
   git add kidstube/assets && git commit -m "Add curated approved assets" && git push
   ```
   *(Only approved PNGs and `manifest.json` are tracked; `assets/raw/`, `assets/pending/`, and `assets/rejected/` are gitignored.)*
3. **Stage 3 — Generate Shorts Batch (`KIDSTUBE_MODE=batch`)**:
   - Run Kaggle with `KIDSTUBE_MODE=batch` (pulls your approved `assets/`, fails early if none are approved, generates scripts + Kokoro TTS + SceneComposer + FFmpeg MP4s into `/kaggle/working/kidstube_batch/`).
   - Fetch onto Mac, review at `http://127.0.0.1:8000/review`, and publish approved videos:
   ```bash
   python -m app.cli fetch --kernel <your-kaggle-username>/<kernel-slug>
   python -m app.cli review
   python -m app.cli publish
   ```
