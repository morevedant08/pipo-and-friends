# Kaggle GPU Runner (`kaggle/`)

To keep your Mac lightly loaded, heavy AI generation and FFmpeg rendering run on Kaggle GPU (`P100` / `T4 x2` / `L4`), while your Mac handles mock development, human curation (`/review` and `/assets`), and YouTube uploads (`publish`).

## Files
- `run_batch_kaggle.py`: Jupytext-compatible Kaggle script (`# %%` cells)
- `pipo_friends_batch.ipynb`: Ready-to-upload Kaggle notebook

## Models Used on Kaggle
1. **LLM (7–14B 4-bit)**: `Qwen/Qwen2.5-7B-Instruct` (or `14B` via `KIDSTUBE_LLM_MODEL`)
2. **TTS**: `hexgrad/Kokoro-82M`
3. **Asset Library Only**: `black-forest-labs/FLUX.2-klein-4B` (T4 `float16` + CPU offload; generates character poses & backgrounds once)

## Authentication & Setup (Mac CLI + Private Repo Secret)

1. **Kaggle CLI (`[tools]` extra on Mac)**:
   ```bash
   pip install -e ".[tools]"
   ```
   Authenticate using the Kaggle CLI's native mechanisms (no `KAGGLE_KEY` required):
   - Recommended: save your `KGAT_...` token in `~/.kaggle/access_token` (or export `KAGGLE_API_TOKEN`), or run `kaggle auth login` (legacy `~/.kaggle/kaggle.json` is also supported automatically).
   - Set only `KAGGLE_USERNAME` and `KAGGLE_KERNEL_SLUG` in `.env` (neither is secret).
2. **Optional Kaggle Secrets (in Kaggle Notebook Add-ons -> Secrets)**:
   - `GITHUB_TOKEN`: only needed if this GitHub repository is private. Read via `kaggle_secrets.UserSecretsClient`, used solely in memory during clone/pull, never printed or written to logs/files, and stripped from the git remote URL immediately after cloning. Public repos clone without it.
   - `HF_TOKEN`: optional Hugging Face token if a model requires gated access.

## Three-Mode Kaggle Workflow (`MODE=check` / `MODE=assets` -> Mac Curation -> `MODE=batch`)

0. **Optional Stage 0 — Preflight Only (`MODE=check`)**:
   ```bash
   kidstube kaggle push --mode check
   kidstube kaggle status
   ```
   Runs installs + preflight (Python, GPU, versions, imports including `from kokoro import KPipeline`, and a 1-sentence Kokoro synthesis test), prints a `PASS`/`FAIL` summary, and exits **without** downloading LLM or FLUX models.

1. **Stage 1 — Push & Build Pending Assets (`MODE=assets`)**:
   - From your Mac (generates `kaggle/kernel-metadata.json` with GPU + Internet + Private enabled and pushes a temporary copy of `pipo_friends_batch.ipynb` with `MODE="assets"`, leaving the repo notebook unchanged):
     ```bash
     kidstube kaggle push --mode assets
     kidstube kaggle status
     ```
   - Kaggle installs system deps (`ffmpeg`, `espeak-ng`), runs constrained installs (`kaggle/constraints.txt` keeping `numpy<2.4` and `spacy>=3.7,<4`, `[kaggle]`, `--no-deps --ignore-requires-python` `kokoro`/`misaki` + explicit deps excluding `spacy-curated-transformers`, plus `en_core_web_sm` if missing; `[cutout]` `rembg`+`onnxruntime` is installed lazily only if colour-key cutout fails), runs preflight before downloading models, and saves pending PNGs + `manifest.json` to `/kaggle/working/kidstube_assets/`.
     > **`[kokoro]` note:** `kokoro>=0.9.4` and `misaki 0.9.4` declare `Requires-Python <3.13`, and `misaki[en]` backtracks via `spacy-curated-transformers`, so both are installed with `--no-deps --ignore-requires-python` and explicit runtime deps alongside `kaggle/constraints.txt`.
2. **Stage 2 — Fetch, Curate & Commit on Mac**:
   ```bash
   kidstube fetch
   kidstube review   # Open http://127.0.0.1:8000/assets to approve/reject/regenerate
   git add kidstube/assets && git commit -m "Add curated approved assets" && git push
   ```
   *(Only approved PNGs and `manifest.json` are tracked; `assets/raw/`, `assets/pending/`, and `assets/rejected/` are gitignored.)*
3. **Stage 3 — Push & Generate Shorts Batch (`MODE=batch`)**:
   - Push a batch run from Mac:
     ```bash
     kidstube kaggle push --mode batch --n 5
     kidstube kaggle status
     ```
   - Kaggle pulls your approved `assets/`, fails early if none are approved, and renders scripts + Kokoro TTS + SceneComposer + FFmpeg MP4s into `/kaggle/working/kidstube_batch/`.
   - Fetch onto Mac, review at `http://127.0.0.1:8000/review`, and publish approved videos:
   ```bash
   kidstube fetch
   kidstube review
   kidstube publish
   ```
