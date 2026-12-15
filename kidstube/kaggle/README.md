# Kaggle GPU Runner (`kaggle/`)

To keep your Mac lightly loaded, all heavy AI generation and FFmpeg rendering runs in a Kaggle GPU notebook (`P100` / `T4 x2` / `L4`), while your Mac handles only mock development, local review, and YouTube upload.

## Files
- `run_batch_kaggle.py`: Jupytext-compatible Kaggle script (`# %%` cells)
- `pipo_friends_batch.ipynb`: Ready-to-upload Kaggle notebook

## Models Used on Kaggle
1. **LLM (7–14B 4-bit)**: `Qwen/Qwen2.5-7B-Instruct` (or `14B` via `KIDSTUBE_LLM_MODEL`)
2. **TTS**: `hexgrad/Kokoro-82M`
3. **Visual Assets Only**: `black-forest-labs/FLUX.2-klein-4B` (generates still scene/character PNGs; motion is applied via FFmpeg)

## Workflow
1. Push your repo to GitHub and upload `pipo_friends_batch.ipynb` (or `run_batch_kaggle.py`) to Kaggle with Internet + GPU enabled.
2. Set `KIDSTUBE_REPO_URL` (and `HF_TOKEN` if gated) in Kaggle environment variables / notebook cell 1.
   - During Phase 1, keep `KIDSTUBE_USE_MOCK=true` to smoke-test the full Kaggle batch pipeline.
   - Once Phase 2–3 real providers (`local_hf_4bit`, `kokoro`, `flux2_klein`) are added, set `KIDSTUBE_USE_MOCK=false` (uses `config/settings.kaggle.yaml`).
3. Outputs are written to `/kaggle/working/kidstube_batch/` (`*.mp4`, `*.json`, `*_thumb.png`, `checkpoint.json`).
4. On your Mac, fetch, review, and publish:
   ```bash
   python -m app.cli fetch --kernel <your-kaggle-username>/<kernel-slug>
   python -m app.cli review
   python -m app.cli publish
   ```
