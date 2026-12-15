# %% [markdown]
# # Pipo & Friends (`kidstube`) — Kaggle GPU Batch Generator
#
# Heavy compute runs on Kaggle GPU so Mac stays light (mock dev, review UI, upload only).
#
# Models downloaded on Kaggle:
# - **LLM (7–14B 4-bit)**: `Qwen/Qwen2.5-7B-Instruct` (or `14B`) with `bitsandbytes` 4-bit NF4
# - **TTS**: `hexgrad/Kokoro-82M`
# - **Image Assets Only**: `black-forest-labs/FLUX.2-klein-4B` (scene/character stills only)

# %%
import os
import subprocess
import sys
from pathlib import Path

# --- Configuration (edit these or pass via Kaggle Secrets / Env Vars) ---
REPO_URL = os.environ.get("KIDSTUBE_REPO_URL", "https://github.com/YOUR_USERNAME/pipo-and-friends.git")
REPO_BRANCH = os.environ.get("KIDSTUBE_REPO_BRANCH", "main")
BATCH_N = int(os.environ.get("KIDSTUBE_BATCH_N", "5"))

# Use "mock" during Phase 1 smoke tests; set to "false" once Phase 2-3 real providers are enabled.
USE_MOCK_PROVIDERS = os.environ.get("KIDSTUBE_USE_MOCK", "true").lower() == "true"

# Model IDs (7-14B 4-bit LLM, Kokoro-82M TTS, FLUX.2 Klein 4B for visual assets only)
LLM_MODEL_ID = os.environ.get("KIDSTUBE_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
TTS_MODEL_ID = os.environ.get("KIDSTUBE_TTS_MODEL", "hexgrad/Kokoro-82M")
IMAGE_MODEL_ID = os.environ.get("KIDSTUBE_IMAGE_MODEL", "black-forest-labs/FLUX.2-klein-4B")

WORKING_ROOT = Path("/kaggle/working")
REPO_DIR = WORKING_ROOT / "repo"
MODELS_DIR = WORKING_ROOT / "models"
OUTPUT_DIR = WORKING_ROOT / "kidstube_batch"


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


# %% [markdown]
# ## 1. Clone (or update) GitHub repository

# %%
if not REPO_DIR.exists():
    run_cmd(["git", "clone", "--branch", REPO_BRANCH, "--depth", "1", REPO_URL, str(REPO_DIR)])
else:
    run_cmd(["git", "fetch", "origin", REPO_BRANCH], cwd=REPO_DIR)
    run_cmd(["git", "checkout", REPO_BRANCH], cwd=REPO_DIR)
    run_cmd(["git", "pull", "--ff-only", "origin", REPO_BRANCH], cwd=REPO_DIR)

# Locate `kidstube/` project directory whether at repo root or under a subfolder
if (REPO_DIR / "pyproject.toml").exists():
    PROJECT_DIR = REPO_DIR
elif (REPO_DIR / "kidstube" / "pyproject.toml").exists():
    PROJECT_DIR = REPO_DIR / "kidstube"
elif (REPO_DIR / "pipo-and-friends" / "kidstube" / "pyproject.toml").exists():
    PROJECT_DIR = REPO_DIR / "pipo-and-friends" / "kidstube"
else:
    raise FileNotFoundError(f"Could not locate kidstube pyproject.toml inside {REPO_DIR}")

print("Using PROJECT_DIR:", PROJECT_DIR)

# %% [markdown]
# ## 2. Install system & Python dependencies (FFmpeg, espeak-ng, ML stack)

# %%
run_cmd(["apt-get", "update", "-qq"])
run_cmd(["apt-get", "install", "-y", "-qq", "ffmpeg", "espeak-ng"])
run_cmd([sys.executable, "-m", "pip", "install", "-q", "-e", "."], cwd=PROJECT_DIR)
run_cmd(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "huggingface_hub",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "diffusers",
        "kokoro",
        "soundfile",
    ]
)

# %% [markdown]
# ## 3. Download models to `/kaggle/working/models`
# - LLM 7-14B (configured for 4-bit bitsandbytes loading)
# - Kokoro-82M (TTS)
# - FLUX.2 Klein 4B (still image assets only)

# %%
from huggingface_hub import snapshot_download  # noqa: E402

MODELS_DIR.mkdir(parents=True, exist_ok=True)
model_targets = {
    "llm_4bit": LLM_MODEL_ID,
    "tts_kokoro": TTS_MODEL_ID,
    "image_flux2_klein_4b": IMAGE_MODEL_ID,
}

for label, repo_id in model_targets.items():
    target_path = MODELS_DIR / label
    print(f"Downloading {label}: {repo_id} -> {target_path}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_path),
        token=os.environ.get("HF_TOKEN") or None,
    )

# %% [markdown]
# ## 4. Run resumable batch pipeline & save MP4 + metadata JSON to `/kaggle/working`

# %%
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

batch_cmd = [sys.executable, "-m", "app.cli"]
if not USE_MOCK_PROVIDERS:
    # Real providers (local_hf_4bit, kokoro, flux2_klein) are selected in settings.kaggle.yaml
    batch_cmd.extend(["--settings", "config/settings.kaggle.yaml"])
batch_cmd.extend(["batch", "--n", str(BATCH_N), "--out", str(OUTPUT_DIR)])

env = os.environ.copy()
env["KIDSTUBE_MODELS_DIR"] = str(MODELS_DIR)
print("Running:", " ".join(batch_cmd))
subprocess.run(batch_cmd, cwd=str(PROJECT_DIR), env=env, check=True)

# %%
print("\nGenerated files ready in /kaggle/working/kidstube_batch:")
for path in sorted(OUTPUT_DIR.iterdir()):
    size_kb = path.stat().st_size / 1024.0
    print(f" - {path.name} ({size_kb:.1f} KB)")
