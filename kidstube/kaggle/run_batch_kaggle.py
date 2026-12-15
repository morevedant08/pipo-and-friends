# %% [markdown]
# # Pipo & Friends (`kidstube`) — Kaggle GPU Runner (`MODE=assets` / `MODE=batch`)
#
# Heavy compute runs on Kaggle GPU so Mac stays light (mock dev, `/review`, `/assets`, `publish`).
#
# Models downloaded on Kaggle:
# - **LLM (7–14B 4-bit)**: `Qwen/Qwen2.5-7B-Instruct` (or `14B`) with `bitsandbytes` 4-bit NF4
# - **TTS**: `hexgrad/Kokoro-82M`
# - **Image Assets Only**: `black-forest-labs/FLUX.2-klein-4B` (T4 fp16 + CPU offload)

# %%
import json
import os
import subprocess
import sys
from pathlib import Path

# Explicit two-stage Kaggle workflow:
#   MODE=assets -> generates pending character cutouts + backgrounds into /kaggle/working
#   MODE=batch  -> validates approved assets exist, then renders N Shorts into /kaggle/working
MODE = os.environ.get("KIDSTUBE_MODE", os.environ.get("MODE", "batch")).strip().lower()
if MODE not in {"assets", "batch"}:
    raise ValueError(f"Unsupported KIDSTUBE_MODE='{MODE}'. Expected 'assets' or 'batch'.")

REPO_URL = os.environ.get(
    "KIDSTUBE_REPO_URL", "https://github.com/morevedant08/pipo-and-friends.git"
)
REPO_BRANCH = os.environ.get("KIDSTUBE_REPO_BRANCH", "main")
BATCH_N = int(os.environ.get("KIDSTUBE_BATCH_N", "5"))
USE_MOCK_PROVIDERS = os.environ.get("KIDSTUBE_USE_MOCK", "false").lower() == "true"

# Model IDs (7-14B 4-bit LLM, Kokoro-82M TTS, FLUX.2 Klein 4B for visual assets only)
LLM_MODEL_ID = os.environ.get("KIDSTUBE_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
TTS_MODEL_ID = os.environ.get("KIDSTUBE_TTS_MODEL", "hexgrad/Kokoro-82M")
IMAGE_MODEL_ID = os.environ.get("KIDSTUBE_IMAGE_MODEL", "black-forest-labs/FLUX.2-klein-4B")

WORKING_ROOT = Path("/kaggle/working")
REPO_DIR = WORKING_ROOT / "repo"
MODELS_DIR = WORKING_ROOT / "models"
ASSETS_OUT_DIR = WORKING_ROOT / "kidstube_assets"
BATCH_OUT_DIR = WORKING_ROOT / "kidstube_batch"


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    secrets: tuple[str, ...] = (),
) -> None:
    safe_cmd = list(cmd)
    for sec in secrets:
        if sec:
            safe_cmd = [part.replace(sec, "***") for part in safe_cmd]
    print("+", " ".join(safe_cmd))

    has_secrets = any(bool(s) for s in secrets)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=has_secrets,
        text=has_secrets,
        check=False,
    )
    if proc.returncode != 0:
        detail = f"{proc.stderr or ''}\n{proc.stdout or ''}".strip() if has_secrets else ""
        for sec in secrets:
            if sec:
                detail = detail.replace(sec, "***")
        msg = f"Command failed (code {proc.returncode}): {' '.join(safe_cmd)}"
        if detail:
            msg = f"{msg}\n{detail}"
        raise RuntimeError(msg)


def get_optional_kaggle_secret(secret_name: str, *, check_env: bool = True) -> str | None:
    """Read a secret from env (if enabled) or Kaggle Secrets without logging or persisting it."""
    if check_env:
        env_tok = os.environ.get(secret_name, "").strip()
        if env_tok:
            return env_tok
    try:
        from kaggle_secrets import UserSecretsClient

        secret_tok = UserSecretsClient().get_secret(secret_name)
        return str(secret_tok).strip() or None
    except Exception:
        return None


def get_optional_hf_token() -> str | None:
    """Read optional HF_TOKEN from env or Kaggle Secrets without ever hardcoding credentials."""
    return get_optional_kaggle_secret("HF_TOKEN", check_env=True)


def get_optional_github_token() -> str | None:
    """Read optional GITHUB_TOKEN strictly from Kaggle Secrets for private repo cloning."""
    return get_optional_kaggle_secret("GITHUB_TOKEN", check_env=False)


def build_clone_url(repo_url: str, github_token: str | None) -> str:
    """Attach in-memory HTTPS token for private clone when a token is provided."""
    if github_token and repo_url.startswith("https://"):
        return f"https://x-access-token:{github_token}@{repo_url.removeprefix('https://')}"
    return repo_url


def sync_git_repo(repo_url: str, repo_branch: str, repo_dir: Path) -> None:
    """Clone or update repo via optional Kaggle Secret GITHUB_TOKEN safely and clean origin."""
    github_token = get_optional_github_token()
    clone_url = build_clone_url(repo_url, github_token)
    secrets = (github_token,) if github_token else ()
    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        if not repo_dir.exists():
            mode_label = "private via Kaggle Secret" if github_token else "public"
            print(f"Cloning repository ({mode_label}): {repo_url}")
            run_cmd(
                [
                    "git",
                    "clone",
                    "--branch",
                    repo_branch,
                    "--depth",
                    "1",
                    clone_url,
                    str(repo_dir),
                ],
                env=git_env,
                secrets=secrets,
            )
        else:
            if github_token:
                run_cmd(
                    ["git", "remote", "set-url", "origin", clone_url],
                    cwd=repo_dir,
                    env=git_env,
                    secrets=secrets,
                )
            run_cmd(
                ["git", "fetch", "origin", repo_branch],
                cwd=repo_dir,
                env=git_env,
                secrets=secrets,
            )
            run_cmd(["git", "checkout", repo_branch], cwd=repo_dir, env=git_env)
            run_cmd(
                ["git", "pull", "--ff-only", "origin", repo_branch],
                cwd=repo_dir,
                env=git_env,
                secrets=secrets,
            )
    finally:
        # Remove token from git remote URL on disk and clear in-memory references immediately
        if github_token and (repo_dir / ".git").exists():
            subprocess.run(
                ["git", "remote", "set-url", "origin", repo_url],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                check=False,
            )
        github_token = None
        clone_url = repo_url


# %% [markdown]
# ## 1. Clone (or update) GitHub repository & fail early if `MODE=batch` lacks approved assets

# %%
sync_git_repo(REPO_URL, REPO_BRANCH, REPO_DIR)

if (REPO_DIR / "pyproject.toml").exists():
    PROJECT_DIR = REPO_DIR
elif (REPO_DIR / "kidstube" / "pyproject.toml").exists():
    PROJECT_DIR = REPO_DIR / "kidstube"
elif (REPO_DIR / "pipo-and-friends" / "kidstube" / "pyproject.toml").exists():
    PROJECT_DIR = REPO_DIR / "pipo-and-friends" / "kidstube"
else:
    raise FileNotFoundError(f"Could not locate kidstube pyproject.toml inside {REPO_DIR}")

print("Using PROJECT_DIR:", PROJECT_DIR, "| MODE:", MODE)

if MODE == "batch" and not USE_MOCK_PROVIDERS:
    manifest_file = PROJECT_DIR / "assets" / "manifest.json"
    if not manifest_file.exists():
        raise RuntimeError(
            f"MODE=batch aborted early: {manifest_file} not found. "
            "Run MODE=assets first, fetch & approve assets on Mac (/assets), "
            "commit & push assets/, then re-run MODE=batch."
        )
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    approved = [a for a in manifest_data.get("assets", []) if a.get("status") == "approved"]
    has_bg = any(a.get("kind") == "background" for a in approved)
    has_char = any(a.get("kind") == "character" for a in approved)
    if not (has_bg and has_char):
        raise RuntimeError(
            "MODE=batch aborted early: approved character AND background assets are required "
            f"in {manifest_file}. Curate assets via `kidstube fetch` + `/assets` on Mac first."
        )

# %% [markdown]
# ## 2. Install system & Python dependencies (`ffmpeg`, `espeak-ng`, `[kaggle]` extra)

# %%
run_cmd(["apt-get", "update", "-qq"])
run_cmd(["apt-get", "install", "-y", "-qq", "ffmpeg", "espeak-ng"])
run_cmd([sys.executable, "-m", "pip", "install", "-q", "-e", ".[kaggle]"], cwd=PROJECT_DIR)

# %% [markdown]
# ## 3. Download required models to `/kaggle/working/models`

# %%
MODELS_DIR.mkdir(parents=True, exist_ok=True)
hf_token = get_optional_hf_token()
all_model_targets = {
    "llm_4bit": LLM_MODEL_ID,
    "tts_kokoro": TTS_MODEL_ID,
    "image_flux2_klein_4b": IMAGE_MODEL_ID,
}

if not USE_MOCK_PROVIDERS:
    from huggingface_hub import snapshot_download

    selected_keys = (
        ["image_flux2_klein_4b"] if MODE == "assets" else ["llm_4bit", "tts_kokoro"]
    )
    for label in selected_keys:
        repo_id = all_model_targets[label]
        target_path = MODELS_DIR / label
        print(f"Downloading {label}: {repo_id} -> {target_path}")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target_path),
            token=hf_token,
        )

# %% [markdown]
# ## 4. Execute `MODE=assets` or `MODE=batch`

# %%
env = os.environ.copy()
env["KIDSTUBE_MODELS_DIR"] = str(MODELS_DIR)
if hf_token:
    env["HF_TOKEN"] = hf_token

base_cli = [sys.executable, "-m", "app.cli"]
if not USE_MOCK_PROVIDERS:
    base_cli.extend(["--settings", "config/settings.kaggle.yaml"])

if MODE == "assets":
    ASSETS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    assets_cmd = [*base_cli, "build-assets", "--only-missing", "--out", str(ASSETS_OUT_DIR)]
    run_cmd(assets_cmd, cwd=PROJECT_DIR, env=env)
    active_out = ASSETS_OUT_DIR
else:
    BATCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    batch_cmd = [*base_cli, "batch", "--n", str(BATCH_N), "--out", str(BATCH_OUT_DIR)]
    run_cmd(batch_cmd, cwd=PROJECT_DIR, env=env)
    active_out = BATCH_OUT_DIR

# %%
print(f"\nGenerated outputs in {active_out}:")
for path in sorted(active_out.rglob("*")):
    if path.is_file():
        size_kb = path.stat().st_size / 1024.0
        print(f" - {path.relative_to(active_out)} ({size_kb:.1f} KB)")
