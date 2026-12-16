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
import importlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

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

MIN_TORCH_VERSION = (2, 4, 0)
MIN_TRANSFORMERS_VERSION = (4, 46, 0)
PIP_FAILURE_TAIL_LINES = 40
_SECRET_TOKEN_RE = re.compile(
    r"(KGAT_[A-Za-z0-9._-]+|hf_[A-Za-z0-9]+|gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+)"
)


def _redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact API/Git tokens from logs and subprocess error messages."""
    cleaned = _SECRET_TOKEN_RE.sub("***REDACTED***", text)
    for sec in extra_secrets:
        if sec:
            cleaned = cleaned.replace(sec, "***")
    for env_key in ("HF_TOKEN", "GITHUB_TOKEN", "KAGGLE_API_TOKEN", "KAGGLE_KEY"):
        val = os.environ.get(env_key, "").strip()
        if val:
            cleaned = cleaned.replace(val, "***")
    return cleaned


def _parse_version_tuple(raw_version: str | None) -> tuple[int, ...]:
    """Parse leading numeric version components (e.g. '2.6.0+cu124' -> (2, 6, 0))."""
    if not raw_version:
        return ()
    match = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", raw_version)
    if not match:
        return ()
    return tuple(int(part) for part in match.groups() if part is not None)


def _pkg_version(dist_name: str) -> str | None:
    """Return installed package version or None if missing."""
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _version_at_least(raw_version: str | None, minimum: tuple[int, ...]) -> bool:
    parsed = _parse_version_tuple(raw_version)
    if not parsed:
        return False
    padded = parsed + (0,) * max(0, len(minimum) - len(parsed))
    return padded[: len(minimum)] >= minimum


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    secrets: tuple[str, ...] = (),
) -> None:
    safe_cmd = [_redact_secrets(part, secrets) for part in cmd]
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
        detail = (
            _redact_secrets(f"{proc.stderr or ''}\n{proc.stdout or ''}".strip(), secrets)
            if has_secrets
            else ""
        )
        msg = f"Command failed (code {proc.returncode}): {' '.join(safe_cmd)}"
        if detail:
            msg = f"{msg}\n{detail}"
        raise RuntimeError(msg)


def run_pip_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    secrets: tuple[str, ...] = (),
) -> str:
    """Run pip without -q, keep token redaction, and show LAST 40 lines on failure."""
    safe_cmd = [_redact_secrets(part, secrets) for part in cmd]
    print("+", " ".join(safe_cmd))
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    output = _redact_secrets(proc.stdout or "", secrets)
    lines = output.splitlines()
    if proc.returncode != 0:
        tail = "\n".join(lines[-PIP_FAILURE_TAIL_LINES:])
        shown = min(len(lines), PIP_FAILURE_TAIL_LINES)
        raise RuntimeError(
            f"pip failed (code {proc.returncode}): {' '.join(safe_cmd)}\n"
            f"--- Last {shown} lines of pip output ---\n{tail}"
        )
    if output.strip():
        print(output.rstrip())
    return output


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


def inspect_torch_and_transformers() -> dict[str, Any]:
    """Inspect preinstalled torch (with CUDA status) and transformers versions."""
    torch_ver = _pkg_version("torch")
    cuda_ver: str | None = None
    has_cuda = False
    try:
        import torch

        torch_ver = getattr(torch, "__version__", torch_ver)
        cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
        cuda_avail = bool(hasattr(torch, "cuda") and torch.cuda.is_available())
        has_cuda = bool(cuda_ver) or cuda_avail
    except Exception:
        pass

    torch_ok = bool(has_cuda and _version_at_least(torch_ver, MIN_TORCH_VERSION))

    trf_ver = _pkg_version("transformers")
    if trf_ver is None:
        try:
            import transformers

            trf_ver = getattr(transformers, "__version__", None)
        except Exception:
            trf_ver = None
    trf_ok = _version_at_least(trf_ver, MIN_TRANSFORMERS_VERSION)
    return {
        "torch_version": torch_ver,
        "torch_has_cuda": has_cuda,
        "torch_cuda_version": cuda_ver,
        "torch_ok": torch_ok,
        "transformers_version": trf_ver,
        "transformers_ok": trf_ok,
    }


def install_kaggle_dependencies(
    project_dir: Path,
    *,
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Install [kaggle] + --ignore-requires-python kokoro without reinstalling good CUDA torch."""
    status = inspect_torch_and_transformers()
    if status["torch_ok"]:
        print(
            f"Keeping preinstalled CUDA torch {status['torch_version']} "
            f"(cuda={status['torch_cuda_version']}); skipping torch reinstall."
        )
    else:
        print(
            f"Preinstalled torch requires install/upgrade (version={status['torch_version']}, "
            f"cuda={status['torch_has_cuda']}, need >=2.4.0 with CUDA)."
        )
        if (
            status["torch_version"] is not None
            and not status["torch_has_cuda"]
            and shutil.which("nvidia-smi") is not None
        ):
            run_pip_cmd(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--upgrade",
                    "--force-reinstall",
                    "torch>=2.4.0",
                ],
                cwd=project_dir,
                secrets=secrets,
            )

    if status["transformers_ok"]:
        print(
            f"Keeping preinstalled transformers {status['transformers_version']} (>=4.46.0)."
        )
    else:
        print(
            f"Preinstalled transformers missing or <4.46.0 ({status['transformers_version']}); "
            "upgrading transformers>=4.46.0."
        )

    # Step (a): install project + [kaggle] extra (excludes kokoro for Python 3.13 compatibility)
    run_pip_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade-strategy",
            "only-if-needed",
            "-e",
            ".[kaggle]",
        ],
        cwd=project_dir,
        secrets=secrets,
    )

    # Step (b): install kokoro + misaki ignoring Python <3.13 metadata cap on Kaggle
    run_pip_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--ignore-requires-python",
            "--upgrade-strategy",
            "only-if-needed",
            "kokoro>=0.9.4",
            "misaki[en]>=0.9.4",
            "soundfile",
        ],
        cwd=project_dir,
        secrets=secrets,
    )

    importlib.invalidate_caches()
    final_status = inspect_torch_and_transformers()
    print(
        "Installed dependency versions used -> "
        f"torch={final_status['torch_version']} (cuda={final_status['torch_cuda_version']}), "
        f"transformers={final_status['transformers_version']}"
    )
    return final_status


def _upgrade_diffusers_only(project_dir: Path | None, secrets: tuple[str, ...] = ()) -> str | None:
    """Upgrade only diffusers when installed version lacks Flux2KleinPipeline."""
    for mod_name in list(sys.modules):
        if mod_name == "diffusers" or mod_name.startswith("diffusers."):
            del sys.modules[mod_name]
    run_pip_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--upgrade-strategy",
            "only-if-needed",
            "diffusers",
        ],
        cwd=project_dir,
        secrets=secrets,
    )
    importlib.invalidate_caches()
    new_ver = _pkg_version("diffusers")
    print(f"Upgraded diffusers -> {new_ver}")
    return new_ver


def preflight_check(
    mode: str,
    *,
    project_dir: Path | None = None,
    use_mock: bool = False,
    check_rembg: bool | None = None,
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Print GPU/package versions and verify all required imports before model download."""
    print("=== PREFLIGHT CHECK ===")
    py_ver = platform.python_version()
    print(f"Python: {py_ver} ({sys.version.split()[0]})")

    gpu_info: list[dict[str, Any]] = []
    try:
        import torch

        cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                name = torch.cuda.get_device_name(idx)
                props = torch.cuda.get_device_properties(idx)
                mem_gib = round(props.total_memory / (1024**3), 2)
                gpu_info.append({"index": idx, "name": name, "vram_gib": mem_gib})
                print(f"GPU {idx}: {name} | Memory: {mem_gib:.2f} GiB | CUDA: {cuda_ver}")
        else:
            print(f"GPU: unavailable (torch.cuda.is_available()=False, cuda={cuda_ver})")
    except Exception as exc:
        print(f"GPU: unable to query torch.cuda ({_redact_secrets(str(exc), secrets)})")

    tracked_pkgs = (
        "torch",
        "transformers",
        "diffusers",
        "accelerate",
        "bitsandbytes",
        "kokoro",
        "misaki",
    )
    versions = {pkg: (_pkg_version(pkg) or "not installed") for pkg in tracked_pkgs}
    print("Package versions:")
    for pkg, ver in versions.items():
        print(f"  - {pkg}: {ver}")

    if use_mock:
        print("Preflight import checks skipped (USE_MOCK_PROVIDERS=true).")
        return {"python": py_ver, "gpus": gpu_info, "versions": versions}

    require_rembg = (
        check_rembg
        if check_rembg is not None
        else (
            mode == "assets"
            or os.environ.get("KIDSTUBE_REQUIRE_REMBG", "").lower() in {"1", "true", "yes"}
        )
    )

    failures: list[str] = []

    # Auto-upgrade diffusers only if installed diffusers is too old for Flux2KleinPipeline
    diffusers_upgrade_error: str | None = None
    try:
        from diffusers import Flux2KleinPipeline  # noqa: F401
    except ImportError:
        if "diffusers" in sys.modules or _pkg_version("diffusers") is not None:
            print("Installed diffusers is missing Flux2KleinPipeline; upgrading only diffusers...")
            try:
                new_diff_ver = _upgrade_diffusers_only(project_dir, secrets=secrets)
                versions["diffusers"] = new_diff_ver or versions["diffusers"]
            except Exception as upg_exc:
                diffusers_upgrade_error = _redact_secrets(str(upg_exc), secrets)

    def _check_import(label: str, fn: Any) -> None:
        try:
            fn()
        except Exception as exc:
            detail = _redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
            if label.startswith("diffusers") and diffusers_upgrade_error:
                detail = f"{detail} (upgrade failed: {diffusers_upgrade_error})"
            failures.append(f"  - {label}: {detail}")

    def _imp_kokoro() -> None:
        from kokoro import KPipeline  # noqa: F401

    def _imp_diffusers() -> None:
        from diffusers import Flux2KleinPipeline  # noqa: F401

    def _imp_transformers() -> None:
        import transformers  # noqa: F401
        from transformers import (  # noqa: F401
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

    def _imp_rembg() -> None:
        from rembg import new_session, remove  # noqa: F401

    _check_import("kokoro (KPipeline)", _imp_kokoro)
    _check_import("diffusers (Flux2KleinPipeline)", _imp_diffusers)
    _check_import(
        "transformers (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig)",
        _imp_transformers,
    )
    if require_rembg:
        _check_import("rembg (new_session, remove)", _imp_rembg)

    if failures:
        summary = "\n".join(failures)
        raise RuntimeError(
            f"Preflight failed ({len(failures)} import check(s) failed):\n{summary}"
        )

    print("Preflight PASSED: all required runtime imports verified.")
    return {"python": py_ver, "gpus": gpu_info, "versions": versions}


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
# ## 2. Install system & Python dependencies (`ffmpeg`, `espeak-ng`, two-step `[kaggle]` + `kokoro`)

# %%
run_cmd(["apt-get", "update", "-qq"])
run_cmd(["apt-get", "install", "-y", "-qq", "ffmpeg", "espeak-ng"])
install_kaggle_dependencies(PROJECT_DIR)

# %% [markdown]
# ## 2b. Preflight Check (GPU, Versions, & Imports Before Downloading Models)

# %%
preflight_check(mode=MODE, project_dir=PROJECT_DIR, use_mock=USE_MOCK_PROVIDERS)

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
