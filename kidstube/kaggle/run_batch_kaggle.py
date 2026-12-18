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
import fnmatch
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

# Set BEFORE importing huggingface_hub/transformers/diffusers/kokoro to disable Xet downloader
os.environ["HF_HUB_DISABLE_XET"] = "1"

# Explicit three-mode Kaggle workflow:
#   MODE=check  -> installs + preflight + per-character Kokoro WAV check (no LLM/FLUX)
#   MODE=assets -> generates pending character cutouts + backgrounds into /kaggle/working
#   MODE=batch  -> validates approved assets exist, then renders N Shorts into /kaggle/working
MODE = os.environ.get("KIDSTUBE_MODE", os.environ.get("MODE", "batch")).strip().lower()
if MODE not in {"assets", "batch", "check"}:
    raise ValueError(f"Unsupported KIDSTUBE_MODE='{MODE}'. Expected 'assets', 'batch', or 'check'.")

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

def resolve_scratch_root() -> Path:
    """Use /kaggle/temp if present (else /tmp) for heavy models, never /kaggle/working."""
    override = os.environ.get("KIDSTUBE_SCRATCH_DIR", "").strip()
    if override:
        return Path(override)
    kaggle_temp = Path("/kaggle/temp")
    if kaggle_temp.exists() and kaggle_temp.is_dir():
        return kaggle_temp
    return Path(tempfile.gettempdir())


WORKING_ROOT = Path("/kaggle/working")
CHECK_OUT_DIR = WORKING_ROOT / "kidstube_check"
ASSETS_OUT_DIR = WORKING_ROOT / "kidstube_assets"
BATCH_OUT_DIR = WORKING_ROOT / "kidstube_batch"

SCRATCH_ROOT = resolve_scratch_root()
REPO_DIR = SCRATCH_ROOT / "repo"
MODELS_DIR = Path(os.environ.get("KIDSTUBE_MODELS_DIR") or (SCRATCH_ROOT / "kidstube_models"))
HF_HOME_DIR = SCRATCH_ROOT / "hf_home"
os.environ["HF_HOME"] = str(HF_HOME_DIR)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_HOME_DIR / "hub")

MIN_TORCH_VERSION = (2, 4, 0)
MIN_TRANSFORMERS_VERSION = (4, 51, 0)
DISK_SAFETY_MULTIPLIER = 1.3
DOWNLOAD_MAX_ATTEMPTS = 3
DOWNLOAD_RETRY_BACKOFF_BASE_SEC = 5.0
COMMON_IGNORE_PATTERNS = [
    "*.bin",
    "*.ckpt",
    "*.msgpack",
    "*.onnx",
    "*.onnx_data",
    "*fp32*",
    "*_fp32*",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.webp",
    "*.gif",
    "*.mp4",
    "*.wav",
    "eval/*",
    "samples/*",
    "README*",
]
PIP_FAILURE_TAIL_LINES = 40
_RUN_T0 = time.perf_counter()
_ORIG_SUBPROCESS_RUN = subprocess.run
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
    print("+", " ".join(safe_cmd), flush=True)

    has_secrets = any(bool(s) for s in secrets)
    use_patched_run = subprocess.run is not _ORIG_SUBPROCESS_RUN
    if has_secrets or use_patched_run:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        out_text = _redact_secrets(f"{proc.stdout or ''}\n{proc.stderr or ''}".strip(), secrets)
        if proc.returncode == 0 and out_text and not use_patched_run:
            print(out_text, flush=True)
        if proc.returncode != 0:
            msg = f"Command failed (code {proc.returncode}): {' '.join(safe_cmd)}"
            if out_text:
                msg = f"{msg}\n{out_text}"
            raise RuntimeError(msg)
        return

    # Stream merged stdout+stderr via Python stdout so papermill never duplicates stderr lines
    proc_stream = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail_lines: list[str] = []
    if proc_stream.stdout is not None:
        for raw_line in proc_stream.stdout:
            clean_line = _redact_secrets(raw_line.rstrip("\r\n"), secrets)
            print(clean_line, flush=True)
            tail_lines.append(clean_line)
            if len(tail_lines) > PIP_FAILURE_TAIL_LINES:
                tail_lines.pop(0)
    rc = proc_stream.wait()
    if rc != 0:
        detail = "\n".join(tail_lines)
        msg = f"Command failed (code {rc}): {' '.join(safe_cmd)}"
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
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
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
    """Inspect preinstalled torch (with CUDA status), transformers, numpy, and spacy."""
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
        "numpy_version": _pkg_version("numpy"),
        "spacy_version": _pkg_version("spacy"),
    }


def _constraints_args(project_dir: Path | None) -> tuple[list[str], Path | None]:
    """Return pip `-c <constraints.txt>` arguments when kaggle/constraints.txt exists."""
    if project_dir is None:
        return [], None
    cfile = project_dir / "kaggle" / "constraints.txt"
    if cfile.is_file():
        return ["-c", str(cfile)], cfile
    return [], None


def _has_spacy_en_core_web_sm() -> bool:
    """Return True if spaCy's small English model (`en_core_web_sm`) is installed."""
    try:
        import spacy

        return bool(spacy.util.is_package("en_core_web_sm"))
    except Exception:
        return importlib.util.find_spec("en_core_web_sm") is not None


def install_kaggle_dependencies(
    project_dir: Path,
    *,
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Install [kaggle] + --no-deps kokoro/misaki with constraints.txt (no churn/prereleases)."""
    c_args, c_file = _constraints_args(project_dir)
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
                    *c_args,
                    "--upgrade",
                    "--force-reinstall",
                    "torch>=2.4.0",
                ],
                cwd=project_dir,
                secrets=secrets,
            )

    if status["transformers_ok"]:
        print(
            f"Keeping preinstalled transformers {status['transformers_version']} (>=4.51.0)."
        )
    else:
        print(
            f"Preinstalled transformers missing or <4.51.0 ({status['transformers_version']}); "
            "upgrading transformers>=4.51.0 (required for Qwen3 text_encoder in FLUX.2 Klein)."
        )
        run_pip_cmd(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                *c_args,
                "--upgrade-strategy",
                "only-if-needed",
                "transformers>=4.51.0",
            ],
            cwd=project_dir,
            secrets=secrets,
        )

    # Step (a): install project + [kaggle] extra (no rembg/onnxruntime, no kokoro, constrained)
    run_pip_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            *c_args,
            "--upgrade-strategy",
            "only-if-needed",
            "-e",
            ".[kaggle]",
        ],
        cwd=project_dir,
        secrets=secrets,
    )

    # Step (b1): install kokoro + misaki with --no-deps --ignore-requires-python
    # Avoids misaki[en] backtracking through spacy-curated-transformers -> spacy 4.0.0.dev3
    run_pip_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            *c_args,
            "--no-deps",
            "--ignore-requires-python",
            "kokoro>=0.9.4",
            "misaki>=0.9.4",
        ],
        cwd=project_dir,
        secrets=secrets,
    )

    # Step (b2): explicit runtime deps for kokoro + misaki excluding spacy-curated-transformers
    run_pip_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            *c_args,
            "--upgrade-strategy",
            "only-if-needed",
            "loguru",
            "addict",
            "regex",
            "num2words",
            "phonemizer-fork",
            "espeakng-loader",
            "huggingface-hub>=0.26.0",
            "soundfile>=0.12.1",
            "spacy>=3.7,<4",
        ],
        cwd=project_dir,
        secrets=secrets,
    )

    # Step (b3): download en_core_web_sm only if missing, keeping PIP_CONSTRAINT active
    if _has_spacy_en_core_web_sm():
        print("spaCy model 'en_core_web_sm' already installed.")
    else:
        print("Downloading spaCy model 'en_core_web_sm'...")
        spacy_env = os.environ.copy()
        if c_file is not None:
            spacy_env["PIP_CONSTRAINT"] = str(c_file)
        run_pip_cmd(
            [sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
            cwd=project_dir,
            env=spacy_env,
            secrets=secrets,
        )

    importlib.invalidate_caches()
    final_status = inspect_torch_and_transformers()
    print(
        "Installed dependency versions used -> "
        f"torch={final_status['torch_version']} (cuda={final_status['torch_cuda_version']}), "
        f"transformers={final_status['transformers_version']}, "
        f"spacy={final_status['spacy_version']}, "
        f"numpy={final_status['numpy_version']}"
    )
    return final_status


def _upgrade_diffusers_only(project_dir: Path | None, secrets: tuple[str, ...] = ()) -> str | None:
    """Upgrade only diffusers when installed version lacks Flux2KleinPipeline."""
    for mod_name in list(sys.modules):
        if mod_name == "diffusers" or mod_name.startswith("diffusers."):
            del sys.modules[mod_name]
    c_args, _c_file = _constraints_args(project_dir)
    run_pip_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            *c_args,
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


def run_kokoro_smoke_test(repo_id: str = TTS_MODEL_ID) -> dict[str, Any]:
    """Run a 1-sentence Kokoro TTS synthesis test (downloads only Kokoro-82M small weights)."""
    from kokoro import KPipeline

    pipe = KPipeline(lang_code="a", repo_id=repo_id)
    sample_count = 0
    chunk_count = 0
    for item in pipe("Hello Pipo, stars twinkle tonight.", voice="af_heart", speed=1.0):
        audio = getattr(item, "audio", None)
        if audio is None and isinstance(item, tuple) and len(item) >= 3:
            audio = item[2]
        if audio is not None:
            if hasattr(audio, "__len__"):
                sample_count += len(audio)
            else:
                sample_count += sum(1 for _ in audio)
            chunk_count += 1
    if sample_count <= 0:
        raise RuntimeError("Kokoro smoke synthesis produced 0 audio samples.")
    return {
        "chunks": chunk_count,
        "samples": sample_count,
        "duration_sec": round(sample_count / 24000.0, 3),
    }


def preflight_check(
    mode: str,
    *,
    project_dir: Path | None = None,
    use_mock: bool = False,
    check_rembg: bool | None = None,
    run_kokoro_smoke: bool | None = None,
    tts_model_id: str = TTS_MODEL_ID,
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Print GPU/package versions, verify imports, run check-mode smoke test, print PASS/FAIL."""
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
        "spacy",
        "numpy",
    )
    versions = {pkg: (_pkg_version(pkg) or "not installed") for pkg in tracked_pkgs}
    print("Package versions:")
    for pkg, ver in versions.items():
        print(f"  - {pkg}: {ver}")

    if use_mock:
        print("Preflight PASS (mock mode skipped heavy imports).")
        return {"python": py_ver, "gpus": gpu_info, "versions": versions, "passed": True}

    require_rembg = (
        check_rembg
        if check_rembg is not None
        else os.environ.get("KIDSTUBE_REQUIRE_REMBG", "").lower() in {"1", "true", "yes"}
    )
    should_smoke = run_kokoro_smoke if run_kokoro_smoke is not None else (mode == "check")

    summary_lines: list[str] = []
    failures: list[str] = []
    kokoro_imported = False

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

    def _check_step(label: str, fn: Any) -> bool:
        try:
            res = fn()
            detail = f" ({res})" if isinstance(res, str) and res else ""
            summary_lines.append(f"  [PASS] {label}{detail}")
            return True
        except Exception as exc:
            detail = _redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
            if label.startswith("diffusers") and diffusers_upgrade_error:
                detail = f"{detail} (upgrade failed: {diffusers_upgrade_error})"
            summary_lines.append(f"  [FAIL] {label}: {detail}")
            failures.append(f"  - {label}: {detail}")
            return False

    def _imp_kokoro() -> str:
        from kokoro import KPipeline  # noqa: F401

        return "KPipeline imported"

    def _imp_diffusers() -> str:
        from diffusers import Flux2KleinPipeline  # noqa: F401

        return "Flux2KleinPipeline imported"

    def _imp_transformers() -> str:
        import transformers  # noqa: F401
        from transformers import (  # noqa: F401
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Qwen3ForCausalLM,
        )

        return "transformers classes imported"

    def _imp_rembg() -> str:
        from rembg import new_session, remove  # noqa: F401

        return "rembg imported"

    kokoro_imported = _check_step("kokoro (KPipeline)", _imp_kokoro)
    _check_step("diffusers (Flux2KleinPipeline)", _imp_diffusers)
    _check_step(
        "transformers (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig)",
        _imp_transformers,
    )
    if require_rembg:
        _check_step("rembg (new_session, remove)", _imp_rembg)

    smoke_info: dict[str, Any] | None = None
    if should_smoke:
        if kokoro_imported:
            def _smoke() -> str:
                nonlocal smoke_info
                smoke_info = run_kokoro_smoke_test(repo_id=tts_model_id)
                return (
                    f"{smoke_info['samples']} samples, "
                    f"{smoke_info['duration_sec']}s audio"
                )

            _check_step("kokoro_smoke_test (1-sentence synthesis)", _smoke)
        else:
            msg = "Skipped because kokoro (KPipeline) failed import check"
            summary_lines.append(f"  [FAIL] kokoro_smoke_test (1-sentence synthesis): {msg}")
            failures.append(f"  - kokoro_smoke_test: {msg}")

    overall = "FAIL" if failures else "PASS"
    print("=== PREFLIGHT PASS/FAIL SUMMARY ===")
    for line in summary_lines:
        print(line)
    print(f"PREFLIGHT RESULT: {overall}")

    if failures:
        summary = "\n".join(failures)
        raise RuntimeError(
            f"Preflight FAILED ({len(failures)} check(s) failed):\n{summary}"
        )

    return {
        "python": py_ver,
        "gpus": gpu_info,
        "versions": versions,
        "kokoro_smoke": smoke_info,
        "passed": True,
    }


def get_model_download_patterns(label: str) -> tuple[list[str], list[str]]:
    """Return (allow_patterns, ignore_patterns) keeping only needed weights/configs."""
    if label == "image_flux2_klein_4b":
        # Diffusers Flux2KleinPipeline uses subdirs (skips duplicate root monolith safetensors)
        return (
            [
                "model_index.json",
                "scheduler/*",
                "text_encoder/*",
                "tokenizer/*",
                "transformer/*",
                "vae/*",
                "unet/*",
            ],
            list(COMMON_IGNORE_PATTERNS),
        )
    if label == "tts_kokoro":
        return (
            ["config.json", "*.pth", "voices/*.pt", "*.safetensors"],
            list(COMMON_IGNORE_PATTERNS),
        )
    return (
        [
            "*.safetensors",
            "*.safetensors.index.json",
            "config.json",
            "generation_config.json",
            "tokenizer*",
            "vocab.*",
            "merges.txt",
            "special_tokens_map.json",
            "added_tokens.json",
            "chat_template*",
        ],
        list(COMMON_IGNORE_PATTERNS),
    )


def _matches_hub_patterns(
    rel_path: str,
    allow_patterns: list[str] | None,
    ignore_patterns: list[str] | None,
) -> bool:
    if allow_patterns and not any(fnmatch.fnmatch(rel_path, pat) for pat in allow_patterns):
        return False
    if ignore_patterns and any(fnmatch.fnmatch(rel_path, pat) for pat in ignore_patterns):
        return False
    return True


def _extract_failing_filename(text: str) -> str:
    match = re.search(
        r"([A-Za-z0-9_./-]+\.(?:safetensors|pth|pt|json|txt|jinja|bin|model))",
        text,
    )
    return match.group(1) if match else "unknown"


def download_model_with_checks(
    *,
    label: str,
    repo_id: str,
    target_path: Path,
    cache_dir: Path,
    token: str | None = None,
    max_attempts: int = DOWNLOAD_MAX_ATTEMPTS,
    backoff_base_sec: float = DOWNLOAD_RETRY_BACKOFF_BASE_SEC,
    sleep_fn: Any = time.sleep,
) -> Path:
    """Inspect repo file sizes & free space (>=1.3x), then download with classic HTTP & retries."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HOME"] = str(cache_dir.parent)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_dir)

    from huggingface_hub import HfApi, snapshot_download

    allow_patterns, ignore_patterns = get_model_download_patterns(label)
    target_path.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=token)
    info = api.model_info(repo_id, files_metadata=True)
    siblings = getattr(info, "siblings", None) or []
    selected: list[tuple[str, int]] = []
    for sib in siblings:
        rpath = str(getattr(sib, "rfilename", "") or "")
        if rpath and _matches_hub_patterns(rpath, allow_patterns, ignore_patterns):
            selected.append((rpath, int(getattr(sib, "size", 0) or 0)))

    total_bytes = sum(sz for _p, sz in selected)
    total_gb = total_bytes / 1e9
    total_gib = total_bytes / (1024**3)
    disk = shutil.disk_usage(target_path)
    free_gb = disk.free / 1e9
    free_gib = disk.free / (1024**3)

    print(f"=== HF DOWNLOAD PLAN: {label} ({repo_id}) ===")
    print(f"Target dir: {target_path} | HF cache: {cache_dir} | HF_HUB_DISABLE_XET=1")
    print(f"Files to fetch ({len(selected)}, total {total_gb:.2f} GB / {total_gib:.2f} GiB):")
    for rpath, sz in sorted(selected):
        print(f"  - {rpath} ({sz / (1024**2):.2f} MiB)")
    print(
        f"Free disk space at {target_path}: {free_gb:.2f} GB ({free_gib:.2f} GiB) free / "
        f"{disk.total / 1e9:.2f} GB total"
    )

    required_bytes = int(total_bytes * DISK_SAFETY_MULTIPLIER)
    if required_bytes > 0 and disk.free < required_bytes:
        raise RuntimeError(
            f"Insufficient free disk space at '{target_path}' for '{repo_id}': "
            f"need >= {required_bytes / 1e9:.2f} GB (1.3x of {total_gb:.2f} GB), "
            f"but only {free_gb:.2f} GB free."
        )

    secrets = (token,) if token else ()
    last_tb = ""
    last_file = "unknown"
    for attempt in range(1, max_attempts + 1):
        try:
            print(
                f"Downloading '{repo_id}' (attempt {attempt}/{max_attempts}, "
                "classic downloader)..."
            )
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(target_path),
                cache_dir=str(cache_dir),
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
                token=token,
            )
            print(f"Download complete: {repo_id} -> {target_path}")
            return target_path
        except Exception as exc:
            raw_tb = traceback.format_exc()
            last_tb = _redact_secrets(f"{raw_tb}\n{exc}", secrets)
            last_file = _extract_failing_filename(last_tb)
            if attempt < max_attempts:
                wait_sec = backoff_base_sec * (2 ** (attempt - 1))
                print(
                    f"Download attempt {attempt}/{max_attempts} failed for '{repo_id}' "
                    f"(file={last_file}): {_redact_secrets(str(exc), secrets)}. "
                    f"Retrying in {wait_sec:.0f}s (downloads resume)..."
                )
                sleep_fn(wait_sec)

    final_disk = shutil.disk_usage(target_path)
    tail = "\n".join(last_tb.splitlines()[-PIP_FAILURE_TAIL_LINES:])
    disk_msg = (
        f"total={final_disk.total / 1e9:.2f} GB, "
        f"used={final_disk.used / 1e9:.2f} GB, "
        f"free={final_disk.free / 1e9:.2f} GB"
    )
    err_summary = (
        f"Model download FAILED after {max_attempts} attempts:\n"
        f"  repo_id: {repo_id}\n"
        f"  file: {last_file}\n"
        f"  target_dir: {target_path}\n"
        f"  disk_usage: {disk_msg}\n"
        f"--- Last {PIP_FAILURE_TAIL_LINES} lines ---\n{tail}"
    )
    print(err_summary)
    raise RuntimeError(err_summary)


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
setup_sec = round(time.perf_counter() - _RUN_T0, 2)
print(f"TIMING setup_sec={setup_sec:.2f}", flush=True)

# %% [markdown]
# ## 2b. Preflight Check (GPU, Versions, & Imports Before Downloading Models)

# %%
preflight_check(
    mode=MODE,
    project_dir=PROJECT_DIR,
    use_mock=USE_MOCK_PROVIDERS,
    run_kokoro_smoke=(MODE == "check"),
    tts_model_id=TTS_MODEL_ID,
)

# %% [markdown]
# ## 3. Download required models to `/kaggle/temp` (or `/tmp`), never `/kaggle/working`

# %%
MODELS_DIR.mkdir(parents=True, exist_ok=True)
HF_HOME_DIR.mkdir(parents=True, exist_ok=True)
hf_token = get_optional_hf_token()
all_model_targets = {
    "llm_4bit": LLM_MODEL_ID,
    "tts_kokoro": TTS_MODEL_ID,
    "image_flux2_klein_4b": IMAGE_MODEL_ID,
}

env = os.environ.copy()
env["KIDSTUBE_MODELS_DIR"] = str(MODELS_DIR)
env["HF_HOME"] = str(HF_HOME_DIR)
env["HUGGINGFACE_HUB_CACHE"] = str(HF_HOME_DIR / "hub")
env["HF_HUB_DISABLE_XET"] = "1"
if hf_token:
    env["HF_TOKEN"] = hf_token

base_cli = [sys.executable, "-m", "app.cli"]
if not USE_MOCK_PROVIDERS:
    base_cli.extend(["--settings", "config/settings.kaggle.yaml"])

download_timings_sec: dict[str, float] = {}
voice_check_sec = 0.0
batch_sec = 0.0

if MODE == "check":
    print("MODE=check: skipping large LLM / FLUX model downloads (downloading Kokoro-82M only).")
    if not USE_MOCK_PROVIDERS:
        t_dl = time.perf_counter()
        download_model_with_checks(
            label="tts_kokoro",
            repo_id=TTS_MODEL_ID,
            target_path=MODELS_DIR / "tts_kokoro",
            cache_dir=HF_HOME_DIR / "hub",
            token=hf_token,
        )
        download_timings_sec["tts_kokoro"] = round(time.perf_counter() - t_dl, 2)
elif not USE_MOCK_PROVIDERS:
    selected_keys = (
        ["image_flux2_klein_4b"] if MODE == "assets" else ["tts_kokoro", "llm_4bit"]
    )
    hf_cache_dir = HF_HOME_DIR / "hub"
    for label in selected_keys:
        repo_id = all_model_targets[label]
        t_dl = time.perf_counter()
        download_model_with_checks(
            label=label,
            repo_id=repo_id,
            target_path=MODELS_DIR / label,
            cache_dir=hf_cache_dir,
            token=hf_token,
        )
        download_timings_sec[label] = round(time.perf_counter() - t_dl, 2)
        # Run real-Kokoro per-character voice test as soon as Kokoro finishes in MODE=batch;
        # abort early before downloading/running the batch if any character voice is silent.
        if MODE == "batch" and label == "tts_kokoro":
            t_vc = time.perf_counter()
            voice_check_dir = BATCH_OUT_DIR / "audio_debug" / "voice_check"
            voice_check_dir.mkdir(parents=True, exist_ok=True)
            print("=== REAL KOKORO CHARACTER VOICE CHECK ===")
            run_cmd(
                [*base_cli, "voice-check", "--out", str(voice_check_dir)],
                cwd=PROJECT_DIR,
                env=env,
            )
            voice_lab_dir = BATCH_OUT_DIR / "audio_debug" / "voice_lab"
            run_cmd(
                [*base_cli, "voice-lab", "--out", str(voice_lab_dir)],
                cwd=PROJECT_DIR,
                env=env,
            )
            voice_check_sec = round(time.perf_counter() - t_vc, 2)
            print(f"TIMING voice_check_sec={voice_check_sec:.2f}", flush=True)

if download_timings_sec:
    print(f"TIMING model_downloads_sec={json.dumps(download_timings_sec)}", flush=True)

# %% [markdown]
# ## 4. Execute `MODE=check`, `MODE=assets`, or `MODE=batch` (outputs only in `/kaggle/working`)

# %%
if MODE == "check":
    if USE_MOCK_PROVIDERS:
        active_out: Path | None = None
        print("MODE=check complete (mock mode skipped Kokoro voice WAV generation).")
    else:
        t_vc = time.perf_counter()
        CHECK_OUT_DIR.mkdir(parents=True, exist_ok=True)
        check_cmd = [*base_cli, "voice-check", "--out", str(CHECK_OUT_DIR)]
        run_cmd(check_cmd, cwd=PROJECT_DIR, env=env)
        run_cmd(
            [*base_cli, "voice-lab", "--out", str(CHECK_OUT_DIR / "voice_lab")],
            cwd=PROJECT_DIR,
            env=env,
        )
        voice_check_sec = round(time.perf_counter() - t_vc, 2)
        active_out = CHECK_OUT_DIR
elif MODE == "assets":
    t_b = time.perf_counter()
    ASSETS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    assets_cmd = [*base_cli, "build-assets", "--only-missing", "--out", str(ASSETS_OUT_DIR)]
    run_cmd(assets_cmd, cwd=PROJECT_DIR, env=env)
    batch_sec = round(time.perf_counter() - t_b, 2)
    active_out = ASSETS_OUT_DIR
else:
    t_b = time.perf_counter()
    BATCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    batch_cmd = [*base_cli, "batch", "--n", str(BATCH_N), "--out", str(BATCH_OUT_DIR)]
    run_cmd(batch_cmd, cwd=PROJECT_DIR, env=env)
    batch_sec = round(time.perf_counter() - t_b, 2)
    active_out = BATCH_OUT_DIR

# %%
total_elapsed_sec = round(time.perf_counter() - _RUN_T0, 2)
print(
    f"=== KAGGLE TIMING SUMMARY === setup_sec={setup_sec:.2f} | "
    f"downloads_sec={json.dumps(download_timings_sec)} | "
    f"voice_check_sec={voice_check_sec:.2f} | run_sec={batch_sec:.2f} | "
    f"total_sec={total_elapsed_sec:.2f}",
    flush=True,
)
if active_out is not None:
    print(f"\nGenerated outputs in {active_out}:")
    for path in sorted(active_out.rglob("*")):
        if path.is_file():
            size_kb = path.stat().st_size / 1024.0
            print(f" - {path.relative_to(active_out)} ({size_kb:.1f} KB)")
