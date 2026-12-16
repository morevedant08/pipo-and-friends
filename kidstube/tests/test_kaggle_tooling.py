"""Tests for Kaggle CLI auth update, push/status commands, [tools] extra, and private clone."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from PIL import Image
from sqlalchemy.orm import Session

from app.cli import main as cli_main
from app.core.config import PACKAGE_ROOT, ConfigBundle, EnvSettings, load_config
from app.publish.kaggle_fetch import (
    SubprocessKaggleClient,
    fetch_kaggle_batch,
    get_kaggle_kernel_status,
    import_batch_directory,
    push_kaggle_notebook,
)
from app.schemas.pipeline import AssetManifest, AssetRecord, BatchVideoMetadata, SceneLine


def _make_kaggle_config(
    tmp_path: Path,
    *,
    username: str = "vedantdemo",
    kernel_slug: str = "pipo-friends-batch",
) -> tuple[ConfigBundle, Path]:
    root = tmp_path / "repo_kidstube"
    (root / "kaggle").mkdir(parents=True)
    shutil.copy2(
        PACKAGE_ROOT / "kaggle" / "pipo_friends_batch.ipynb",
        root / "kaggle" / "pipo_friends_batch.ipynb",
    )
    shutil.copy2(
        PACKAGE_ROOT / "kaggle" / "run_batch_kaggle.py",
        root / "kaggle" / "run_batch_kaggle.py",
    )
    env = EnvSettings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        kaggle_username=username,
        kaggle_kernel_slug=kernel_slug,
    )
    base_cfg = load_config(root_dir=PACKAGE_ROOT, env_settings=env)
    return replace(base_cfg, root_dir=root), root


def test_pyproject_tools_extra_and_env_without_kaggle_key(tmp_path: Path) -> None:
    pyproject = tomllib.loads((PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    tools_deps = pyproject["project"]["optional-dependencies"]["tools"]
    assert any(dep.startswith("kaggle") for dep in tools_deps)
    assert any(dep.startswith("six") for dep in tools_deps)

    assert not hasattr(EnvSettings(_env_file=None), "kaggle_key")  # type: ignore[call-arg]
    env_example = (PACKAGE_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "KAGGLE_KEY=" not in env_example
    assert "access_token" in env_example
    assert "KGAT_" in env_example
    assert "KAGGLE_USERNAME=" in env_example
    assert "KAGGLE_KERNEL_SLUG=" in env_example


def test_subprocess_client_relies_on_native_auth_and_redacts_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[dict[str, Any]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append({"cmd": cmd, "env": kwargs.get("env", {})})
        return subprocess.CompletedProcess(cmd, 0, stdout="complete\n", stderr="")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/local/bin/kaggle")
    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_secret_should_never_leak")

    cfg, _root = _make_kaggle_config(tmp_path)
    cfg.env.kaggle_username = "vedantdemo"
    out_status = get_kaggle_kernel_status(cfg)
    assert out_status.kernel_slug == "vedantdemo/pipo-friends-batch"
    assert out_status.status_output == "complete"
    assert seen[0]["cmd"] == [
        "/usr/local/bin/kaggle",
        "kernels",
        "status",
        "vedantdemo/pipo-friends-batch",
    ]
    assert seen[0]["env"]["KAGGLE_USERNAME"] == "vedantdemo"
    assert "KAGGLE_KEY" not in seen[0]["env"]

    # Unauthenticated CLI failure gives clear guidance and never leaks KGAT_ token
    def _unauth_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr=(
                "401 Unauthorized for token KGAT_secret_should_never_leak; "
                "see ~/.kaggle/access_token"
            ),
        )

    monkeypatch.setattr(subprocess, "run", _unauth_run)
    with pytest.raises(RuntimeError) as exc:
        SubprocessKaggleClient(username="vedantdemo").kernel_status("vedantdemo/pipo-friends-batch")
    msg = str(exc.value)
    assert "authentication failed" in msg.lower()
    assert "~/.kaggle/access_token" in msg
    assert "KGAT_secret_should_never_leak" not in msg

    # Non-auth failure also redacts any token in output
    def _other_fail(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            2,
            stdout="",
            stderr="Server error while using token KGAT_secret_should_never_leak",
        )

    monkeypatch.setattr(subprocess, "run", _other_fail)
    with pytest.raises(RuntimeError) as exc2:
        SubprocessKaggleClient().push_kernel(tmp_path)
    assert "KGAT_secret_should_never_leak" not in str(exc2.value)
    assert "***REDACTED***" in str(exc2.value)


def test_missing_kaggle_cli_errors_clearly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    cfg, _root = _make_kaggle_config(tmp_path)

    with pytest.raises(RuntimeError, match=r"kaggle.*PATH"):
        push_kaggle_notebook(config=cfg, mode="assets")
    with pytest.raises(RuntimeError, match=r"kaggle.*PATH"):
        get_kaggle_kernel_status(config=cfg)


def test_kaggle_push_generates_metadata_and_temp_notebook_leaving_repo_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, root = _make_kaggle_config(
        tmp_path, username="vedantdemo", kernel_slug="pipo-friends-batch"
    )
    repo_nb = root / "kaggle" / "pipo_friends_batch.ipynb"
    original_nb_bytes = repo_nb.read_bytes()

    captured_pushes: list[dict[str, Any]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["kernels", "push"]:
            push_dir = Path(cmd[4])
            meta_text = (push_dir / "kernel-metadata.json").read_text(encoding="utf-8")
            pushed_nb_text = (push_dir / "pipo_friends_batch.ipynb").read_text(encoding="utf-8")
            captured_pushes.append(
                {
                    "cmd": cmd,
                    "push_dir": push_dir,
                    "meta": json.loads(meta_text),
                    "nb": json.loads(pushed_nb_text),
                }
            )
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Kernel version 1 pushed\n", stderr=""
            )
        if cmd[1:3] == ["kernels", "status"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout='{"status": "running"}\n', stderr=""
            )
        raise AssertionError(f"Unexpected cmd: {cmd}")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/local/bin/kaggle")
    monkeypatch.setattr(subprocess, "run", _fake_run)

    # 1. Push assets mode
    assets_summary = push_kaggle_notebook(config=cfg, mode="assets")
    assert assets_summary.kernel_slug == "vedantdemo/pipo-friends-batch"
    assert assets_summary.mode == "assets"
    assert repo_nb.read_bytes() == original_nb_bytes  # Repo notebook MUST remain unchanged!

    repo_meta_path = root / "kaggle" / "kernel-metadata.json"
    assert repo_meta_path.exists()
    meta = json.loads(repo_meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "vedantdemo/pipo-friends-batch"
    assert meta["code_file"] == "pipo_friends_batch.ipynb"
    assert meta["language"] == "python"
    assert meta["kernel_type"] == "notebook"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True

    pushed_src = "".join(captured_pushes[0]["nb"]["cells"][1]["source"])
    assert 'MODE = "assets"' in pushed_src
    assert not captured_pushes[0]["push_dir"].exists()  # Temp dir cleaned up automatically

    # 2. Push batch mode with N=9
    batch_summary = push_kaggle_notebook(config=cfg, mode="batch", batch_n=9)
    assert batch_summary.mode == "batch"
    assert batch_summary.batch_n == 9
    assert repo_nb.read_bytes() == original_nb_bytes

    pushed_batch_src = "".join(captured_pushes[1]["nb"]["cells"][1]["source"])
    assert 'MODE = "batch"' in pushed_batch_src
    assert "BATCH_N = 9" in pushed_batch_src

    # 3. CLI entrypoints `kidstube kaggle push` and `kidstube kaggle status`
    monkeypatch.setattr(
        "app.cli.load_config",
        lambda settings_file=None: cfg,
    )
    assert cli_main(["kaggle", "push", "--mode", "batch", "--n", "3"]) == 0
    assert "BATCH_N = 3" in "".join(captured_pushes[2]["nb"]["cells"][1]["source"])
    assert cli_main(["kaggle", "status"]) == 0


def test_fetch_uses_subprocess_without_kaggle_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db.session import init_db

    cfg, _root = _make_kaggle_config(tmp_path)
    engine = create_engine(cfg.env.database_url)
    init_db(engine)
    SessionLocal = sessionmaker(bind=engine)

    seen_cmds: list[list[str]] = []

    def _fake_fetch_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        assert "KAGGLE_KEY" not in kwargs.get("env", {})
        return subprocess.CompletedProcess(cmd, 0, stdout="Downloaded\n", stderr="")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/local/bin/kaggle")
    monkeypatch.setattr(subprocess, "run", _fake_fetch_run)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    with SessionLocal() as session:
        summary = fetch_kaggle_batch(config=cfg, session=session, out_dir=tmp_path / "fetched")
    assert summary.source == "kaggle:vedantdemo/pipo-friends-batch"
    assert seen_cmds[0][:4] == [
        "/usr/local/bin/kaggle",
        "kernels",
        "output",
        "vedantdemo/pipo-friends-batch",
    ]
    engine.dispose()


def _load_notebook_sync_helper(source_path: Path) -> dict[str, Any]:
    """Compile and execute only the helper definitions cell from `run_batch_kaggle.py`."""
    script_text = source_path.read_text(encoding="utf-8")
    prefix = script_text.split("# ## 1.", 1)[0]
    ns: dict[str, Any] = {}
    exec(compile(prefix, str(source_path), "exec"), ns)
    return ns


def test_notebook_private_repo_clone_uses_secret_and_cleans_remote(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Verify pipo_friends_batch.ipynb code cells parse cleanly and match sync helpers
    nb = json.loads(
        (PACKAGE_ROOT / "kaggle" / "pipo_friends_batch.ipynb").read_text(encoding="utf-8")
    )
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "pipo_friends_batch.ipynb", "exec")

    ns = _load_notebook_sync_helper(PACKAGE_ROOT / "kaggle" / "run_batch_kaggle.py")
    sync_git_repo = ns["sync_git_repo"]
    public_url = "https://github.com/morevedant08/pipo-and-friends.git"
    secret_token = "ghp_super_secret_private_clone_token_123"

    # Case 1: GITHUB_TOKEN present -> authenticated clone, then stripped remote URL
    fake_kaggle_secrets = ModuleType("kaggle_secrets")

    class _FakeUserSecretsClient:
        def get_secret(self, label: str) -> str:
            if label == "GITHUB_TOKEN":
                return secret_token
            raise KeyError(label)

    fake_kaggle_secrets.UserSecretsClient = _FakeUserSecretsClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake_kaggle_secrets)

    git_calls: list[dict[str, Any]] = []
    repo_dir = tmp_path / "cloned_repo"

    def _fake_git_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        git_calls.append({"cmd": cmd, "cwd": kwargs.get("cwd"), "env": kwargs.get("env", {})})
        if cmd[:2] == ["git", "clone"]:
            (Path(cmd[-1]) / ".git").mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_git_run)
    sync_git_repo(public_url, "main", repo_dir)

    assert len(git_calls) == 2
    assert secret_token in git_calls[0]["cmd"][6]
    assert "x-access-token:" in git_calls[0]["cmd"][6]
    # Immediately strips token back to public URL after clone
    assert git_calls[1]["cmd"] == ["git", "remote", "set-url", "origin", public_url]
    assert "GITHUB_TOKEN" not in git_calls[0]["env"]

    captured = capsys.readouterr()
    assert secret_token not in captured.out
    assert secret_token not in captured.err

    # Case 2: No GITHUB_TOKEN secret -> clones public URL directly, never sets credentials
    git_calls.clear()
    monkeypatch.delitem(sys.modules, "kaggle_secrets", raising=False)
    public_repo_dir = tmp_path / "public_repo"
    sync_git_repo(public_url, "main", public_repo_dir)
    assert len(git_calls) == 1
    assert git_calls[0]["cmd"][6] == public_url
    assert all("set-url" not in c["cmd"] for c in git_calls)

    # Case 3: Failed private clone redacts token in exception and logs
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake_kaggle_secrets)

    def _fail_git_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            128,
            stdout="",
            stderr=f"fatal: Authentication failed for 'https://x-access-token:{secret_token}@github.com/x/y.git'",
        )

    monkeypatch.setattr(subprocess, "run", _fail_git_run)
    with pytest.raises(RuntimeError) as clone_exc:
        sync_git_repo(public_url, "main", tmp_path / "failed_repo")
    assert secret_token not in str(clone_exc.value)
    assert "***" in str(clone_exc.value)
    fail_cap = capsys.readouterr()
    assert secret_token not in fail_cap.out
    assert secret_token not in fail_cap.err


def test_pyproject_excludes_kokoro_and_rembg_from_kaggle_and_has_constraints() -> None:
    pyproject = tomllib.loads((PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    opt = pyproject["project"]["optional-dependencies"]
    kaggle_deps = opt["kaggle"]
    assert not any(dep.lower().startswith("kokoro") for dep in kaggle_deps)
    assert not any(dep.lower().startswith("rembg") for dep in kaggle_deps)
    assert not any(dep.lower().startswith("onnxruntime") for dep in kaggle_deps)
    assert any(dep.lower().startswith("diffusers") for dep in kaggle_deps)
    assert any(dep.lower().startswith("soundfile") for dep in kaggle_deps)

    cutout_deps = opt["cutout"]
    assert any(dep.lower().startswith("rembg") for dep in cutout_deps)
    assert any(dep.lower().startswith("onnxruntime") for dep in cutout_deps)

    constraints = (PACKAGE_ROOT / "kaggle" / "constraints.txt").read_text(encoding="utf-8")
    assert "numpy<2.4" in constraints
    assert "spacy>=3.7,<4" in constraints

    readme = (PACKAGE_ROOT / "README.md").read_text(encoding="utf-8")
    assert "[kokoro]" in readme
    assert "3.13" in readme
    assert "--no-deps" in readme
    assert "--ignore-requires-python" in readme
    assert "constraints.txt" in readme
    assert "[cutout]" in readme


def test_kaggle_two_step_install_constraints_no_pre_and_spacy_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ns = _load_notebook_sync_helper(PACKAGE_ROOT / "kaggle" / "run_batch_kaggle.py")
    install_deps = ns["install_kaggle_dependencies"]

    # Provide a local copy of kaggle/constraints.txt under tmp_path
    (tmp_path / "kaggle").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        PACKAGE_ROOT / "kaggle" / "constraints.txt",
        tmp_path / "kaggle" / "constraints.txt",
    )

    fake_torch = ModuleType("torch")
    fake_torch.__version__ = "2.6.0+cu124"  # type: ignore[attr-defined]
    fake_torch.version = ModuleType("torch.version")  # type: ignore[attr-defined]
    fake_torch.version.cuda = "12.4"  # type: ignore[attr-defined]
    fake_cuda = ModuleType("torch.cuda")
    fake_cuda.is_available = lambda: True  # type: ignore[attr-defined]
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]

    fake_trf = ModuleType("transformers")
    fake_trf.__version__ = "4.56.1"  # type: ignore[attr-defined]

    spacy_model_installed = False
    fake_spacy = ModuleType("spacy")
    fake_spacy.__version__ = "3.8.2"  # type: ignore[attr-defined]
    fake_spacy.util = type(  # type: ignore[attr-defined]
        "_Util", (), {"is_package": staticmethod(lambda _name: spacy_model_installed)}
    )()

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_trf)
    monkeypatch.setitem(sys.modules, "spacy", fake_spacy)

    fake_vers = {
        "torch": "2.6.0+cu124",
        "transformers": "4.56.1",
        "spacy": "3.8.2",
        "numpy": "2.1.3",
    }
    import importlib.metadata as importlib_meta

    real_meta_version = importlib_meta.version
    monkeypatch.setattr(
        importlib_meta,
        "version",
        lambda name: fake_vers[name] if name in fake_vers else real_meta_version(name),
    )

    seen_calls: list[dict[str, Any]] = []

    def _ok_pip(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_calls.append({"cmd": cmd, "env": kwargs.get("env") or {}})
        return subprocess.CompletedProcess(
            cmd, 0, stdout="Successfully processed deps\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", _ok_pip)
    status = install_deps(tmp_path)
    assert status["torch_ok"] is True
    assert status["transformers_ok"] is True

    # Step (a) .[kaggle] + Step (b1) no-deps kokoro/misaki + (b2) explicit deps + (b3) spacy dl
    assert len(seen_calls) == 4
    cpath = str(tmp_path / "kaggle" / "constraints.txt")
    for call in seen_calls:
        joined = " ".join(call["cmd"])
        assert "-q" not in call["cmd"]
        assert "--pre" not in call["cmd"]
        assert "spacy-curated-transformers" not in joined
        assert "misaki[en]" not in joined

    assert "-c" in seen_calls[0]["cmd"] and cpath in seen_calls[0]["cmd"]
    assert seen_calls[0]["cmd"][-2:] == ["-e", ".[kaggle]"]

    assert "--no-deps" in seen_calls[1]["cmd"]
    assert "--ignore-requires-python" in seen_calls[1]["cmd"]
    assert "kokoro>=0.9.4" in seen_calls[1]["cmd"]
    assert "misaki>=0.9.4" in seen_calls[1]["cmd"]
    assert cpath in seen_calls[1]["cmd"]

    for dep in (
        "loguru",
        "addict",
        "regex",
        "num2words",
        "phonemizer-fork",
        "espeakng-loader",
        "huggingface-hub>=0.26.0",
        "soundfile>=0.12.1",
        "spacy>=3.7,<4",
    ):
        assert dep in seen_calls[2]["cmd"]
    assert cpath in seen_calls[2]["cmd"]

    assert seen_calls[3]["cmd"][-4:] == ["-m", "spacy", "download", "en_core_web_sm"]
    assert seen_calls[3]["env"]["PIP_CONSTRAINT"] == cpath

    # If en_core_web_sm is already installed, skip spacy download step
    seen_calls.clear()
    spacy_model_installed = True
    install_deps(tmp_path)
    assert len(seen_calls) == 3

    out_text = capsys.readouterr().out
    assert "Keeping preinstalled CUDA torch 2.6.0+cu124" in out_text
    assert "Keeping preinstalled transformers 4.56.1" in out_text

    # Failure shows LAST 40 lines and redacts tokens
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_install_tok")
    noisy_lines = [f"pip_log_line_{i}" for i in range(1, 59)]
    noisy_lines.append("error with hf_super_secret_install_tok and KGAT_bad_tok")
    noisy_lines.append("pip_log_line_60")

    def _fail_pip(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="\n".join(noisy_lines), stderr=None)

    monkeypatch.setattr(subprocess, "run", _fail_pip)
    with pytest.raises(RuntimeError) as fail_exc:
        install_deps(tmp_path)
    err_msg = str(fail_exc.value)
    assert "Last 40 lines of pip output" in err_msg
    assert "pip_log_line_60" in err_msg
    assert "pip_log_line_21" in err_msg
    assert "pip_log_line_20\n" not in err_msg
    assert "hf_super_secret_install_tok" not in err_msg
    assert "KGAT_bad_tok" not in err_msg


def test_lazy_cutout_extra_only_installs_when_colour_key_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    from PIL import Image, ImageDraw

    from app.visuals.cutout import cutout_character_rgba

    # Clean solid-background image passes colour_key -> never installs [cutout]
    clean_img = Image.new("RGB", (200, 200), (255, 255, 255))
    draw = ImageDraw.Draw(clean_img)
    draw.ellipse([(40, 40), (160, 160)], fill=(255, 183, 3))

    pip_calls: list[list[str]] = []

    def _fail_if_pip_called(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        pip_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fail_if_pip_called)
    _rgba_ok, method_ok = cutout_character_rgba(clean_img, max_dim=200)
    assert method_ok == "colour_key"
    assert pip_calls == []

    # Busy background image fails colour_key -> triggers lazy [cutout] install when rembg missing
    busy_img = Image.new("RGB", (180, 180), (255, 255, 255))
    bdraw = ImageDraw.Draw(busy_img)
    for x in range(0, 180, 16):
        bdraw.rectangle([(x, 0), (x + 8, 180)], fill=(30, 170, 80))

    monkeypatch.delitem(sys.modules, "rembg", raising=False)
    real_import = builtins.__import__
    rembg_installed = False

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "rembg" and not rembg_installed:
            raise ImportError("rembg not installed yet")
        return real_import(name, *args, **kwargs)

    def _fake_install_cutout(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal rembg_installed
        pip_calls.append(cmd)
        fake_rembg = ModuleType("rembg")
        fake_rembg.new_session = lambda model: f"session:{model}"  # type: ignore[attr-defined]

        def _remove(img: Image.Image, session: Any = None) -> Image.Image:
            out = Image.new("RGBA", img.size, (0, 0, 0, 0))
            d = ImageDraw.Draw(out)
            d.ellipse([(40, 40), (140, 140)], fill=(255, 100, 0, 255))
            return out

        fake_rembg.remove = _remove  # type: ignore[attr-defined]
        sys.modules["rembg"] = fake_rembg
        rembg_installed = True
        return subprocess.CompletedProcess(cmd, 0, stdout="Installed rembg\n", stderr="")

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    monkeypatch.setattr(subprocess, "run", _fake_install_cutout)
    rgba_fb, method_fb = cutout_character_rgba(busy_img, max_dim=180)
    assert method_fb == "rembg_u2net"
    assert len(pip_calls) == 1
    assert any("[cutout]" in part for part in pip_calls[0])
    assert any("constraints.txt" in part for part in pip_calls[0])
    assert rgba_fb.mode == "RGBA"


def test_mode_check_push_and_preflight_kokoro_smoke_without_large_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import builtins
    import importlib.metadata as importlib_meta

    # 1. `kidstube kaggle push --mode check` pushes MODE="check" temp copy cleanly
    cfg, root = _make_kaggle_config(tmp_path)
    captured_nb_src: list[str] = []

    def _fake_cli_push(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["kernels", "push"]:
            nb_json = json.loads(
                (Path(cmd[4]) / "pipo_friends_batch.ipynb").read_text(encoding="utf-8")
            )
            captured_nb_src.append("".join(nb_json["cells"][1]["source"]))
            return subprocess.CompletedProcess(cmd, 0, stdout="Pushed check run\n", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/local/bin/kaggle")
    monkeypatch.setattr(subprocess, "run", _fake_cli_push)
    monkeypatch.setattr("app.cli.load_config", lambda settings_file=None: cfg)
    assert cli_main(["kaggle", "push", "--mode", "check"]) == 0
    assert 'MODE = "check"' in captured_nb_src[0]

    # 2. Check MODE="check" section guard never downloads LLM or FLUX models
    script_text = (PACKAGE_ROOT / "kaggle" / "run_batch_kaggle.py").read_text(encoding="utf-8")
    sec3_block = script_text.split("# ## 3.", 1)[1].split("# ## 4.", 1)[0]
    assert 'if MODE == "check":' in sec3_block

    # 3. Preflight upgrades old diffusers, runs 1-sentence Kokoro smoke test, prints PASS summary
    ns = _load_notebook_sync_helper(PACKAGE_ROOT / "kaggle" / "run_batch_kaggle.py")
    preflight = ns["preflight_check"]

    fake_torch = ModuleType("torch")
    fake_torch.__version__ = "2.6.0+cu124"  # type: ignore[attr-defined]
    fake_torch.version = ModuleType("torch.version")  # type: ignore[attr-defined]
    fake_torch.version.cuda = "12.4"  # type: ignore[attr-defined]
    fake_cuda = ModuleType("torch.cuda")
    fake_cuda.is_available = lambda: True  # type: ignore[attr-defined]
    fake_cuda.device_count = lambda: 1  # type: ignore[attr-defined]
    fake_cuda.get_device_name = lambda _idx: "Tesla T4"  # type: ignore[attr-defined]
    fake_cuda.get_device_properties = lambda _idx: type(  # type: ignore[attr-defined]
        "_Props", (), {"total_memory": 15 * (1024**3)}
    )()
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    smoke_calls: list[tuple[str, str, str, float]] = []

    class _FakeKPipeline:
        def __init__(self, lang_code: str = "a", repo_id: str = "") -> None:
            self._lang = lang_code
            self._repo = repo_id

        def __call__(self, text: str, voice: str = "af_heart", speed: float = 1.0):
            smoke_calls.append((self._repo, text, voice, speed))
            yield type("_Res", (), {"audio": [0.1] * 2400})()

    fake_kokoro = ModuleType("kokoro")
    fake_kokoro.KPipeline = _FakeKPipeline  # type: ignore[attr-defined]
    fake_trf = ModuleType("transformers")
    fake_trf.AutoModelForCausalLM = object  # type: ignore[attr-defined]
    fake_trf.AutoTokenizer = object  # type: ignore[attr-defined]
    fake_trf.BitsAndBytesConfig = object  # type: ignore[attr-defined]
    fake_trf.Qwen3ForCausalLM = object  # type: ignore[attr-defined]
    old_diffusers = ModuleType("diffusers")  # Missing Flux2KleinPipeline -> upgraded

    monkeypatch.setitem(sys.modules, "kokoro", fake_kokoro)
    monkeypatch.setitem(sys.modules, "transformers", fake_trf)
    monkeypatch.setitem(sys.modules, "diffusers", old_diffusers)

    fake_vers = {
        "torch": "2.6.0+cu124",
        "transformers": "4.56.1",
        "diffusers": "0.33.0",
        "accelerate": "1.2.0",
        "bitsandbytes": "0.45.0",
        "kokoro": "0.9.4",
        "misaki": "0.9.4",
        "spacy": "3.8.2",
        "numpy": "2.1.3",
    }
    monkeypatch.setattr(
        importlib_meta,
        "version",
        lambda name: fake_vers[name]
        if name in fake_vers
        else (_ for _ in ()).throw(importlib_meta.PackageNotFoundError(name)),
    )

    upgrade_cmds: list[list[str]] = []

    def _fake_upgrade_diffusers(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        upgrade_cmds.append(cmd)
        new_diffusers = ModuleType("diffusers")
        new_diffusers.Flux2KleinPipeline = object  # type: ignore[attr-defined]
        sys.modules["diffusers"] = new_diffusers
        fake_vers["diffusers"] = "0.43.0"
        return subprocess.CompletedProcess(cmd, 0, stdout="Upgraded diffusers-0.43.0", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_upgrade_diffusers)

    info = preflight(mode="check", project_dir=tmp_path)
    assert info["passed"] is True
    assert info["kokoro_smoke"]["samples"] == 2400
    assert len(smoke_calls) == 1
    assert len(upgrade_cmds) == 1
    assert upgrade_cmds[0][-3:] == ["--upgrade-strategy", "only-if-needed", "diffusers"]
    assert info["versions"]["diffusers"] == "0.43.0"

    out_text = capsys.readouterr().out
    assert "Tesla T4" in out_text
    assert "15.00 GiB" in out_text
    assert "PREFLIGHT RESULT: PASS" in out_text
    assert "[PASS] kokoro_smoke_test" in out_text
    for pkg in (
        "torch",
        "transformers",
        "diffusers",
        "accelerate",
        "bitsandbytes",
        "kokoro",
        "misaki",
    ):
        assert f"- {pkg}:" in out_text

    # Failure case: ALL imports fail -> ONE summary error lists every failing import
    for mod in ("kokoro", "diffusers", "transformers", "rembg"):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    fake_vers.clear()

    real_import = builtins.__import__

    def _all_fail_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"kokoro", "diffusers", "transformers", "rembg"}:
            raise ImportError(f"missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _all_fail_import)
    with pytest.raises(RuntimeError) as summary_exc:
        preflight(mode="check", project_dir=tmp_path, check_rembg=True)

    msg = str(summary_exc.value)
    assert "Preflight FAILED" in msg
    assert "kokoro (KPipeline)" in msg
    assert "diffusers (Flux2KleinPipeline)" in msg
    assert "transformers (" in msg
    assert "rembg (new_session, remove)" in msg
    assert "kokoro_smoke_test" in msg
    assert "PREFLIGHT RESULT: FAIL" in capsys.readouterr().out


def test_hf_download_disables_xet_checks_space_filters_and_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ns = _load_notebook_sync_helper(PACKAGE_ROOT / "kaggle" / "run_batch_kaggle.py")
    assert ns["os"].environ["HF_HUB_DISABLE_XET"] == "1"
    assert "/kaggle/working" not in str(ns["MODELS_DIR"])
    assert "/kaggle/working" not in str(ns["HF_HOME_DIR"])
    assert "/kaggle/working" not in str(ns["os"].environ["HF_HOME"])

    # Verify per-model pattern selection on real repo file trees
    get_patterns = ns["get_model_download_patterns"]
    matches = ns["_matches_hub_patterns"]

    flux_allow, flux_ignore = get_patterns("image_flux2_klein_4b")
    assert matches("model_index.json", flux_allow, flux_ignore) is True
    assert (
        matches("transformer/diffusion_pytorch_model.safetensors", flux_allow, flux_ignore) is True
    )
    assert (
        matches("text_encoder/model-00001-of-00002.safetensors", flux_allow, flux_ignore) is True
    )
    assert matches("vae/diffusion_pytorch_model.safetensors", flux_allow, flux_ignore) is True
    # Skips duplicate 7.75 GB root checkpoint + jpg README images + fp32/bin/ckpt/onnx
    assert matches("flux-2-klein-4b.safetensors", flux_allow, flux_ignore) is False
    assert matches("editing.jpg", flux_allow, flux_ignore) is False
    assert matches("transformer/model.fp32.safetensors", flux_allow, flux_ignore) is False
    assert matches("text_encoder/pytorch_model.bin", flux_allow, flux_ignore) is False

    kokoro_allow, kokoro_ignore = get_patterns("tts_kokoro")
    assert matches("config.json", kokoro_allow, kokoro_ignore) is True
    assert matches("kokoro-v1_0.pth", kokoro_allow, kokoro_ignore) is True
    assert matches("voices/af_heart.pt", kokoro_allow, kokoro_ignore) is True
    assert matches("eval/TTS_Arena.jpeg", kokoro_allow, kokoro_ignore) is False
    assert matches("samples/HEARME.wav", kokoro_allow, kokoro_ignore) is False

    # Mode selection ensures MODE=assets downloads only image model; batch downloads llm + tts
    script_text = (PACKAGE_ROOT / "kaggle" / "run_batch_kaggle.py").read_text(encoding="utf-8")
    sec3_block = script_text.split("# ## 3.", 1)[1].split("# ## 4.", 1)[0]
    assert '["image_flux2_klein_4b"] if MODE == "assets"' in sec3_block
    assert '["llm_4bit", "tts_kokoro"]' in sec3_block

    # Fake huggingface_hub checking HfApi model_info, >=1.3x disk space guard, and 3x retries
    fake_siblings = [
        type("_Sib", (), {"rfilename": "model_index.json", "size": 500})(),
        type("_Sib", (), {"rfilename": "flux-2-klein-4b.safetensors", "size": 8_000_000_000})(),
        type(
            "_Sib",
            (),
            {"rfilename": "transformer/diffusion_pytorch_model.safetensors", "size": 5_000_000_000},
        )(),
        type("_Sib", (), {"rfilename": "editing.jpg", "size": 3_000_000})(),
    ]

    dl_calls: list[dict[str, Any]] = []
    attempt_counter = 0

    class _FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def model_info(self, repo_id: str, files_metadata: bool = False) -> Any:
            assert files_metadata is True
            return type("_Info", (), {"siblings": fake_siblings})()

    def _flaky_snapshot_download(**kwargs: Any) -> str:
        nonlocal attempt_counter
        attempt_counter += 1
        dl_calls.append(kwargs)
        if attempt_counter < 3:
            raise RuntimeError(
                "Internal Writer Error on transformer/diffusion_pytorch_model.safetensors"
            )
        return str(kwargs["local_dir"])

    fake_hf = ModuleType("huggingface_hub")
    fake_hf.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    fake_hf.snapshot_download = _flaky_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    download_fn = ns["download_model_with_checks"]
    target_dir = tmp_path / "temp_models" / "image_flux2_klein_4b"
    cache_dir = tmp_path / "temp_hf" / "hub"

    # Case 1: Insufficient free space (< 1.3x of 5.0 GB = 6.5 GB) fails BEFORE downloading
    DiskUsage = type("_Disk", (), {})
    small_disk = DiskUsage()
    small_disk.total = 20_000_000_000  # type: ignore[attr-defined]
    small_disk.used = 14_500_000_000  # type: ignore[attr-defined]
    small_disk.free = 5_500_000_000  # type: ignore[attr-defined]
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: small_disk)

    with pytest.raises(RuntimeError, match=r"Insufficient free disk space.*1\.3x"):
        download_fn(
            label="image_flux2_klein_4b",
            repo_id="black-forest-labs/FLUX.2-klein-4B",
            target_path=target_dir,
            cache_dir=cache_dir,
            sleep_fn=lambda _s: None,
        )
    assert attempt_counter == 0

    # Case 2: Enough free space -> succeeds on attempt 3 after 2 retries with cache_dir in temp
    big_disk = DiskUsage()
    big_disk.total = 60_000_000_000  # type: ignore[attr-defined]
    big_disk.used = 10_000_000_000  # type: ignore[attr-defined]
    big_disk.free = 50_000_000_000  # type: ignore[attr-defined]
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: big_disk)

    sleeps: list[float] = []
    res_path = download_fn(
        label="image_flux2_klein_4b",
        repo_id="black-forest-labs/FLUX.2-klein-4B",
        target_path=target_dir,
        cache_dir=cache_dir,
        backoff_base_sec=5.0,
        sleep_fn=sleeps.append,
    )
    assert res_path == target_dir
    assert attempt_counter == 3
    assert sleeps == [5.0, 10.0]
    assert dl_calls[0]["cache_dir"] == str(cache_dir)
    assert "flux-2-klein-4b.safetensors" not in capsys.readouterr().out

    # Case 3: Persistent failure after 3 attempts reports repo_id, file name, disk usage & 40 lines
    def _always_fail_snapshot(**kwargs: Any) -> str:
        lines = [f"trace_line_{i}" for i in range(1, 55)]
        lines.append("Writer Error in text_encoder/model-00001-of-00002.safetensors")
        raise RuntimeError("\n".join(lines))

    fake_hf.snapshot_download = _always_fail_snapshot  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError) as dl_exc:
        download_fn(
            label="image_flux2_klein_4b",
            repo_id="black-forest-labs/FLUX.2-klein-4B",
            target_path=target_dir,
            cache_dir=cache_dir,
            backoff_base_sec=1.0,
            sleep_fn=lambda _s: None,
        )
    msg = str(dl_exc.value)
    assert "black-forest-labs/FLUX.2-klein-4B" in msg
    assert "text_encoder/model-00001-of-00002.safetensors" in msg
    assert "free=50.00 GB" in msg
    assert "Last 40 lines" in msg


def test_kaggle_repo_clones_to_scratch_not_working_and_fetch_ignores_repo(
    test_config: ConfigBundle,
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Verify notebook clones into scratch (/kaggle/temp or /tmp), never /kaggle/working
    kaggle_temp_fake = tmp_path / "kaggle_temp"
    kaggle_temp_fake.mkdir()
    monkeypatch.setenv("KIDSTUBE_SCRATCH_DIR", str(kaggle_temp_fake))
    ns = _load_notebook_sync_helper(PACKAGE_ROOT / "kaggle" / "run_batch_kaggle.py")
    assert ns["REPO_DIR"] == kaggle_temp_fake / "repo"
    assert ns["WORKING_ROOT"] not in ns["REPO_DIR"].parents
    assert ns["ASSETS_OUT_DIR"].parent == ns["WORKING_ROOT"]
    assert ns["BATCH_OUT_DIR"].parent == ns["WORKING_ROOT"]

    nb_text = (PACKAGE_ROOT / "kaggle" / "pipo_friends_batch.ipynb").read_text(encoding="utf-8")
    assert 'WORKING_ROOT / "repo"' not in nb_text
    assert 'WORKING_ROOT / \\"repo\\"' not in nb_text
    assert 'SCRATCH_ROOT / \\"repo\\"' in nb_text

    # 2. Verify `kidstube fetch` / import_batch_directory ignores any repo/ subfolder
    fetch_dir = tmp_path / "fetched"
    real_batch = fetch_dir / "kidstube_batch"
    real_assets = fetch_dir / "kidstube_assets" / "pipo"
    rogue_repo_assets = fetch_dir / "repo" / "kidstube" / "assets" / "pipo"
    rogue_repo_batch = fetch_dir / "repo" / "kidstube" / "artifacts"
    real_batch.mkdir(parents=True)
    real_assets.mkdir(parents=True)
    rogue_repo_assets.mkdir(parents=True)
    rogue_repo_batch.mkdir(parents=True)

    (real_batch / "video_001_run1.mp4").write_bytes(b"fake_mp4")
    Image.new("RGB", (16, 16), (0, 200, 100)).save(real_batch / "video_001_run1_thumb.png")
    meta = BatchVideoMetadata(
        batch_index=0,
        run_id="run_real_1",
        topic_key="topic_real",
        topic_seed_id="sharing_blocks",
        title="Real Short",
        description="Real description",
        hashtags=["#kids"],
        format_id="moral_mini_story",
        category="evergreen",
        language="en",
        hook="Look here!",
        hook_type="curiosity_question",
        lesson_or_fact="Share nicely!",
        spoken_word_count=80,
        duration_sec=35.0,
        width=1080,
        height=1920,
        fps=30,
        characters_used=["pipo"],
        scenes=[
            SceneLine(
                scene_number=1,
                speaker_id="pipo",
                speaker_name="Pipo",
                line="Look here!",
                on_screen_caption="Look here!",
                visual_prompt="Pipo smiling",
            )
        ],
        video_filename="video_001_run1.mp4",
        thumbnail_filename="video_001_run1_thumb.png",
        providers={"llm": "mock", "tts": "mock", "image": "mock", "youtube": "mock"},
        created_at="2026-01-01T00:00:00Z",
    )
    (real_batch / "video_001_run1.json").write_text(
        meta.model_dump_json(indent=2), encoding="utf-8"
    )

    # Rogue repo copy containing an extra video JSON and an extra asset manifest
    rogue_meta = meta.model_copy(update={"run_id": "run_rogue_repo", "title": "Should Ignore"})
    (rogue_repo_batch / "video_999.mp4").write_bytes(b"fake_mp4")
    Image.new("RGB", (16, 16), (0, 0, 0)).save(rogue_repo_batch / "video_999_thumb.png")
    (rogue_repo_batch / "video_999.json").write_text(
        rogue_meta.model_copy(
            update={
                "video_filename": "video_999.mp4",
                "thumbnail_filename": "video_999_thumb.png",
            }
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )

    Image.new("RGBA", (16, 16), (255, 200, 0, 255)).save(real_assets / "happy.png")
    real_manifest = AssetManifest(
        updated_at="2026-01-01T00:00:00Z",
        assets=[
            AssetRecord(
                asset_id="pipo__happy",
                kind="character",
                character_id="pipo",
                pose="happy",
                name="Pipo Happy",
                relative_path="pipo/happy.png",
                prompt="pipo",
                seed=1,
                model="mock",
                status="pending",
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:00Z",
            )
        ],
    )
    (fetch_dir / "kidstube_assets" / "manifest.json").write_text(
        real_manifest.model_dump_json(indent=2), encoding="utf-8"
    )

    Image.new("RGBA", (16, 16), (0, 0, 255, 255)).save(rogue_repo_assets / "rogue.png")
    rogue_manifest = AssetManifest(
        updated_at="2026-01-01T00:00:00Z",
        assets=[
            AssetRecord(
                asset_id="pipo__rogue",
                kind="character",
                character_id="pipo",
                pose="rogue",
                name="Rogue Asset",
                relative_path="pipo/rogue.png",
                prompt="rogue",
                seed=9,
                model="mock",
                status="approved",
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:00Z",
            )
        ],
    )
    (fetch_dir / "repo" / "kidstube" / "assets" / "manifest.json").write_text(
        rogue_manifest.model_dump_json(indent=2), encoding="utf-8"
    )

    dest_assets = tmp_path / "mac_assets"
    summary = import_batch_directory(fetch_dir, db_session, assets_dir=dest_assets)
    assert summary.imported_count == 1
    assert summary.imported_assets_count == 1
    imported_manifest = AssetManifest.model_validate_json(
        (dest_assets / "manifest.json").read_text(encoding="utf-8")
    )
    assert [a.asset_id for a in imported_manifest.assets] == ["pipo__happy"]
