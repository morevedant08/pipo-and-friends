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

from app.cli import main as cli_main
from app.core.config import PACKAGE_ROOT, ConfigBundle, EnvSettings, load_config
from app.publish.kaggle_fetch import (
    SubprocessKaggleClient,
    fetch_kaggle_batch,
    get_kaggle_kernel_status,
    push_kaggle_notebook,
)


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


def test_pyproject_excludes_kokoro_from_kaggle_and_documents_reason() -> None:
    pyproject = tomllib.loads((PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    kaggle_deps = pyproject["project"]["optional-dependencies"]["kaggle"]
    assert not any(dep.lower().startswith("kokoro") for dep in kaggle_deps)
    assert any(dep.lower().startswith("diffusers") for dep in kaggle_deps)
    assert any(dep.lower().startswith("soundfile") for dep in kaggle_deps)

    readme = (PACKAGE_ROOT / "README.md").read_text(encoding="utf-8")
    assert "[kokoro]" in readme
    assert "3.13" in readme
    assert "--ignore-requires-python" in readme


def test_kaggle_two_step_install_preserves_cuda_torch_and_shows_last_40_lines(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ns = _load_notebook_sync_helper(PACKAGE_ROOT / "kaggle" / "run_batch_kaggle.py")
    install_deps = ns["install_kaggle_dependencies"]

    # Fake preinstalled CUDA torch + modern transformers
    fake_torch = ModuleType("torch")
    fake_torch.__version__ = "2.6.0+cu124"  # type: ignore[attr-defined]
    fake_torch.version = ModuleType("torch.version")  # type: ignore[attr-defined]
    fake_torch.version.cuda = "12.4"  # type: ignore[attr-defined]
    fake_cuda = ModuleType("torch.cuda")
    fake_cuda.is_available = lambda: True  # type: ignore[attr-defined]
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]

    fake_trf = ModuleType("transformers")
    fake_trf.__version__ = "4.48.1"  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_trf)

    fake_vers = {"torch": "2.6.0+cu124", "transformers": "4.48.1"}
    import importlib.metadata as importlib_meta

    real_meta_version = importlib_meta.version

    def _fake_version(name: str) -> str:
        if name in fake_vers:
            return fake_vers[name]
        return real_meta_version(name)

    monkeypatch.setattr(importlib_meta, "version", _fake_version)

    pip_calls: list[list[str]] = []

    def _ok_pip(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        pip_calls.append(cmd)
        return subprocess.CompletedProcess(
            cmd, 0, stdout="Successfully processed deps\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", _ok_pip)
    status = install_deps(tmp_path)
    assert status["torch_ok"] is True
    assert status["transformers_ok"] is True

    # Two-step install without -q and without reinstalling torch
    assert len(pip_calls) == 2
    assert "-q" not in pip_calls[0]
    assert pip_calls[0][-2:] == ["-e", ".[kaggle]"]
    assert "-q" not in pip_calls[1]
    assert "--ignore-requires-python" in pip_calls[1]
    assert "kokoro>=0.9.4" in pip_calls[1]
    assert "misaki[en]>=0.9.4" in pip_calls[1]
    assert "soundfile" in pip_calls[1]

    out_text = capsys.readouterr().out
    assert "Keeping preinstalled CUDA torch 2.6.0+cu124" in out_text
    assert "Keeping preinstalled transformers 4.48.1" in out_text

    # Failure shows LAST 40 lines and redacts tokens
    pip_calls.clear()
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


def test_preflight_upgrades_old_diffusers_and_reports_all_failing_imports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import builtins
    import importlib.metadata as importlib_meta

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

    fake_kokoro = ModuleType("kokoro")
    fake_kokoro.KPipeline = object  # type: ignore[attr-defined]
    fake_trf = ModuleType("transformers")
    fake_trf.AutoModelForCausalLM = object  # type: ignore[attr-defined]
    fake_trf.AutoTokenizer = object  # type: ignore[attr-defined]
    fake_trf.BitsAndBytesConfig = object  # type: ignore[attr-defined]
    fake_rembg = ModuleType("rembg")
    fake_rembg.new_session = object  # type: ignore[attr-defined]
    fake_rembg.remove = object  # type: ignore[attr-defined]
    old_diffusers = ModuleType("diffusers")  # Too old: lacks Flux2KleinPipeline

    monkeypatch.setitem(sys.modules, "kokoro", fake_kokoro)
    monkeypatch.setitem(sys.modules, "transformers", fake_trf)
    monkeypatch.setitem(sys.modules, "rembg", fake_rembg)
    monkeypatch.setitem(sys.modules, "diffusers", old_diffusers)

    fake_vers = {
        "torch": "2.6.0+cu124",
        "transformers": "4.48.1",
        "diffusers": "0.33.0",
        "accelerate": "1.2.0",
        "bitsandbytes": "0.45.0",
        "kokoro": "0.9.4",
        "misaki": "0.9.4",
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
        fake_vers["diffusers"] = "0.37.0"
        return subprocess.CompletedProcess(cmd, 0, stdout="Upgraded diffusers-0.37.0", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_upgrade_diffusers)

    info = preflight(mode="assets", project_dir=tmp_path)
    assert len(upgrade_cmds) == 1
    assert upgrade_cmds[0][-3:] == ["--upgrade-strategy", "only-if-needed", "diffusers"]
    assert info["gpus"][0]["name"] == "Tesla T4"
    assert info["versions"]["diffusers"] == "0.37.0"

    out_text = capsys.readouterr().out
    assert "Tesla T4" in out_text
    assert "15.00 GiB" in out_text
    expected_pkgs = (
        "torch",
        "transformers",
        "diffusers",
        "accelerate",
        "bitsandbytes",
        "kokoro",
        "misaki",
    )
    for pkg in expected_pkgs:
        assert f"- {pkg}:" in out_text

    # Failure case: ALL 4 imports fail -> ONE summary error lists every failing import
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
        preflight(mode="assets", project_dir=tmp_path)

    msg = str(summary_exc.value)
    assert "4 import check(s) failed" in msg
    assert "kokoro (KPipeline)" in msg
    assert "diffusers (Flux2KleinPipeline)" in msg
    assert "transformers (" in msg
    assert "rembg (new_session, remove)" in msg
