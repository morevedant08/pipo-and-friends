"""Open-source character cutout: border-flood colour-key primary, pinned rembg u2net fallback."""

from __future__ import annotations

import importlib
import math
import subprocess
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

PINNED_REMBG_MODEL = "u2net"


@dataclass(frozen=True)
class CutoutQuality:
    """Quality diagnostics for the primary colour-key background cutout."""

    passed: bool
    reason: str
    opaque_ratio: float
    halo_ratio: float
    border_stddev: float


def _rgb_distance(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2)


def _sample_border_color(rgb: Image.Image) -> tuple[tuple[int, int, int], float]:
    w, h = rgb.size
    px: Any = rgb.load()
    assert px is not None
    samples: list[tuple[int, int, int]] = []
    step_x = max(1, w // 32)
    step_y = max(1, h // 32)

    for x in range(0, w, step_x):
        r0, g0, b0 = px[x, 0][:3]
        r1, g1, b1 = px[x, h - 1][:3]
        samples.append((int(r0), int(g0), int(b0)))
        samples.append((int(r1), int(g1), int(b1)))
    for y in range(0, h, step_y):
        r0, g0, b0 = px[0, y][:3]
        r1, g1, b1 = px[w - 1, y][:3]
        samples.append((int(r0), int(g0), int(b0)))
        samples.append((int(r1), int(g1), int(b1)))

    n = max(len(samples), 1)
    rs = sorted(s[0] for s in samples)
    gs = sorted(s[1] for s in samples)
    bs = sorted(s[2] for s in samples)
    med = (rs[n // 2], gs[n // 2], bs[n // 2])
    dists = [_rgb_distance(s, med) for s in samples]
    mean_d = sum(dists) / n
    var_d = sum((d - mean_d) ** 2 for d in dists) / n
    return med, math.sqrt(var_d)


def colour_key_cutout(
    image: Image.Image,
    color_threshold: float = 42.0,
    feather_threshold: float = 58.0,
) -> tuple[Image.Image, CutoutQuality]:
    """Strip solid outer background via border-connected flood fill (preserves interior whites)."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    bg_rgb, border_stddev = _sample_border_color(rgb)

    rgba = rgb.convert("RGBA")
    px: Any = rgba.load()
    assert px is not None

    visited = bytearray(w * h)
    queue: deque[tuple[int, int]] = deque()

    def try_enqueue(x: int, y: int) -> None:
        idx = y * w + x
        if visited[idx]:
            return
        r, g, b, _ = px[x, y]
        if _rgb_distance((r, g, b), bg_rgb) <= color_threshold:
            visited[idx] = 1
            queue.append((x, y))

    for x in range(w):
        try_enqueue(x, 0)
        try_enqueue(x, h - 1)
    for y in range(h):
        try_enqueue(0, y)
        try_enqueue(w - 1, y)

    while queue:
        cx, cy = queue.popleft()
        r, g, b, _ = px[cx, cy]
        px[cx, cy] = (r, g, b, 0)
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h:
                try_enqueue(nx, ny)

    # Soft feathering on pixels directly bordering transparent background
    if feather_threshold > color_threshold:
        for y in range(h):
            for x in range(w):
                r, g, b, a = px[x, y]
                if a == 0:
                    continue
                touches_bg = False
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= nx < w and 0 <= ny < h and px[nx, ny][3] == 0:
                        touches_bg = True
                        break
                if touches_bg:
                    dist = _rgb_distance((r, g, b), bg_rgb)
                    if dist <= feather_threshold:
                        ratio = (dist - color_threshold) / (feather_threshold - color_threshold)
                        new_alpha = int(max(0, min(255, round(ratio * 255.0))))
                        px[x, y] = (r, g, b, new_alpha)

    quality = evaluate_cutout_quality(rgba, bg_rgb=bg_rgb, border_stddev=border_stddev)
    return rgba, quality


def evaluate_cutout_quality(
    rgba: Image.Image,
    bg_rgb: tuple[int, int, int],
    border_stddev: float,
) -> CutoutQuality:
    """Assess whether colour-key cutout produced a clean silhouette without halo/shredding."""
    w, h = rgba.size
    px: Any = rgba.load()
    assert px is not None
    total = max(w * h, 1)
    opaque_count = 0
    edge_count = 0
    halo_edge_count = 0

    for y in range(h):
        for x in range(w):
            r, g, b, a = px[x, y]
            if a > 20:
                opaque_count += 1
                is_edge = False
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if nx < 0 or nx >= w or ny < 0 or ny >= h or px[nx, ny][3] <= 20:
                        is_edge = True
                        break
                if is_edge:
                    edge_count += 1
                    if _rgb_distance((r, g, b), bg_rgb) <= 68.0:
                        halo_edge_count += 1

    opaque_ratio = opaque_count / total
    halo_ratio = (halo_edge_count / edge_count) if edge_count > 0 else 1.0

    if border_stddev > 38.0:
        return CutoutQuality(
            passed=False,
            reason=f"Non-uniform background (border_stddev={border_stddev:.1f} > 38.0).",
            opaque_ratio=opaque_ratio,
            halo_ratio=halo_ratio,
            border_stddev=border_stddev,
        )
    if not (0.05 <= opaque_ratio <= 0.88):
        return CutoutQuality(
            passed=False,
            reason=f"Foreground coverage {opaque_ratio:.2f} outside [0.05, 0.88].",
            opaque_ratio=opaque_ratio,
            halo_ratio=halo_ratio,
            border_stddev=border_stddev,
        )
    if halo_ratio > 0.35:
        return CutoutQuality(
            passed=False,
            reason=f"Edge halo ratio {halo_ratio:.2f} exceeds 0.35.",
            opaque_ratio=opaque_ratio,
            halo_ratio=halo_ratio,
            border_stddev=border_stddev,
        )

    return CutoutQuality(
        passed=True,
        reason="Colour-key cutout passed edge and coverage checks.",
        opaque_ratio=opaque_ratio,
        halo_ratio=halo_ratio,
        border_stddev=border_stddev,
    )


def _lazy_install_cutout_extra() -> None:
    """Install optional [cutout] packages lazily only when colour-key fallback needs rembg."""
    pkg_root = Path(__file__).resolve().parents[2]
    constraints = pkg_root / "kaggle" / "constraints.txt"
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed"]
    if constraints.is_file():
        cmd.extend(["-c", str(constraints)])
    if (pkg_root / "pyproject.toml").is_file():
        cmd.extend(["-e", f"{pkg_root}[cutout]"])
    else:
        cmd.extend(["rembg>=2.0.60", "onnxruntime>=1.19.0"])

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").splitlines()[-40:])
        raise RuntimeError(
            "Colour-key cutout failed quality checks and automatic lazy install of optional "
            "`[cutout]` (`rembg`, `onnxruntime`) failed:\n"
            f"{tail}\nInstall manually with: pip install -e '.[cutout]'"
        )
    importlib.invalidate_caches()


def _rembg_u2net_cutout(image: Image.Image) -> Image.Image:
    """Lazy rembg fallback strictly pinned to `u2net` (Apache-2.0 weights)."""
    try:
        from rembg import new_session, remove
    except ImportError as exc:
        try:
            _lazy_install_cutout_extra()
            from rembg import new_session, remove
        except Exception as install_exc:
            raise RuntimeError(
                "Colour-key cutout failed quality checks and optional `[cutout]` fallback "
                "(`rembg` pinned to Apache-2.0 `u2net`, `onnxruntime`) is unavailable. "
                "Install with: pip install -e '.[cutout]'"
            ) from (install_exc if install_exc is not exc else exc)

    session = new_session(PINNED_REMBG_MODEL)
    result = remove(image.convert("RGB"), session=session)
    if isinstance(result, Image.Image):
        return result.convert("RGBA")
    raise RuntimeError("rembg returned an unexpected non-Image result.")


def trim_and_resize_rgba(image: Image.Image, max_dim: int = 768, pad_px: int = 8) -> Image.Image:
    """Crop transparent margins around the character and fit within `max_dim`."""
    rgba = image.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox is not None:
        left = max(0, bbox[0] - pad_px)
        top = max(0, bbox[1] - pad_px)
        right = min(rgba.width, bbox[2] + pad_px)
        bottom = min(rgba.height, bbox[3] + pad_px)
        rgba = rgba.crop((left, top, right, bottom))

    if max(rgba.size) > max_dim:
        scale = max_dim / float(max(rgba.size))
        new_size = (max(1, int(round(rgba.width * scale))), max(1, int(round(rgba.height * scale))))
        rgba = rgba.resize(new_size, Image.Resampling.LANCZOS)
    return rgba


def cutout_character_rgba(
    image: Image.Image,
    max_dim: int = 768,
    rembg_remover: Callable[[Image.Image], Image.Image] | None = None,
    allow_rembg_fallback: bool = True,
) -> tuple[Image.Image, str]:
    """Extract transparent RGBA character: colour-key first, pinned rembg u2net fallback."""
    cutout, quality = colour_key_cutout(image)
    if quality.passed:
        return trim_and_resize_rgba(cutout, max_dim=max_dim), "colour_key"

    if not allow_rembg_fallback:
        return trim_and_resize_rgba(cutout, max_dim=max_dim), "colour_key_unverified"

    fallback_fn = rembg_remover or _rembg_u2net_cutout
    fallback_img = fallback_fn(image.convert("RGB")).convert("RGBA")
    return trim_and_resize_rgba(fallback_img, max_dim=max_dim), f"rembg_{PINNED_REMBG_MODEL}"
