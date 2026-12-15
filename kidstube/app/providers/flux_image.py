"""FLUX.2 Klein 4B image asset provider via diffusers (T4 fp16 + CPU offload)."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from app.core.logging import get_logger
from app.providers.base import ImageProvider
from app.schemas.config import CharacterBible, CharacterProfile
from app.schemas.pipeline import SceneLine, VisualAsset
from app.visuals.cutout import cutout_character_rgba

logger = get_logger(__name__)


class Flux2KleinImageProvider(ImageProvider):
    """Open-weights FLUX.2-klein-4B asset generator (lazy [kaggle] imports, T4 fp16)."""

    def __init__(
        self,
        model_id: str = "black-forest-labs/FLUX.2-klein-4B",
        models_dir: Path | None = None,
        pipeline: Any | None = None,
        enable_cpu_offload: bool = True,
        num_inference_steps: int = 4,
        guidance_scale: float = 1.0,
        rembg_remover: Callable[[Image.Image], Image.Image] | None = None,
    ) -> None:
        self._model_id = model_id
        self._models_dir = models_dir
        self._pipeline = pipeline
        self._enable_cpu_offload = enable_cpu_offload
        self._num_inference_steps = num_inference_steps
        self._guidance_scale = guidance_scale
        self._rembg_remover = rembg_remover
        self._torch: Any | None = None

    @property
    def provider_name(self) -> str:
        return "flux2_klein"

    @property
    def model_id(self) -> str:
        return self._model_id

    def _resolve_model_source(self) -> str:
        base_dir = self._models_dir
        if base_dir is None:
            env_dir = os.environ.get("KIDSTUBE_MODELS_DIR", "").strip()
            if env_dir:
                base_dir = Path(env_dir)
        if base_dir is not None:
            local_dir = base_dir / "image_flux2_klein_4b"
            if local_dir.is_dir() and any(local_dir.iterdir()):
                return str(local_dir)
        return self._model_id

    def _ensure_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        try:
            import torch
            from diffusers import Flux2KleinPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Missing optional [kaggle] dependencies required for 'flux2_klein' "
                "(torch, diffusers, accelerate). Install them with: pip install -e '.[kaggle]'"
            ) from exc

        source = self._resolve_model_source()
        logger.info("Loading Flux2KleinPipeline from '%s' (torch.float16)", source)
        # T4 GPUs lack native bfloat16 tensor cores; always use float16
        pipe = Flux2KleinPipeline.from_pretrained(source, torch_dtype=torch.float16)
        if self._enable_cpu_offload and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        self._torch = torch
        self._pipeline = pipe
        return pipe

    def generate_raw_image(
        self,
        prompt: str,
        width: int,
        height: int,
        seed: int,
    ) -> Image.Image:
        """Generate a raw RGB still image using a fixed seed."""
        pipe = self._ensure_pipeline()
        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_inference_steps": self._num_inference_steps,
            "guidance_scale": self._guidance_scale,
        }
        if self._torch is not None:
            kwargs["generator"] = self._torch.Generator(device="cpu").manual_seed(seed)
        else:
            kwargs["seed"] = seed

        try:
            output = pipe(**kwargs)
        except TypeError:
            # Allow minimal fake pipelines that don't accept `seed` kwarg
            kwargs.pop("seed", None)
            output = pipe(**kwargs)

        if hasattr(output, "images") and output.images:
            raw_img = output.images[0]
        elif isinstance(output, Image.Image):
            raw_img = output
        else:
            raise RuntimeError(f"Unexpected output from Flux2KleinPipeline: {type(output)}")
        if not isinstance(raw_img, Image.Image):
            raise RuntimeError(f"Expected PIL Image from pipeline, got {type(raw_img)}")
        return raw_img.convert("RGB")

    def generate_character_pose(
        self,
        prompt: str,
        raw_path: Path,
        output_path: Path,
        gen_width: int = 768,
        gen_height: int = 768,
        max_dim: int = 768,
        seed: int = 4200,
    ) -> tuple[Path, str]:
        """Generate a character pose on solid background, save raw, and cut out transparent PNG."""
        raw_img = self.generate_raw_image(
            prompt=prompt, width=gen_width, height=gen_height, seed=seed
        )
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_img.save(raw_path, format="PNG")

        rgba, method = cutout_character_rgba(
            raw_img,
            max_dim=max_dim,
            rembg_remover=self._rembg_remover,
            allow_rembg_fallback=True,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rgba.save(output_path, format="PNG", optimize=True)
        logger.info(
            "Flux2Klein saved character cutout (%s, seed=%d) -> %s",
            method,
            seed,
            output_path,
        )
        return output_path, method

    def generate_background(
        self,
        prompt: str,
        output_path: Path,
        gen_width: int = 720,
        gen_height: int = 1280,
        target_width: int = 720,
        target_height: int = 1280,
        seed: int = 4200,
    ) -> Path:
        """Generate a 9:16 storybook background asset resized to compact target dimensions."""
        raw_img = self.generate_raw_image(
            prompt=prompt, width=gen_width, height=gen_height, seed=seed
        )
        if raw_img.size != (target_width, target_height):
            raw_img = raw_img.resize((target_width, target_height), Image.Resampling.LANCZOS)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        raw_img.save(output_path, format="PNG", optimize=True)
        logger.info("Flux2Klein saved background (seed=%d) -> %s", seed, output_path)
        return output_path

    def generate_scene_image(
        self,
        scene: SceneLine,
        bible: CharacterBible,
        output_path: Path,
        width: int = 1080,
        height: int = 1920,
    ) -> VisualAsset:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img = self.generate_raw_image(
            prompt=scene.visual_prompt,
            width=720,
            height=1280,
            seed=4200 + scene.scene_number,
        )
        if img.size != (width, height):
            img = img.resize((width, height), Image.Resampling.LANCZOS)
        img.save(output_path, format="PNG")
        return VisualAsset(
            scene_number=scene.scene_number,
            image_path=str(output_path),
            prompt_used=scene.visual_prompt,
            character_ids=[scene.speaker_id],
            motion_effect=scene.motion_effect,
            provider_name=self.provider_name,
        )

    def generate_title_card(
        self,
        title: str,
        characters: list[CharacterProfile],
        bible: CharacterBible,
        output_path: Path,
        width: int = 1080,
        height: int = 1920,
    ) -> VisualAsset:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        names = ", ".join(c.name for c in characters[:3]) or bible.characters[0].name
        prompt = f"Storybook title illustration featuring {names}, {bible.art_style.prompt_suffix}"
        img = self.generate_raw_image(prompt=prompt, width=720, height=1280, seed=4200)
        if img.size != (width, height):
            img = img.resize((width, height), Image.Resampling.LANCZOS)
        img.save(output_path, format="PNG")
        return VisualAsset(
            scene_number=0,
            image_path=str(output_path),
            prompt_used=prompt,
            character_ids=[c.id for c in characters[:3]],
            motion_effect="zoom_in",
            provider_name=self.provider_name,
        )
