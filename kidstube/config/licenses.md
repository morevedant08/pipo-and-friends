# Model & Tool Licenses (`kidstube`)

All AI models and media tools configured for **Pipo & Friends** (`config/settings.kaggle.yaml` and `kaggle/`) use open-source licenses compatible with commercial YouTube Shorts generation. No paid or proprietary external APIs are used.

| Role | Model / Tool | License | Commercial Use | Notes & Attribution |
| --- | --- | --- | --- | --- |
| **LLM (Script & Safety Judge)** | `Qwen/Qwen2.5-7B-Instruct` | **Apache License 2.0** | Permitted | Default 4-bit NF4 instruct model (`local_hf_4bit`). Retain Apache-2.0 license notice in redistributions. |
| **LLM (Optional Larger Variant)** | `Qwen/Qwen2.5-14B-Instruct` | **Apache License 2.0** | Permitted | Optional Kaggle override via `KIDSTUBE_LLM_MODEL`. Note: other Qwen2.5 sizes outside 7B/14B (e.g., 3B, 72B) use different licenses—do not swap without re-checking. |
| **TTS (Voice Synthesis)** | `hexgrad/Kokoro-82M` (`kokoro`) | **Apache License 2.0** | Permitted | Open-weights TTS model used by `kokoro` provider (`app/providers/kokoro_tts.py`). |
| **TTS Phonemizer CLI** | `espeak-ng` | **GPL-3.0** | Permitted | External system CLI used by Kokoro for grapheme-to-phoneme fallback (invoked as separate OS package, not statically linked). |
| **Image Assets Only** | `black-forest-labs/FLUX.2-klein-4B` (`diffusers`) | **Apache License 2.0** | Permitted | Still character pose and background asset generator used by `flux2_klein` (`app/providers/flux_image.py`). |
| **Background Removal Wrapper** | `danielgatis/rembg` | **MIT License** | Permitted | Optional/lazy fallback when primary border colour-key cutout fails quality checks. |
| **Background Removal Weights (Pinned)** | `u2net` (`xuebinqin/U-2-Net`) | **Apache License 2.0** | Permitted | `rembg` is pinned explicitly to `u2net` (`rembg.new_session("u2net")`) so only Apache-2.0 weights are used. |

## License Policy
- Every model and segmentation weight added to the project must be documented here with its exact identifier and upstream license before enabling it.
- Non-commercial or research-only weights must **not** be selected for channel production.
