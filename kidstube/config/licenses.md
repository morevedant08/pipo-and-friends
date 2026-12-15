# Model Licenses (`kidstube`)

All AI models configured for **Pipo & Friends** (`config/settings.kaggle.yaml` and `kaggle/`) use permissive open-source licenses compatible with commercial YouTube Shorts generation. No paid or proprietary external model APIs are required.

| Role | Model ID | License | Commercial Use | Notes & Attribution |
| --- | --- | --- | --- | --- |
| **LLM (Script & Safety Judge)** | `Qwen/Qwen2.5-7B-Instruct` | **Apache License 2.0** | Permitted | Default 4-bit NF4 instruct model (`local_hf_4bit`). Retain Apache-2.0 license notice in redistributions. |
| **LLM (Optional Larger Variant)** | `Qwen/Qwen2.5-14B-Instruct` | **Apache License 2.0** | Permitted | Optional Kaggle override via `KIDSTUBE_LLM_MODEL`. Note: other Qwen2.5 sizes outside 7B/14B (e.g., 3B, 72B) use different licenses—do not swap without re-checking. |
| **TTS (Voice Synthesis, Phase 3)** | `hexgrad/Kokoro-82M` | **Apache License 2.0** | Permitted | Lightweight open-weights TTS model planned for Phase 3 (`kokoro` provider). |
| **Image Assets (Phase 3)** | `black-forest-labs/FLUX.2-klein-4B` | **Apache License 2.0** | Permitted | Still character/scene asset generator planned for Phase 3 (`flux2_klein` provider). |

## License Policy
- Every model added to the project must be documented here with its exact Hugging Face / upstream license identifier before enabling it.
- Non-commercial or gated-commercial models (such as research-only weights) must **not** be selected for channel production.
