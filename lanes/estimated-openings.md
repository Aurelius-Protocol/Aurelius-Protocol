# SN37 estimated opening scores

Check `aurelius-sae lanes` for active competitions and their lane IDs. These rules alone do not open a lane. Use `aurelius-sae crowns --lane "$LANE"` to read its current incumbent.

| Model and pinned revision | Zero-based output layer | Input size | Features | Estimated opening |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) | 18 | 4096 | 65536 | 0.460 |
| [Llama 3.1 8B Instruct](https://huggingface.co/RedHatAI/Llama-3.1-8B-Instruct/tree/83c927477af31b2c66de4c0210ae5fa04b28289b) | 19 | 4096 | 131072 | 0.470 |
| [GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) | 15 | 2880 | 131072 | 0.455 |
| [Gemma 3 27B IT](https://huggingface.co/google/gemma-3-27b-it) via context-labs/google-gemma-3-27b-it at 46af7a44eaf5bc2843a51a4c4e8a0d5af1e8b2ee | 16 | 5376 | 65536 | 0.475 |

Each first generation opens with the registered identity at UID 204, verified at a finalized block. This position is declared by policy without an artifact, charge or scientific scorecard. Reward eligibility requires separate signed authorization and continued registration and ownership. A reassigned UID cannot inherit it.

The estimates use the Qwen2.5 control, partial publisher diagnostics and assumptions about reconstruction and competitive difficulty. No complete measurement supports these exact thresholds. All miners, including UID 204, pay the ordinary 10 WT evaluation charge for genuine attempts. An eligible challenger must pass all safety checks and strictly exceed the opening score. Ties lose. After the first win, compare against the measured incumbent. The opening never returns.

The composite averages sparse probing, feature absorption, automatic interpretation, core reconstruction, RAVEL, unlearning, SCR and TPP. Subtract absorption from one and clip each oriented result to [0, 1]. Missing components cannot win.

## Export and submit

Generate cfg.json with `aurelius-sae artifact-config --lane "$LANE" > "$BUNDLE/cfg.json"`. Preserve the exact bytes. Write only that file and sae_weights.safetensors. The 4 GiB framed limit includes 16 framing bytes.

For Qwen3, Llama and GPT-OSS use the [BatchTopK tensor names and orientations](qwen25.md#train-and-export) with the dimensions above. For Llama only, store encoder.weight and decoder.weight in F16. Inference promotes both matrices to F32. Quantization can change your result. Keep biases and scalar threshold in F32 and scalar k in I32.

For Gemma use F32 w_enc [5376, 65536], w_dec [65536, 5376], b_enc and threshold [65536], and b_dec [5376]. Apply the encoder directly to the residual, add b_enc and keep values strictly above each feature threshold. Add b_dec after decoding.

Follow the [check, upload and stage commands](qwen25.md#check-upload-and-stage) with the active lane ID. A local format check does not measure eligibility. Check the actual charge and any refund in your attempt journal.
