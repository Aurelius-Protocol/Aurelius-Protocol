"""Public sample and local inference for the Qwen2.5 layer-19 preflight."""

import array
import hashlib
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .bundle_digest import WEIGHTS_FILENAME
from .managed import D_IN, D_SAE, LAYER, MODEL, MODEL_REVISION


def _model_dir(root, files, *, download):
    model = root / "model"
    if download:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError

        try:
            snapshot_download(
                MODEL,
                revision=MODEL_REVISION,
                local_dir=model,
                allow_patterns=list(files),
                token=False,
            )
        except (OSError, RuntimeError, HfHubHTTPError) as exc:
            raise ValueError("pinned Qwen model download failed; retry --download-assets") from exc
    for name, digest in files.items():
        file = model / name
        if not file.is_file():
            raise ValueError("pinned Qwen model files are missing; use --download-assets")
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"pinned Qwen model file failed SHA-256 verification: {name}")
    return model


def _source_bytes(root, source, *, download):
    book = source["id"]
    path = root / "sample" / f"{book}.txt"
    missing = not path.is_file()
    if missing and download:
        url = f"https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt"
        with urlopen(url, timeout=30) as response:
            raw = response.read(source["bytes"] + 1)
    elif missing:
        raise ValueError("public sample files are missing; use --download-assets")
    else:
        with path.open("rb") as stream:
            raw = stream.read(source["bytes"] + 1)
    if len(raw) != source["bytes"] or hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError(f"public sample source {book} failed byte verification")
    if missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(raw)
                stream.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    return raw


def _sample_tokens(root, sample, tokenizer, *, download):
    tokens = []
    for source in sample["sources"]:
        raw = _source_bytes(root, source, download=download)
        lines = raw.decode("utf-8-sig").splitlines()
        start = next(
            i
            for i, line in enumerate(lines)
            if line.startswith("*** START OF THE PROJECT GUTENBERG EBOOK")
        )
        end = next(
            i
            for i, line in enumerate(lines)
            if line.startswith("*** END OF THE PROJECT GUTENBERG EBOOK")
        )
        text = "\n".join(lines[start + 1 : end]).strip()
        ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        offset = source["offset"]
        excerpt = ids[offset : offset + sample["tokens_per_source"]]
        if len(excerpt) != sample["tokens_per_source"]:
            raise ValueError("incomplete public sample excerpt")
        tokens.extend(excerpt)

    encoded = array.array("I", tokens)
    if sys.byteorder != "little":
        encoded.byteswap()
    if hashlib.sha256(encoded.tobytes()).hexdigest() != sample["tokens_sha256"]:
        raise ValueError("public sample token fingerprint mismatch")
    return tokens


class ThresholdSAE:
    def __init__(self, tensors):
        self.tensors = tensors

    def encode(self, residual):
        import torch

        weights = self.tensors
        centered = residual.float() - weights["b_dec"]
        pre = centered @ weights["encoder.weight"].T + weights["encoder.bias"]
        return torch.where(pre > weights["threshold"], pre, 0)

    def decode(self, features):
        weights = self.tensors
        return features @ weights["decoder.weight"].T + weights["b_dec"]


def _loss(model, layer, batch, intervention=None):
    hook = layer.register_forward_hook(intervention) if intervention is not None else None
    try:
        return float(model(input_ids=batch, labels=batch, use_cache=False).loss)
    finally:
        if hook is not None:
            hook.remove()


def score(model, layer, sae, tokens, *, batch_sequences, special_ids):
    import torch

    # All batches have the same context and size. The causal LM shifts labels
    # internally. Special tokens are excluded from interventions and counts only.
    baseline_ce = reconstructed_ce = zero_ce = 0.0
    active_total = observations = 0
    fired = torch.zeros(D_SAE, dtype=torch.bool, device=tokens.device)
    batches = tokens.split(batch_sequences)
    for batch in batches:
        keep = torch.ones_like(batch, dtype=torch.bool)
        for token_id in special_ids:
            keep &= batch != token_id
        intervention_mask = keep.unsqueeze(-1)

        def reconstruct(_module, _inputs, residual):
            nonlocal active_total
            features = sae.encode(residual)
            active = (features > 0) & intervention_mask
            fired.logical_or_(active.any(dim=(0, 1)))
            active_total += int(active.sum())
            reconstructed = sae.decode(features).to(residual)
            return torch.where(intervention_mask, reconstructed, residual)

        def zero(_module, _inputs, residual):
            return torch.where(intervention_mask, 0, residual)

        observations += int(keep.sum())
        baseline_ce += _loss(model, layer, batch)
        reconstructed_ce += _loss(model, layer, batch, reconstruct)
        zero_ce += _loss(model, layer, batch, zero)

    baseline_ce /= len(batches)
    reconstructed_ce /= len(batches)
    zero_ce /= len(batches)
    denominator = zero_ce - baseline_ce
    if (
        observations == 0
        or denominator <= 0
        or not all(map(math.isfinite, (baseline_ce, reconstructed_ce, zero_ce)))
    ):
        raise ValueError("invalid cross-entropy recovery baseline on the public sample")
    return {
        "reconstruction": (zero_ce - reconstructed_ce) / denominator,
        "mean_l0": active_total / observations,
        "dead_feature_fraction": (D_SAE - int(fired.sum())) / D_SAE,
        "token_count": tokens.numel(),
        "intervened_token_count": observations,
    }


def measure(bundle, profile, *, assets_dir, download):
    import torch
    from safetensors import SafetensorError
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Qwen eligibility requires a CUDA GPU with native BF16 support")
    root = (assets_dir or Path.home() / ".cache" / "aurelius" / "sae-preflight") / profile["id"]
    model_path = _model_dir(root, profile["model_files"], download=download)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    if tokenizer.bos_token_id is not None or tokenizer.eos_token_id is None:
        raise ValueError("Qwen tokenizer special-token identity mismatch")
    special_ids = {tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id} - {None}
    ids = _sample_tokens(root, profile["sample"], tokenizer, download=download)

    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.rnn.fp32_precision = "ieee"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda"},
            attn_implementation="eager",
        )
        .eval()
        .requires_grad_(False)
    )
    if (
        type(model).__name__ != "Qwen2ForCausalLM"
        or model.config.hidden_size != D_IN
        or len(model.model.layers) != 28
    ):
        raise ValueError("Qwen model or layer identity mismatch")
    try:
        sae = ThresholdSAE(load_file(str(bundle / WEIGHTS_FILENAME), device="cuda"))
    except SafetensorError as exc:
        raise ValueError("unable to load the local Qwen checkpoint") from exc
    tokens = torch.tensor(ids, device="cuda").reshape(-1, profile["context_tokens"])
    with torch.no_grad():
        return score(
            model,
            model.model.layers[LAYER],
            sae,
            tokens,
            batch_sequences=profile["batch_sequences"],
            special_ids=special_ids,
        )
