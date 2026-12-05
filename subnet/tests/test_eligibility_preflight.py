import math
from types import SimpleNamespace

import pytest

from subnet.lanes.interp_sae.eligibility import gate_result


@pytest.mark.parametrize(
    "cutoff,bound,direction",
    [
        ({"minimum": 0.36}, 0.36, -math.inf),
        ({"minimum": 40, "maximum": 958.6038876678876}, 40, -math.inf),
        ({"minimum": 40, "maximum": 958.6038876678876}, 958.6038876678876, math.inf),
        ({"maximum": 0.5}, 0.5, math.inf),
    ],
)
def test_public_gate_boundary_is_inclusive(cutoff, bound, direction):
    assert gate_result(bound, cutoff)["meets_public_cutoff"]
    assert not gate_result(math.nextafter(bound, direction), cutoff)["meets_public_cutoff"]


def test_exported_threshold_controls_masked_activation_counts(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    from subnet.lanes.interp_sae import qwen_preflight

    weights = {
        "encoder.weight": torch.tensor([[1.0], [2.0], [3.0]]),
        "encoder.bias": torch.tensor([0.0, 0.0, 0.0]),
        "decoder.weight": torch.tensor([[0.0, 0.25, 0.5]]),
        "b_dec": torch.tensor([1.0]),
        "threshold": torch.tensor(1.0),
        "k": torch.tensor(1, dtype=torch.int32),
    }
    path = tmp_path / "sae_weights.safetensors"
    monkeypatch.setattr(qwen_preflight, "D_SAE", 3)

    class Model:
        layer = torch.nn.Identity()

        def __call__(self, *, input_ids, labels, use_cache):
            assert input_ids is labels
            assert not use_cache
            residual = self.layer(torch.tensor([[[2.0], [3.0], [2.0]]]).bfloat16())
            # The only residual changed by either intervention is the first token.
            assert residual[0, 1:].flatten().tolist() == [3.0, 2.0]
            return SimpleNamespace(loss=(2 - residual[0, 0, 0].float()).square())

    def measure():
        save_file(weights, path)
        sae = qwen_preflight.ThresholdSAE(load_file(path))
        model = Model()
        return qwen_preflight.score(
            model,
            model.layer,
            sae,
            torch.tensor([[1, 2, 3]]),
            batch_sequences=1,
            special_ids={2, 3},
        )

    kept = measure()
    assert kept == {
        "mean_l0": 2.0,
        "dead_feature_fraction": 1 / 3,
        "reconstruction": 0.75,
        "token_count": 3,
        "intervened_token_count": 1,
    }
    weights["k"] = torch.tensor(3, dtype=torch.int32)
    assert measure() == kept
    weights["threshold"] = torch.tensor(2.0)
    changed = measure()
    assert changed["mean_l0"] == 1.0
    assert changed["dead_feature_fraction"] == 2 / 3
    assert changed["reconstruction"] != kept["reconstruction"]
