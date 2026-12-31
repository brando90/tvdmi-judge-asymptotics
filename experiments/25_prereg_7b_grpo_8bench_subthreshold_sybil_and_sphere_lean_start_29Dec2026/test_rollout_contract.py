"""Pre-run checks on literal token IDs. No weights, samples, labels or inference."""
import pytest

from run_exp25_qwen7b_grpo import aggregate_seeds, completion_masks, rollout_settings


def test_qwen_defaults_overridden_for_every_path():
    settings = rollout_settings([151645, 151643], 151645, 151643)
    assert settings == dict(do_sample=True, num_beams=1, max_new_tokens=28, top_p=1.0,
                            top_k=0, temperature=1.0, repetition_penalty=1.0,
                            eos_token_id=[151645, 151643], pad_token_id=151643)
    assert rollout_settings(151645, 151645, 151643)["eos_token_id"] == [151645]
    with pytest.raises(ValueError):
        rollout_settings([151643], 151645, 151643)


def test_loss_includes_exactly_one_stop_even_if_padding_is_a_stop():
    torch = pytest.importorskip("torch")
    ids = torch.tensor([[5, 151645, 151643], [151643, 151643, 151643],
                        [7, 8, 9], [6, 151643, 151643]])
    loss, text = completion_masks(ids, [151645, 151643])
    assert loss.tolist() == [[1, 1, 0], [1, 0, 0], [1, 1, 1], [1, 1, 0]]
    assert text.tolist() == [[1, 0, 0], [0, 0, 0], [1, 1, 1], [1, 0, 0]]


def test_reject_partial_or_repeated_seeds_before_reading_outputs(tmp_path):
    for seeds in ([42], [42, 42, 2026]):
        with pytest.raises(ValueError, match="three registered"):
            aggregate_seeds(tmp_path, seeds)


def test_paired_keys_and_summary_contract():
    """Use constant placeholders only. This never calls the statistical analysis."""
    import pandas as pd
    from run_exp25_qwen7b_grpo import ALL_POLICIES, SEEDS_DEFAULT, validate_receipts
    idx = pd.MultiIndex.from_product([SEEDS_DEFAULT, ALL_POLICIES, range(200)],
                                     names=["seed", "policy", "prompt_idx"])
    records = idx.to_frame(index=False).assign(gold_prob=0.0, gold_win=0.0)
    summaries = records[["seed", "policy"]].drop_duplicates().assign(gold_winrate=0.0)
    config = rollout_settings([151645, 151643], 151645, 151643)
    meta = [dict(seed=s, rollout_settings=config, test_prefix_sha256="fixture") for s in SEEDS_DEFAULT]
    validate_receipts(records, summaries, meta)
    broken = records.copy()
    broken.loc[0, "prompt_idx"] = 1
    with pytest.raises(ValueError, match="one record"):
        validate_receipts(broken, summaries, meta)
    with pytest.raises(ValueError, match="summary"):
        validate_receipts(records, summaries.assign(gold_winrate=1.0), meta)
    meta[0]["test_prefix_sha256"] = "different"
    with pytest.raises(ValueError, match="Unmatched"):
        validate_receipts(records, summaries, meta)


def test_scoring_preserves_order_loss_and_gradients():
    from contextlib import contextmanager
    from types import SimpleNamespace

    from run_exp25_qwen7b_grpo import score_sequences

    torch = pytest.importorskip("torch")

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.delta = torch.nn.Parameter(torch.randn(11, 11))
            self.active = True

        @contextmanager
        def disable_adapter(self):
            self.active = False
            try:
                yield
            finally:
                self.active = True

        def forward(self, input_ids, attention_mask, position_ids, use_cache=False):
            logits = self.delta[input_ids] * position_ids[..., None] * attention_mask[..., None]
            return SimpleNamespace(logits=logits if self.active else torch.zeros_like(logits))

    torch.manual_seed(55)
    model = Toy()
    ids = torch.randint(0, 11, (24, 9))
    mask = torch.ones_like(ids)
    mask[::3, :2] = 0
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    dense = model(ids, mask, pos).logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    weights = torch.randn_like(dense)
    (dense * weights).mean().backward()
    grad = model.delta.grad.clone()
    model.zero_grad()
    scores = score_sequences(model, ids, mask, False)
    base = score_sequences(model, ids, mask, True)
    assert not base.requires_grad and model.active
    torch.testing.assert_close(base, torch.full_like(base, -torch.tensor(11.).log().item()))
    torch.testing.assert_close(scores, dense)
    (scores * weights).mean().backward()
    torch.testing.assert_close(model.delta.grad, grad)
    with torch.no_grad():
        torch.testing.assert_close(score_sequences(model, ids, mask, False, rows=5), dense)
