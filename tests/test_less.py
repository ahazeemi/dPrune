import numpy as np
import pytest
import torch
from datasets import Dataset
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments

from dprune import (
    LESSCallback,
    LESSCheckpoint,
    LESSScorer,
    PruningPipeline,
    TopKPruner,
)

TEMPLATE = "Q: {instruction}\nA:"


class CharTokenizer:
    """Minimal byte-level tokenizer so the tests need no downloads."""

    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[3 + (ord(c) % 120) for c in t] for t in texts]}


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=128, n_positions=128, n_embd=16, n_layer=1, n_head=2)
    return GPT2LMHeadModel(config).eval()


POOL = [
    ("Add 2 and 3.", "5"),
    ("Name a color.", "Blue is a color."),
    ("Translate 'cat'.", "chat"),
    ("Say hi.", "hi"),
]
TARGET = [("Add 4 and 4.", "8"), ("Name a fruit.", "An apple.")]


def _dataset(pairs, **extra):
    return Dataset.from_dict(
        {"instruction": [p[0] for p in pairs], "output": [p[1] for p in pairs], **extra}
    )


def _scorer(model, target=None, **kwargs):
    kwargs.setdefault("prompt_template", TEMPLATE)
    kwargs.setdefault("proj_dim", None)
    return LESSScorer(model, CharTokenizer(), target or _dataset(TARGET), **kwargs)


def _reference_grads(model, pair):
    """Per-parameter gradients using the Hugging Face loss with masked labels."""
    tok = CharTokenizer()
    prompt, response = tok([TEMPLATE.format(instruction=pair[0]), pair[1]])["input_ids"]
    ids = torch.tensor([[1] + prompt + response + [2]])
    labels = ids.clone()
    labels[0, : 1 + len(prompt)] = -100
    model.zero_grad()
    model(input_ids=ids, labels=labels).loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad()
    return grads


def _flat(grads):
    return torch.cat([g.reshape(-1) for g in grads.values()])


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def test_matches_reference_sgd(model):
    scored = _scorer(model).score(_dataset(POOL))
    targets = [_flat(_reference_grads(model, z)) for z in TARGET]
    for pair, score in zip(POOL, scored["score"]):
        g = _flat(_reference_grads(model, pair))
        assert score == pytest.approx(np.mean([_cos(g, t) for t in targets]), abs=1e-4)


def _make_checkpoint(model, seed, lr):
    gen = torch.Generator().manual_seed(seed)

    def rand(p, scale):
        return scale * torch.randn(p.shape, generator=gen)

    named = dict(model.named_parameters())
    return LESSCheckpoint(
        params={n: p.detach() + rand(p, 0.05) for n, p in named.items()},
        learning_rate=lr,
        exp_avg={n: rand(p, 1e-2) for n, p in named.items()},
        exp_avg_sq={n: rand(p, 1e-2) ** 2 for n, p in named.items()},
    )


def test_matches_reference_adam_checkpoints(model):
    ckpts = [_make_checkpoint(model, 1, 3e-4), _make_checkpoint(model, 2, 1e-4)]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.train()
    scored = _scorer(model, checkpoints=ckpts).score(_dataset(POOL))

    # The model is left as it was found.
    assert model.training
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n])

    model.eval()
    expected = np.zeros(len(POOL))
    for ckpt, weight in zip(ckpts, (0.75, 0.25)):
        model.load_state_dict(ckpt.params, strict=False)
        model.tie_weights()
        targets = [_flat(_reference_grads(model, z)) for z in TARGET]
        for i, pair in enumerate(POOL):
            update = {}
            for n, g in _reference_grads(model, pair).items():
                m = 0.9 * ckpt.exp_avg[n] + 0.1 * g
                v = 0.999 * ckpt.exp_avg_sq[n] + 0.001 * g**2
                update[n] = m / torch.sqrt(v + 1e-8)
            expected[i] += weight * np.mean([_cos(_flat(update), t) for t in targets])
    np.testing.assert_allclose(scored["score"], expected, atol=1e-4)


def test_projection_approximates_full_gradients(model):
    pool = _dataset(POOL)
    exact = _scorer(model).score(pool)["score"]
    a = _scorer(model, proj_dim=2048, seed=0).score(pool)["score"]
    b = _scorer(model, proj_dim=2048, seed=0).score(pool)["score"]
    np.testing.assert_allclose(a, exact, atol=0.15)
    assert a == b
    assert not np.allclose(a, exact, atol=1e-9)


def test_target_example_scores_one_and_groups_take_max(model):
    pool = _dataset(POOL)
    single = [
        _scorer(model, target=_dataset([z])).score(pool)["score"] for z in TARGET
    ]
    grouped = _scorer(
        model, target=_dataset(TARGET, task=["math", "words"]), target_group_column="task"
    ).score(pool)["score"]
    np.testing.assert_allclose(grouped, np.max(single, axis=0), atol=1e-5)

    own = _scorer(model, target=_dataset([POOL[2]]))
    selected = PruningPipeline(scorer=own, pruner=TopKPruner(k=1)).run(pool)
    assert selected["output"][0] == "chat"
    assert selected["score"][0] == pytest.approx(1.0, abs=1e-4)


def test_only_trainable_and_filtered_params_used(model):
    pool = _dataset(POOL)
    filtered = _scorer(model, param_filter=lambda n: "mlp" in n).score(pool)["score"]
    full = _scorer(model).score(pool)["score"]
    for n, p in model.named_parameters():
        p.requires_grad_("mlp" in n)
    frozen = _scorer(model).score(pool)["score"]
    np.testing.assert_allclose(filtered, frozen, atol=1e-6)
    assert not np.allclose(filtered, full, atol=1e-4)


def test_empty_response_and_long_example(model):
    pool = _dataset([("Say nothing.", ""), ("x" * 300, "y" * 300), ("z" * 300, "ok")])
    scores = _scorer(model, max_length=64).score(pool)["score"]
    assert scores[0] == 0.0
    assert all(np.isfinite(scores)) and scores[1] != 0.0 and scores[2] != 0.0


def test_callback_records_checkpoints_for_scorer(model, tmp_path):
    rows = [CharTokenizer()([q + a])["input_ids"][0][:8] for q, a in POOL]
    train = Dataset.from_dict({"input_ids": rows, "labels": rows})
    args = TrainingArguments(
        output_dir=str(tmp_path),
        num_train_epochs=2,
        per_device_train_batch_size=2,
        learning_rate=1e-3,
        save_strategy="no",
        report_to="none",
    )
    callback = LESSCallback()
    Trainer(model=model, args=args, train_dataset=train, callbacks=[callback]).train()

    assert len(callback.checkpoints) == 2
    first, last = callback.checkpoints
    # Linear decay over 4 steps: 1, 0.75 | 0.5, 0.25 (times 1e-3).
    assert first.learning_rate == pytest.approx(0.875e-3)
    assert last.learning_rate == pytest.approx(0.375e-3)
    names = {n for n, _ in model.named_parameters()}
    assert set(last.params) == set(last.exp_avg) == set(last.exp_avg_sq) == names
    for n, p in model.named_parameters():
        assert torch.equal(last.params[n], p.detach().cpu())
    assert any(not torch.equal(first.params[n], last.params[n]) for n in names)

    scored = _scorer(model, checkpoints=callback.checkpoints, proj_dim=1024).score(
        _dataset(POOL)
    )
    assert np.all(np.isfinite(scored["score"])) and len(set(scored["score"])) > 1


def test_validation(model):
    with pytest.raises(ValueError, match="checkpoints is empty"):
        _scorer(model, checkpoints=[])
    with pytest.raises(ValueError, match="proj_dim"):
        _scorer(model, proj_dim=0)
    with pytest.raises(ValueError, match="no column"):
        _scorer(model, target_group_column="task")
    with pytest.raises(ValueError, match="not all zero"):
        _scorer(model, checkpoints=[LESSCheckpoint(params={}, learning_rate=0.0)])
    with pytest.raises(ValueError, match="missing parameter"):
        _scorer(model, checkpoints=[LESSCheckpoint(params={})]).score(_dataset(POOL))
    with pytest.raises(ValueError, match="missing column"):
        _scorer(model).score(Dataset.from_dict({"instruction": ["a"]}))
    with pytest.raises(ValueError, match="non-empty response"):
        _scorer(model, target=_dataset([("a", "")])).score(_dataset(POOL))
    with pytest.raises(ValueError, match="no trainable"):
        _scorer(model, param_filter=lambda n: False).score(_dataset(POOL))
