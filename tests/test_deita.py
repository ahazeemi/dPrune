import numpy as np
import pytest
import torch
from datasets import Dataset
from transformers import GPT2Config, GPT2LMHeadModel

from dprune import DeitaScorer, PruningPipeline, ReprFilterPruner
from dprune.scorers.instruction import DEITA_COMPLEXITY_PROMPT, DEITA_QUALITY_PROMPT


class CharTokenizer:
    """Byte-level tokenizer that, like Llama's, puts a boundary token first."""

    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[3] + [4 + ord(c) % 124 for c in t] for t in texts]}


DIGIT_IDS = [4 + ord(c) for c in "123456"]


def _model(seed):
    torch.manual_seed(seed)
    config = GPT2Config(vocab_size=128, n_positions=512, n_embd=32, n_layer=2, n_head=2)
    return GPT2LMHeadModel(config).eval()


@pytest.fixture(scope="module")
def models():
    return _model(0), _model(1)


def _dataset():
    return Dataset.from_dict({
        "instruction": ["Say hi.", "Add the numbers.", "Name a color."],
        "input": ["", "2 and 3", ""],
        "output": ["hi", "5", "Blue is a color."],
    })


def _reference(model, prompt):
    """One prompt at a time, as in the official code."""
    ids = [1] + CharTokenizer()([prompt])["input_ids"][0]
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0, -1]
    probs = torch.softmax(logits[DIGIT_IDS], dim=0).numpy()
    return float((probs * np.arange(1, 7)).sum())


def _complexity(model, q):
    return _reference(model, DEITA_COMPLEXITY_PROMPT.format(instruction=q))


def _quality(model, q, a):
    return _reference(model, DEITA_QUALITY_PROMPT.format(instruction=q, output=a))


def test_deita_matches_reference(models):
    cm, qm = models
    scored = DeitaScorer(CharTokenizer(), cm, qm, batch_size=2).score(_dataset())
    pairs = [
        ("Say hi.", "hi"),
        ("Add the numbers.\n2 and 3", "5"),
        ("Name a color.", "Blue is a color."),
    ]
    c = [_complexity(cm, q) for q, _ in pairs]
    q = [_quality(qm, q, a) for q, a in pairs]
    np.testing.assert_allclose(scored["complexity_score"], c, rtol=1e-4)
    np.testing.assert_allclose(scored["quality_score"], q, rtol=1e-4)
    np.testing.assert_allclose(scored["score"], np.multiply(c, q), rtol=1e-4)


def test_deita_two_passes_equal_one(models):
    cm, qm = models
    both = DeitaScorer(CharTokenizer(), cm, qm).score(_dataset())
    first = DeitaScorer(CharTokenizer(), complexity_model=cm).score(_dataset())
    np.testing.assert_allclose(first["score"], first["complexity_score"])
    second = DeitaScorer(CharTokenizer(), quality_model=qm).score(first)
    np.testing.assert_allclose(second["score"], both["score"], rtol=1e-5)


@pytest.mark.parametrize("role,text,user,bot", [
    ("role", "content", "user", "assistant"),
    ("from", "value", "human", "gpt"),
])
def test_deita_conversations(models, role, text, user, bot):
    cm, qm = models
    ds = Dataset.from_dict({"messages": [
        [{role: "system", text: "Be nice."}, {role: user, text: "Hi"},
         {role: bot, text: "Hello"}, {role: user, text: "Bye"}],
        [{role: user, text: "2+2?"}, {role: bot, text: "4"}],
        [{role: "system", text: "No turns."}],
    ]})
    kwargs = dict(conversation_column="messages", batch_size=2)
    scored = DeitaScorer(CharTokenizer(), cm, qm, **kwargs).score(ds)
    assert [len(x) for x in scored["quality_score"]] == [2, 1, 0]
    expected = [
        _complexity(cm, "Hi") * _quality(qm, "Hi", "Hello")
        + _complexity(cm, "Bye") * _quality(qm, "Bye", ""),
        _complexity(cm, "2+2?") * _quality(qm, "2+2?", "4"),
        0.0,
    ]
    np.testing.assert_allclose(scored["score"], expected, rtol=1e-4)

    first = DeitaScorer(CharTokenizer(), complexity_model=cm, **kwargs).score(ds)
    second = DeitaScorer(CharTokenizer(), quality_model=qm, **kwargs).score(first)
    np.testing.assert_allclose(second["score"], expected, rtol=1e-4)


def test_deita_truncation_keeps_the_question(models):
    cm, _ = models
    seen = []

    def record(module, args, kwargs):
        seen.append(kwargs["input_ids"])

    handle = cm.register_forward_pre_hook(record, with_kwargs=True)
    try:
        ds = Dataset.from_dict({"instruction": ["x" * 1000]})
        scored = DeitaScorer(CharTokenizer(), cm, max_length=200).score(ds)
    finally:
        handle.remove()
    assert seen[0].shape == (1, 200)
    tail = CharTokenizer()(["##Complexity: "])["input_ids"][0][1:]
    assert seen[0][0, -len(tail):].tolist() == tail
    assert 1 <= scored["score"][0] <= 6


def test_deita_validation(models):
    cm, qm = models
    with pytest.raises(ValueError):
        DeitaScorer(CharTokenizer())
    with pytest.raises(ValueError):
        DeitaScorer(CharTokenizer(), cm, score_token_ids=[1, 2, 3])
    with pytest.raises(ValueError):
        DeitaScorer(CharTokenizer(), cm, max_length=8)
    no_response = Dataset.from_dict({"instruction": ["a"]})
    with pytest.raises(ValueError):
        DeitaScorer(CharTokenizer(), quality_model=qm).score(no_response)


def _scored(scores, emb=None):
    data = {"id": list(range(len(scores))), "score": scores}
    if emb is not None:
        data["embedding"] = emb
    return Dataset.from_dict(data)


def test_repr_filter_skips_redundant_examples():
    # 0 and 1 are near-duplicates, as are 2 and 3.
    emb = [[1.0, 0.0], [5.0, 0.01], [0.0, 1.0], [0.01, 3.0]]
    ds = _scored([1.0, 4.0, 3.0, 2.0], emb)
    assert ReprFilterPruner(k=2).prune(ds)["id"] == [1, 2]
    assert ReprFilterPruner(k=0.25).prune(ds)["id"] == [1]
    assert ReprFilterPruner().prune(ds)["id"] == [1, 2]
    assert ReprFilterPruner(k=0).prune(ds)["id"] == []
    assert ReprFilterPruner(k=3, threshold=1.0).prune(ds)["id"] == [1, 2, 3]
    with pytest.warns(UserWarning, match="Only 2 of the 4"):
        assert ReprFilterPruner(k=4).prune(ds)["id"] == [1, 2]


@pytest.mark.parametrize("batch_size", [1, 7, 64, 1000])
@pytest.mark.parametrize("k", [None, 20])
def test_repr_filter_matches_naive_greedy(batch_size, k):
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(200, 4))
    scores = rng.normal(size=200)
    unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    kept = []
    for i in np.argsort(-scores):
        if all(unit[i] @ unit[j] <= 0.8 for j in kept):
            kept.append(int(i))
    assert 20 < len(kept) < 200
    pruner = ReprFilterPruner(k=k, threshold=0.8, batch_size=batch_size)
    pruned = pruner.prune(_scored(scores.tolist()), embeddings=emb)
    assert pruned["id"] == sorted(kept[:k])


def test_repr_filter_nan_and_zero_vectors():
    ds = _scored([float("nan"), 1.0, 2.0], [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    assert ReprFilterPruner().prune(ds)["id"] == [1, 2]


def test_repr_filter_validation():
    for kwargs in ({"threshold": 1.5}, {"k": 1.5}, {"k": -1}, {"batch_size": 0}):
        with pytest.raises(ValueError):
            ReprFilterPruner(**kwargs)
    with pytest.raises(ValueError):
        ReprFilterPruner(k=1).prune(_scored([1.0, 2.0]))
    with pytest.raises(ValueError):
        ReprFilterPruner(k=1).prune(_scored([1.0, 2.0]), embeddings=[[1.0]])


def test_deita_pipeline(models):
    cm, qm = models
    ds = _dataset().add_column("embedding", [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    pipeline = PruningPipeline(DeitaScorer(CharTokenizer(), cm, qm), ReprFilterPruner(k=2))
    assert len(pipeline.run(ds)) == 2
