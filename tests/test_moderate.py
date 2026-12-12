import math

import numpy as np
import pytest
from datasets import Dataset

from dprune import ModeratePruner, ModerateScorer, PruningPipeline


def _dataset():
    """Two classes; within each, distance to the class centre grows with the index."""
    emb, labels, texts = [], [], []
    for c, centre in enumerate([0.0, 100.0]):
        for i in range(10):
            sign = 1 if i % 2 == 0 else -1
            emb.append([centre + sign * (i + 1), 0.0])
            labels.append(c)
            texts.append(f"c{c}_{i}")
    return Dataset.from_dict({"text": texts, "label": labels, "embedding": emb})


def test_moderate_scorer_class_centre_distance():
    ds = _dataset()
    scored = ModerateScorer().score(ds)
    emb = np.asarray(ds["embedding"])
    labels = np.asarray(ds["label"])
    for c in (0, 1):
        idx = labels == c
        expected = np.linalg.norm(emb[idx] - emb[idx].mean(axis=0), axis=1)
        np.testing.assert_allclose(np.asarray(scored["score"])[idx], expected)


def test_moderate_scorer_without_labels_uses_global_centre():
    ds = _dataset()
    scored = ModerateScorer(label_column=None).score(ds)
    emb = np.asarray(ds["embedding"])
    expected = np.linalg.norm(emb - emb.mean(axis=0), axis=1)
    np.testing.assert_allclose(scored["score"], expected)


def test_moderate_scorer_embeddings_argument_and_errors():
    ds = _dataset()
    emb = np.asarray(ds["embedding"])
    ds = ds.remove_columns("embedding")
    scorer = ModerateScorer(embeddings=emb)
    scored = scorer.score(ds)
    assert len(scored["score"]) == len(ds)
    assert scorer.median_ == pytest.approx(float(np.median(scored["score"])))
    with pytest.raises(ValueError):
        ModerateScorer().score(ds)  # no embeddings at all
    with pytest.raises(ValueError):
        ModerateScorer(embeddings=emb[:3]).score(ds)
    with pytest.raises(ValueError):
        ModerateScorer(embeddings=emb, label_column="missing").score(ds)


def test_moderate_pruner_keeps_middle_band():
    ds = Dataset.from_dict({"score": [float(s) for s in [9, 0, 5, 3, 7, 1, 8, 2, 6, 4]]})
    pruned = ModeratePruner(k=4).prune(ds)
    assert sorted(pruned["score"]) == [3.0, 4.0, 5.0, 6.0]
    pruned = ModeratePruner(k=0.5).prune(ds)
    assert sorted(pruned["score"]) == [2.0, 3.0, 4.0, 5.0, 6.0]


def test_moderate_pruner_drops_outliers_and_easy_examples():
    ds = _dataset()
    scored = ModerateScorer().score(ds)
    pruned = ModeratePruner(k=0.4).prune(scored)
    assert len(pruned) == math.ceil(len(ds) * 0.4)
    kept = set(pruned["text"])
    for c in (0, 1):
        assert f"c{c}_0" not in kept  # closest to centre (easy)
        assert f"c{c}_9" not in kept  # farthest from centre (outlier)


def test_moderate_pruner_per_class_keeps_class_balance():
    scores = [float(i) for i in range(12)] + [100.0 + i for i in range(4)]
    labels = [0] * 12 + [1] * 4
    ds = Dataset.from_dict({"score": scores, "label": labels})
    # Global band would take only class-0 examples.
    assert set(ModeratePruner(k=4).prune(ds)["label"]) == {0}
    pruned = ModeratePruner(k=8, class_column="label").prune(ds)
    assert len(pruned) == 8
    kept_labels = list(pruned["label"])
    assert kept_labels.count(0) == 6 and kept_labels.count(1) == 2
    assert sorted(s for s, l in zip(pruned["score"], pruned["label"]) if l == 1) == [101.0, 102.0]


def test_moderate_pruner_edge_cases():
    ds = Dataset.from_dict({"score": [1.0, 2.0, 3.0], "label": [0, 0, 1]})
    assert len(ModeratePruner(k=10).prune(ds)) == 3
    assert len(ModeratePruner(k=0).prune(ds)) == 0
    with pytest.raises(ValueError):
        ModeratePruner(k=1.5).prune(ds)
    with pytest.raises(ValueError):
        ModeratePruner(k=2, class_column="missing").prune(ds)


def test_moderate_pipeline():
    ds = _dataset()
    pruned = PruningPipeline(scorer=ModerateScorer(), pruner=ModeratePruner(k=0.5)).run(ds)
    assert len(pruned) == 10
