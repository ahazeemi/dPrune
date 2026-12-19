import numpy as np
import pytest
from datasets import Dataset

from dprune import MinHashDedupScorer, PruningPipeline, ThresholdPruner
from dprune.scorers.dedup import _shingles

BASE = "the quick brown fox jumps over the lazy dog near the river bank on a sunny afternoon in june"


@pytest.fixture
def dataset():
    texts = [
        BASE,                                                         # 0 original
        "A completely different sentence about stock markets and interest rates rising this year",
        BASE + ".",                                                   # 2 exact dup after normalisation
        BASE.replace("june", "july"),                                 # 3 near dup (one word changed)
        "Researchers trained a large language model on deduplicated web text and saw gains",
        "A completely different sentence about stock markets and interest rates rising this year!!",
        "",                                                           # 6 empty
    ]
    return Dataset.from_dict({"text": texts, "id": list(range(len(texts)))})


def test_flags_exact_and_near_duplicates(dataset):
    scorer = MinHashDedupScorer(text_column="text", threshold=0.7, num_perm=256)
    scored = scorer.score(dataset)
    dup = scored["is_duplicate"]
    assert dup == [False, False, True, True, False, True, False]
    assert scored["duplicate_cluster"][:6] == [0, 1, 0, 0, 4, 1]
    scores = np.array(scored["score"])
    assert np.all(scores[np.array(dup)] >= 0.7)
    assert np.all(scores[~np.array(dup)] == 0.0)


def test_deduplicate_and_threshold_pruner_agree(dataset):
    scorer = MinHashDedupScorer(text_column="text", threshold=0.7, num_perm=256)
    scored = scorer.score(dataset)
    a = scorer.deduplicate(scored)["id"]
    b = ThresholdPruner(threshold=scorer.threshold, keep="below").prune(scored)["id"]
    assert sorted(a) == sorted(b) == [0, 1, 4, 6]


def test_pipeline(dataset):
    scorer = MinHashDedupScorer(text_column="text", threshold=0.7, num_perm=256)
    pruned = PruningPipeline(scorer, ThresholdPruner(0.7, keep="below")).run(dataset)
    assert sorted(pruned["id"]) == [0, 1, 4, 6]


def test_keep_longest():
    ds = Dataset.from_dict({"text": ["one two three four five six", "one two three four five six seven"]})
    scorer = MinHashDedupScorer(text_column="text", threshold=0.5, ngram_size=2, num_perm=256, keep="longest")
    scored = scorer.score(ds)
    assert scored["is_duplicate"] == [True, False]
    assert scored["duplicate_cluster"] == [1, 1]


def test_high_threshold_keeps_near_duplicates(dataset):
    scored = MinHashDedupScorer(text_column="text", threshold=1.0).score(dataset)
    # Only exact (normalised) duplicates are removed at threshold 1.0.
    assert scored["is_duplicate"] == [False, False, True, False, False, True, False]


def test_jaccard_estimate_is_accurate():
    scorer = MinHashDedupScorer(text_column="text", ngram_size=1, num_perm=1024)
    a = " ".join(f"w{i}" for i in range(100))
    b = " ".join(f"w{i}" for i in range(50, 150))  # true Jaccard = 50 / 150
    est = (scorer.signature(a) == scorer.signature(b)).mean()
    assert abs(est - 1 / 3) < 0.05


def test_deterministic_and_seeded(dataset):
    s1 = MinHashDedupScorer("text", seed=1).signature(BASE)
    s2 = MinHashDedupScorer("text", seed=1).signature(BASE)
    s3 = MinHashDedupScorer("text", seed=2).signature(BASE)
    assert np.array_equal(s1, s2)
    assert not np.array_equal(s1, s3)


def test_many_exact_duplicates_scale():
    ds = Dataset.from_dict({"text": [BASE] * 500 + ["unique text number %d here" % i for i in range(50)]})
    scored = MinHashDedupScorer("text").score(ds)
    assert sum(scored["is_duplicate"]) == 499


def test_char_shingles_and_custom_tokenizer():
    assert _shingles("abcd", 3, "char", True) == {"abc", "bcd"}
    assert _shingles("Hi", 5, "word", True) == {"hi"}
    scorer = MinHashDedupScorer("text", tokenizer=lambda t: set(t.split()), threshold=0.9)
    ds = Dataset.from_dict({"text": ["b a c", "a b c", "x y z"]})
    assert scorer.score(ds)["is_duplicate"] == [False, True, False]


def test_auto_bands_below_threshold():
    s = MinHashDedupScorer("text", threshold=0.8, num_perm=128)
    r = s.rows_per_band
    assert s.num_bands * r == 128
    assert (1 / s.num_bands) ** (1 / r) <= 0.8


def test_validation(dataset):
    with pytest.raises(ValueError):
        MinHashDedupScorer("text", threshold=0.0)
    with pytest.raises(ValueError):
        MinHashDedupScorer("text", num_perm=128, num_bands=3)
    with pytest.raises(ValueError):
        MinHashDedupScorer("text", unit="byte")
    with pytest.raises(ValueError):
        MinHashDedupScorer("text", keep="last")
    with pytest.raises(ValueError):
        MinHashDedupScorer("missing").score(dataset)
    with pytest.raises(ValueError):
        MinHashDedupScorer("text").deduplicate(dataset)
