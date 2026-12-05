import pytest
import numpy as np
from unittest.mock import Mock, MagicMock
from datasets import Dataset
from dprune.callbacks import ForgettingCallback

@pytest.fixture
def mock_trainer():
    """Mocks the Trainer class."""
    trainer = MagicMock()
    # Mock dataset
    trainer.train_dataset = Dataset.from_dict({
        'text': ['a', 'b', 'c', 'd'],
        'label': [0, 1, 0, 1]
    })
    return trainer

def test_forgetting_callback_on_epoch_end(mock_trainer):
    callback = ForgettingCallback()
    # Set the trainer on the callback (as done in real usage)
    callback.trainer = mock_trainer
    
    # --- Epoch 1: two correct, two incorrect ---
    mock_trainer.predict.return_value = Mock(
        predictions=np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.7, 0.3]]), # preds: 0, 1, 0, 0
        label_ids=np.array([0, 1, 0, 1]) # labels: 0, 1, 0, 1
    )
    # Expected learning events: 1, 1, 1, 0 (correct, correct, correct, incorrect)
    callback.on_epoch_end(args=None, state=None, control=None)
    
    assert callback.learning_events[0] == [1]
    assert callback.learning_events[1] == [1]
    assert callback.learning_events[2] == [1]
    assert callback.learning_events[3] == [0]

    # --- Epoch 2: one is forgotten ---
    mock_trainer.predict.return_value = Mock(
        predictions=np.array([[0.1, 0.9], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]]), # preds: 1, 1, 0, 1
        label_ids=np.array([0, 1, 0, 1]) # labels: 0, 1, 0, 1
    )
    # Expected learning events for example 0: [1, 0] (forgotten)
    callback.on_epoch_end(args=None, state=None, control=None)

    assert callback.learning_events[0] == [1, 0]
    assert callback.learning_events[1] == [1, 1]
    assert callback.learning_events[2] == [1, 1]
    assert callback.learning_events[3] == [0, 1]


def test_calculate_forgetting_scores():
    callback = ForgettingCallback()
    # Mock learning events manually
    callback.learning_events = {
        0: [1, 0, 1], # Forgotten once
        1: [0, 1, 1], # Never forgotten
        2: [1, 1, 1], # Never forgotten
        3: [1, 0, 0], # Forgotten once
        4: [0, 0, 0], # Never learned
        5: [1, 0, 1, 0, 1] # Forgotten twice
    }
    
    scores = callback.calculate_forgetting_scores()
    
    assert scores == [1, 0, 0, 1, 0, 2] 

def test_data_maps_callback_and_scorer(mock_trainer):
    from dprune.callbacks import DataMapsCallback
    from dprune.scorers import DataMapsScorer
    cb = DataMapsCallback()
    cb.trainer = mock_trainer
    labels = np.array([0, 1, 0, 1])
    # Logits giving gold prob ~ [0.5->high, ...]; example 0 flips between epochs
    for logits in ([[5, -5], [-5, 5], [5, -5], [0, 0]], [[-5, 5], [-5, 5], [5, -5], [0, 0]]):
        mock_trainer.predict.return_value = Mock(predictions=np.array(logits, dtype=float), label_ids=labels)
        cb.on_epoch_end(args=None, state=None, control=None)
    stats = cb.calculate_statistics()
    assert stats["variability"][0] > 0.4
    assert stats["variability"][1] < 1e-6
    assert abs(stats["confidence"][3] - 0.5) < 1e-6
    assert stats["correctness"][0] == 0.5

    ds = mock_trainer.train_dataset
    scored = DataMapsScorer(cb, metric="variability").score(ds)
    assert scored["score"] == scored["variability"]
    assert {"confidence", "correctness"} <= set(scored.column_names)
    with pytest.raises(ValueError):
        DataMapsScorer(cb, metric="bogus")
    with pytest.raises(ValueError):
        DataMapsScorer(cb).score(ds.select(range(2)))


def test_aum_callback_and_scorer(mock_trainer):
    from dprune.callbacks import AUMCallback
    from dprune.scorers import AUMScorer
    cb = AUMCallback()
    cb.trainer = mock_trainer
    labels = np.array([0, 1, 0, 1])
    epochs = (
        [[3.0, 1.0], [0.0, 2.0], [-1.0, 1.0], [0.0, 0.0]],
        [[5.0, 1.0], [0.0, 4.0], [-3.0, 1.0], [1.0, 0.0]],
    )
    for logits in epochs:
        mock_trainer.predict.return_value = Mock(predictions=np.array(logits), label_ids=labels)
        cb.on_epoch_end(args=None, state=None, control=None)

    aum = cb.calculate_aum()
    assert aum == pytest.approx([3.0, 3.0, -3.0, -0.5])

    scored = AUMScorer(cb).score(mock_trainer.train_dataset)
    assert scored["score"] == pytest.approx(aum)
    assert "is_mislabeled" not in scored.column_names
    with pytest.raises(ValueError):
        AUMScorer(cb).score(mock_trainer.train_dataset.select(range(2)))
    with pytest.raises(ValueError):
        AUMScorer(cb, percentile=101)


def test_aum_margins_multiclass():
    from dprune.callbacks import AUMCallback
    logits = np.array([[1.0, 5.0, 2.0], [4.0, 0.0, 3.0]])
    # Row 0, gold 1: 5 - 2 = 3. Row 1, gold 2: 3 - 4 = -1.
    assert AUMCallback.compute_margins(logits, np.array([1, 2])).tolist() == [3.0, -1.0]


def test_aum_threshold_samples_end_to_end():
    from dprune.callbacks import AUMCallback
    from dprune.scorers import AUMScorer, add_aum_threshold_samples

    ds = Dataset.from_dict({"text": [str(i) for i in range(12)], "label": [i % 2 for i in range(12)]})
    thr_ds = add_aum_threshold_samples(ds, num_classes=2, seed=0)
    is_thr = np.array(thr_ds["is_threshold_sample"])
    assert is_thr.sum() == 4  # round(12 / 3)
    assert set(np.array(thr_ds["label"])[is_thr]) == {2}
    assert thr_ds["original_label"] == ds["label"]
    assert np.array_equal(np.array(thr_ds["label"])[~is_thr], np.array(ds["label"])[~is_thr])

    # Second, disjoint set of threshold samples.
    first = np.flatnonzero(is_thr).tolist()
    second = add_aum_threshold_samples(ds, num_classes=2, seed=1, exclude_indices=first)
    assert not set(first) & set(np.flatnonzero(second["is_threshold_sample"]).tolist())

    # Threshold samples get AUM in [-2, -1]; example 0 (if real) is "mislabeled" at -1.5.
    cb = AUMCallback()
    thr_idx = np.flatnonzero(is_thr)
    real_idx = np.flatnonzero(~is_thr)
    aum = {}
    for j, i in enumerate(thr_idx):
        aum[int(i)] = -2.0 + j / (len(thr_idx) - 1)
    for j, i in enumerate(real_idx):
        aum[int(i)] = 2.0 + j
    noisy = int(real_idx[0])
    aum[noisy] = -1.5
    cb.margins = {i: [v] for i, v in aum.items()}

    scorer = AUMScorer(cb, threshold_column="is_threshold_sample", percentile=99)
    scored = scorer.score(thr_ds)
    assert -1.1 < scorer.threshold_ <= -1.0
    flagged = np.flatnonzero(scored["is_mislabeled"]).tolist()
    assert flagged == [noisy]

    clean = scorer.prune_mislabeled(scored)
    assert len(clean) == len(real_idx) - 1
    assert not any(clean["is_threshold_sample"])

    with pytest.raises(ValueError):
        AUMScorer(cb).prune_mislabeled(scored)
    with pytest.raises(ValueError):
        add_aum_threshold_samples(ds, num_classes=2, fraction=1.5)
