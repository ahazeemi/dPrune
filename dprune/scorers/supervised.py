import numpy as np
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizer
from typing import Optional, Sequence, Union

from ..base import Scorer
from ..callbacks import ForgettingCallback, DataMapsCallback, AUMCallback


class CrossEntropyScorer(Scorer):
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        text_column: str,
        label_column: str,
        batch_size: int = 8,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.text_column = text_column
        self.label_column = label_column
        self.batch_size = batch_size

    def score(self, dataset: Dataset, **kwargs) -> Dataset:
        
        self.model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)

        def collate_fn(batch):
            texts = [item[self.text_column] for item in batch]
            labels = [item[self.label_column] for item in batch]
            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            inputs["labels"] = torch.tensor(labels, dtype=torch.long)
            return inputs

        data_loader = DataLoader(
            dataset, batch_size=self.batch_size, collate_fn=collate_fn
        )
        
        scores = []
        for batch in tqdm(data_loader, desc="Scoring"):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                outputs = self.model(**batch)
                loss = torch.nn.functional.cross_entropy(
                    outputs.logits, batch["labels"], reduction="none"
                )
                scores.extend(loss.cpu().numpy())

        return dataset.add_column("score", scores)


class EL2NScorer(Scorer):
    """
    Error L2-Norm (EL2N) scorer from Paul et al., 2021, "Deep Learning on a
    Data Diet: Finding Important Examples Early in Training"
    (https://arxiv.org/abs/2107.07075).

    The score of an example is the L2 norm of the difference between the
    model's predicted class probabilities and the one-hot encoded label.
    Higher scores indicate harder examples, so the paper keeps the highest
    scoring examples (e.g. with `TopKPruner`). Best results are obtained with a
    model trained for only a few epochs; scores can optionally be averaged
    over several models by passing a list of models as `model`.
    """

    def __init__(
        self,
        model: Union[PreTrainedModel, Sequence[PreTrainedModel]],
        tokenizer: PreTrainedTokenizer,
        text_column: str,
        label_column: str,
        batch_size: int = 8,
    ):
        self.models = list(model) if isinstance(model, (list, tuple)) else [model]
        if not self.models:
            raise ValueError("At least one model is required.")
        self.tokenizer = tokenizer
        self.text_column = text_column
        self.label_column = label_column
        self.batch_size = batch_size

    def score(self, dataset: Dataset, **kwargs) -> Dataset:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        def collate_fn(batch):
            texts = [item[self.text_column] for item in batch]
            labels = [item[self.label_column] for item in batch]
            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            inputs["labels"] = torch.tensor(labels, dtype=torch.long)
            return inputs

        total = None
        for model in self.models:
            model.eval()
            model.to(device)
            data_loader = DataLoader(
                dataset, batch_size=self.batch_size, collate_fn=collate_fn
            )
            scores = []
            for batch in tqdm(data_loader, desc="Scoring (EL2N)"):
                batch = {k: v.to(device) for k, v in batch.items()}
                labels = batch.pop("labels")
                with torch.no_grad():
                    logits = model(**batch).logits
                    probs = torch.softmax(logits, dim=-1)
                    one_hot = torch.nn.functional.one_hot(
                        labels, num_classes=probs.shape[-1]
                    ).to(probs.dtype)
                    scores.extend(torch.linalg.vector_norm(probs - one_hot, dim=-1).cpu().tolist())
            scores = np.asarray(scores, dtype=np.float64)
            total = scores if total is None else total + scores

        return dataset.add_column("score", (total / len(self.models)).tolist())


class ForgettingScorer(Scorer):
    """
    A Scorer that uses a ForgettingCallback to assign a "forgetting score"
    to each example. The score is the number of times an example was
    "forgotten" during training (i.e., transitioned from being classified
    correctly to incorrectly).
    """

    def __init__(self, forgetting_callback: ForgettingCallback):
        """
        Initializes the ForgettingScorer.

        Args:
            forgetting_callback (ForgettingCallback): A ForgettingCallback instance
                that has been used during a Trainer's training run.
        """
        self.callback = forgetting_callback

    def score(self, dataset: Dataset, **kwargs) -> Dataset:
        """
        Calculates and adds the forgetting scores to the dataset.
        The dataset passed here should be the same one used for training.
        """
        scores = self.callback.calculate_forgetting_scores()

        if len(scores) != len(dataset):
            raise ValueError(
                f"The number of scores from the callback ({len(scores)}) does not match "
                f"the dataset size ({len(dataset)}). Ensure the same dataset was used "
                "for training and scoring."
            )

        return dataset.add_column("score", scores)


class DataMapsScorer(Scorer):
    """
    Training-dynamics scorer from Swayamdipta et al., 2020, "Dataset
    Cartography: Mapping and Diagnosing Datasets with Training Dynamics"
    (https://arxiv.org/abs/2009.10795).

    Works with a `DataMapsCallback` used during training. Each example is
    described by its *confidence* (mean gold-label probability over epochs),
    *variability* (std of that probability) and *correctness* (fraction of
    epochs where the gold label was predicted). The `metric` argument picks
    which one becomes the `score` column:

    - "variability": keep the highest values (`TopKPruner`) to select
      "ambiguous" examples, which the paper finds best for generalization.
    - "confidence": keep the lowest values (`BottomKPruner`) for "hard-to-learn"
      examples; the highest are "easy-to-learn".
    - "correctness": fraction of epochs correctly predicted.

    All three statistics are also added as extra columns.
    """

    METRICS = ("variability", "confidence", "correctness")

    def __init__(self, data_maps_callback: DataMapsCallback, metric: str = "variability"):
        if metric not in self.METRICS:
            raise ValueError(f"metric must be one of {self.METRICS}, got {metric!r}")
        self.callback = data_maps_callback
        self.metric = metric

    def score(self, dataset: Dataset, **kwargs) -> Dataset:
        stats = self.callback.calculate_statistics()
        if len(stats["confidence"]) != len(dataset):
            raise ValueError(
                f"The number of examples recorded by the callback ({len(stats['confidence'])}) "
                f"does not match the dataset size ({len(dataset)}). Ensure the same dataset "
                "was used for training and scoring."
            )
        for name in self.METRICS:
            dataset = dataset.add_column(name, stats[name])
        return dataset.add_column("score", stats[self.metric])


class AUMScorer(Scorer):
    """
    Area Under the Margin (AUM) from Pleiss et al., NeurIPS 2020, "Identifying
    Mislabeled Data using the Area Under the Margin Ranking"
    (https://arxiv.org/abs/2001.10528).

    Works with an `AUMCallback` used during training. An example's margin is the
    logit of its assigned label minus the largest other logit; AUM is that margin
    averaged over training. Correctly labeled examples are pushed towards their
    label by their own gradient *and* by similar examples, so their AUM grows.
    Mislabeled examples are pulled the other way by similar examples, so their
    AUM stays low or negative. The score is the AUM: **low = likely mislabeled**.

    Remove suspected label noise with `ThresholdPruner(threshold, keep="above")`
    or drop the lowest fraction with `TopKPruner`.

    Picking the threshold: the paper adds *threshold samples*, a random
    `N / (c + 1)` subset whose labels are moved to a fake extra class `c`, so
    they are mislabeled by construction. Use `add_aum_threshold_samples` to build
    them (the model then needs `c + 1` output labels), train with an
    `AUMCallback`, and pass `threshold_column="is_threshold_sample"` here.
    The scorer sets `self.threshold_` to the `percentile`-th percentile of the
    threshold samples' AUM (99 in the paper), adds a boolean
    `is_mislabeled` column (`score <= threshold_`, always False for the threshold
    samples themselves) and `prune_mislabeled` drops threshold samples and
    flagged examples in one step. The paper repeats this with a second disjoint
    set of threshold samples so every example gets scored without a fake label.
    """

    def __init__(
        self,
        aum_callback: AUMCallback,
        threshold_column: Optional[str] = None,
        percentile: float = 99.0,
    ):
        if not 0.0 <= percentile <= 100.0:
            raise ValueError("percentile must be in [0, 100].")
        self.callback = aum_callback
        self.threshold_column = threshold_column
        self.percentile = percentile
        self.threshold_: Optional[float] = None

    def score(self, dataset: Dataset, **kwargs) -> Dataset:
        scores = self.callback.calculate_aum()
        if len(scores) != len(dataset):
            raise ValueError(
                f"The number of examples recorded by the callback ({len(scores)}) does not "
                f"match the dataset size ({len(dataset)}). Ensure the same dataset was used "
                "for training and scoring."
            )
        dataset = dataset.add_column("score", scores)

        if self.threshold_column is not None:
            if self.threshold_column not in dataset.column_names:
                raise ValueError(f"Column {self.threshold_column!r} not found in the dataset.")
            is_thr = np.asarray(dataset[self.threshold_column], dtype=bool)
            if not is_thr.any():
                raise ValueError("No threshold samples found; cannot compute the AUM threshold.")
            arr = np.asarray(scores, dtype=np.float64)
            self.threshold_ = float(np.percentile(arr[is_thr], self.percentile))
            flagged = (arr <= self.threshold_) & ~is_thr
            dataset = dataset.add_column("is_mislabeled", flagged.tolist())
        return dataset

    def prune_mislabeled(self, scored_dataset: Dataset) -> Dataset:
        """
        Drops the threshold samples and every example flagged `is_mislabeled`.
        Requires `score` to have been called with a `threshold_column`.
        """
        if self.threshold_ is None or "is_mislabeled" not in scored_dataset.column_names:
            raise ValueError("Call score() with a threshold_column before prune_mislabeled().")
        is_thr = scored_dataset[self.threshold_column]
        flagged = scored_dataset["is_mislabeled"]
        keep = [i for i, (t, f) in enumerate(zip(is_thr, flagged)) if not t and not f]
        return scored_dataset.select(keep)


def add_aum_threshold_samples(
    dataset: Dataset,
    num_classes: int,
    label_column: str = "label",
    fraction: Optional[float] = None,
    seed: int = 0,
    exclude_indices: Optional[Sequence[int]] = None,
) -> Dataset:
    """
    Builds AUM *threshold samples* (Pleiss et al., 2020): reassigns a random
    subset of examples to a fake extra class with index `num_classes`, so the
    model must be trained with `num_classes + 1` labels.

    Args:
        dataset: Dataset with integer labels in `[0, num_classes)`.
        num_classes: Number of real classes `c`.
        label_column: Column holding the labels.
        fraction: Fraction of examples to turn into threshold samples. Defaults
            to `1 / (c + 1)`, as in the paper.
        seed: Random seed.
        exclude_indices: Indices that must not become threshold samples, e.g. the
            ones used in a first pass, to build the paper's second disjoint set.

    Returns:
        The dataset with the modified `label_column`, the original labels in
        `original_label`, and a boolean `is_threshold_sample` column.
    """
    if num_classes < 1:
        raise ValueError("num_classes must be >= 1.")
    if fraction is None:
        fraction = 1.0 / (num_classes + 1)
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be in (0, 1).")

    n = len(dataset)
    excluded = set(int(i) for i in exclude_indices) if exclude_indices is not None else set()
    candidates = np.array([i for i in range(n) if i not in excluded], dtype=int)
    num_thr = min(int(round(fraction * n)), len(candidates))
    if num_thr < 1:
        raise ValueError("Not enough examples to create threshold samples.")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(candidates, size=num_thr, replace=False)
    is_thr = np.zeros(n, dtype=bool)
    is_thr[chosen] = True

    original = list(dataset[label_column])
    new_labels = [num_classes if t else int(l) for l, t in zip(original, is_thr)]
    dataset = dataset.add_column("original_label", original)
    dataset = dataset.add_column("is_threshold_sample", is_thr.tolist())
    dataset = dataset.remove_columns(label_column).add_column(label_column, new_labels)
    return dataset
