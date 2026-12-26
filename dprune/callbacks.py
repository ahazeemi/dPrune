import numpy as np
from typing import List, Optional
from transformers import TrainerCallback, TrainingArguments, TrainerState, TrainerControl, Trainer

from .scorers.instruction import LESSCheckpoint


class ForgettingCallback(TrainerCallback):
    """
    A TrainerCallback to record learning events during training to later
    calculate forgetting scores.

    An example is "forgotten" if it is misclassified at an epoch after having
    been correctly classified in a previous epoch.

    Usage:
        callback = ForgettingCallback()
        trainer = Trainer(..., callbacks=[callback])
        callback.trainer = trainer
        trainer.train()
        scores = callback.calculate_forgetting_scores()
    """

    def __init__(self):
        self.learning_events = {}
        self.trainer: Optional[Trainer] = None

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        At the end of each epoch, get predictions for the entire training set
        and record whether each example was classified correctly.
        """
        if self.trainer is None or self.trainer.train_dataset is None:
            return

        # This can be computationally expensive on large datasets.
        predictions = self.trainer.predict(self.trainer.train_dataset)
  
        if predictions.predictions is None or predictions.label_ids is None:
            return

        predicted_labels = np.argmax(predictions.predictions, axis=1)
        true_labels = predictions.label_ids

        for i, (pred, true) in enumerate(zip(predicted_labels, true_labels)):
            if i not in self.learning_events:
                self.learning_events[i] = []
            self.learning_events[i].append(1 if pred == true else 0)

    def calculate_forgetting_scores(self) -> List[int]:
        """
        Calculates the forgetting score for each example based on the
        recorded learning events.
        """
        if not self.learning_events:
            return []

        max_index = max(self.learning_events.keys())
        forgetting_scores = [0] * (max_index + 1)

        for i, events in self.learning_events.items():
            if len(events) < 2:
                continue

            # A transition from correct (1) to incorrect (0) is a forget event
            transitions = zip(events, events[1:])
            forget_count = sum(1 for prev, curr in transitions if prev == 1 and curr == 0)
            forgetting_scores[i] = forget_count

        return forgetting_scores 

class DataMapsCallback(TrainerCallback):
    """
    A TrainerCallback that records, at the end of every epoch, the probability
    the model assigns to the gold label of each training example. Used with
    `DataMapsScorer` (Swayamdipta et al., 2020, "Dataset Cartography",
    https://arxiv.org/abs/2009.10795).

    Usage:
        callback = DataMapsCallback()
        trainer = Trainer(..., callbacks=[callback])
        callback.trainer = trainer
        trainer.train()
    """

    def __init__(self):
        # One list of gold-label probabilities (one entry per epoch) per example index.
        self.gold_probs: dict = {}
        self.trainer: Optional[Trainer] = None

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if self.trainer is None or self.trainer.train_dataset is None:
            return

        predictions = self.trainer.predict(self.trainer.train_dataset)
        if predictions.predictions is None or predictions.label_ids is None:
            return

        logits = np.asarray(predictions.predictions, dtype=np.float64)
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        labels = np.asarray(predictions.label_ids).astype(int)
        gold = probs[np.arange(len(labels)), labels]

        for i, p in enumerate(gold):
            self.gold_probs.setdefault(i, []).append(float(p))

    def calculate_statistics(self) -> dict:
        """
        Returns a dict with per-example lists `confidence` (mean gold-label
        probability across epochs), `variability` (std of that probability) and
        `correctness` (fraction of epochs with gold probability > 0.5).
        """
        if not self.gold_probs:
            return {"confidence": [], "variability": [], "correctness": []}
        n = max(self.gold_probs.keys()) + 1
        conf, var, corr = [0.0] * n, [0.0] * n, [0.0] * n
        for i, p in self.gold_probs.items():
            arr = np.asarray(p, dtype=np.float64)
            conf[i] = float(arr.mean())
            var[i] = float(arr.std())
            corr[i] = float((arr > 0.5).mean())
        return {"confidence": conf, "variability": var, "correctness": corr}


class AUMCallback(TrainerCallback):
    """
    A TrainerCallback that records, at the end of every epoch, the *margin* of
    each training example: the logit of its assigned label minus the largest
    other logit. Used with `AUMScorer` (Pleiss et al., NeurIPS 2020,
    "Identifying Mislabeled Data using the Area Under the Margin Ranking",
    https://arxiv.org/abs/2001.10528).

    The paper averages margins over every training step. This callback samples
    one margin per epoch by running `trainer.predict` on the training set, the
    same approach as `ForgettingCallback` and `DataMapsCallback`.

    Usage:
        callback = AUMCallback()
        trainer = Trainer(..., callbacks=[callback])
        callback.trainer = trainer
        trainer.train()
    """

    def __init__(self):
        # One list of margins (one entry per epoch) per example index.
        self.margins: dict = {}
        self.trainer: Optional[Trainer] = None

    @staticmethod
    def compute_margins(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Assigned-label logit minus the largest other logit, per row."""
        logits = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(labels).astype(int)
        rows = np.arange(len(labels))
        gold = logits[rows, labels]
        others = logits.copy()
        others[rows, labels] = -np.inf
        return gold - others.max(axis=1)

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if self.trainer is None or self.trainer.train_dataset is None:
            return

        predictions = self.trainer.predict(self.trainer.train_dataset)
        if predictions.predictions is None or predictions.label_ids is None:
            return

        margins = self.compute_margins(predictions.predictions, predictions.label_ids)
        for i, m in enumerate(margins):
            self.margins.setdefault(i, []).append(float(m))

    def calculate_aum(self) -> List[float]:
        """Returns the Area Under the Margin (mean margin over epochs) per example."""
        if not self.margins:
            return []
        n = max(self.margins.keys()) + 1
        aum = [0.0] * n
        for i, m in self.margins.items():
            aum[i] = float(np.mean(m))
        return aum


class LESSCallback(TrainerCallback):
    """
    A TrainerCallback that records what `LESSScorer` needs from a warmup run
    (Xia et al., ICML 2024, "LESS: Selecting Influential Data for Targeted
    Instruction Tuning", https://arxiv.org/abs/2402.04333). At the end of every
    epoch it stores a CPU copy of the trainable parameters and their Adam
    moments, plus the average learning rate of the epoch.

    Each checkpoint takes about three times the memory of the trainable
    parameters, so use it with LoRA adapters or a small model. It does not
    support sharded parameters or optimizer states (DeepSpeed ZeRO, FSDP).

    Usage:
        callback = LESSCallback()
        trainer = Trainer(..., callbacks=[callback])
        trainer.train()
        scorer = LESSScorer(..., checkpoints=callback.checkpoints)
    """

    def __init__(self):
        self.checkpoints: List[LESSCheckpoint] = []
        self._learning_rates: List[float] = []

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        self.checkpoints = []
        self._learning_rates = []

    def on_step_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, optimizer=None, **kwargs):
        if optimizer is not None:
            self._learning_rates.append(float(optimizer.param_groups[0]["lr"]))

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, model=None, optimizer=None, **kwargs):
        if model is None or optimizer is None or not self._learning_rates:
            return

        params, exp_avg, exp_avg_sq = {}, {}, {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            params[name] = param.detach().cpu().clone()
            moments = optimizer.state[param] if param in optimizer.state else {}
            if "exp_avg" in moments and "exp_avg_sq" in moments:
                exp_avg[name] = moments["exp_avg"].detach().cpu().clone()
                exp_avg_sq[name] = moments["exp_avg_sq"].detach().cpu().clone()

        group = optimizer.param_groups[0]
        self.checkpoints.append(
            LESSCheckpoint(
                params=params,
                learning_rate=float(np.mean(self._learning_rates)),
                # No moments at all means the optimizer is not Adam-like.
                exp_avg=exp_avg or None,
                exp_avg_sq=exp_avg_sq or None,
                betas=tuple(group.get("betas", (0.9, 0.999))),
                eps=float(group.get("eps", 1e-8)),
            )
        )
        self._learning_rates = []
