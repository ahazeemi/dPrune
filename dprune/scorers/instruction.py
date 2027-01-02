"""
Scorers for selecting instruction-tuning data for (large) language models.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from datasets import Dataset
from tqdm.auto import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizer

from ..base import Scorer


ALPACA_PROMPT_INPUT = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes "
    "the request.\n\n### Instruction:\n{instruction}\n\n### Input:\n{input}"
    "\n\n### Response:"
)
ALPACA_PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n### Instruction:\n{instruction}"
    "\n\n### Response:"
)

# Prompts the released DEITA scorers were trained with. Whitespace matters.
DEITA_COMPLEXITY_PROMPT = (
    "You are a helpful assistant. Please identify the complexity score of the "
    "following user query. \n##Query: {instruction}  \n##Complexity: "
)
DEITA_QUALITY_PROMPT = (
    "You are a helpful assistant. Please identify the quality score of the "
    "Response corresponding to the Question. \n #Question#:\n{instruction}"
    "\n#Response#:\n{output} \n##Quality: "
)


def _mean_response_nll(
    model: PreTrainedModel,
    sequences: List[List[int]],
    response_starts: List[int],
    pad_token_id: int,
    device: torch.device,
) -> np.ndarray:
    """
    Mean negative log-likelihood of the tokens ``seq[start:]`` of each sequence,
    where token ``t`` is predicted from ``seq[:t]``. Sequences are right-padded,
    so the result does not depend on how examples are batched.
    """
    max_len = max(len(s) for s in sequences)
    input_ids = torch.full((len(sequences), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.long)
    labels = torch.full((len(sequences), max_len), -100, dtype=torch.long)
    for i, (seq, start) in enumerate(zip(sequences, response_starts)):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, : len(seq)] = 1
        labels[i, start : len(seq)] = torch.tensor(seq[start:], dtype=torch.long)

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    labels = labels.to(device)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    logits = logits[:, :-1, :].float()
    targets = labels[:, 1:]
    token_nll = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view(targets.shape)
    mask = (targets != -100).float()
    counts = mask.sum(dim=1)
    mean_nll = (token_nll * mask).sum(dim=1) / counts.clamp(min=1.0)
    mean_nll[counts == 0] = float("nan")
    return mean_nll.cpu().numpy()


class _InstructionScorer(Scorer):
    """Prompt building and tokenization shared by the instruction-tuning scorers."""

    def _build_prompt(self, example: Dict) -> str:
        if callable(self.prompt_template):
            return self.prompt_template(example)
        instruction = example[self.instruction_column]
        extra = ""
        if self.input_column is not None and self.input_column in example:
            extra = example[self.input_column] or ""
        if isinstance(self.prompt_template, str):
            return self.prompt_template.format(instruction=instruction, input=extra)
        if extra.strip():
            return ALPACA_PROMPT_INPUT.format(instruction=instruction, input=extra)
        return ALPACA_PROMPT_NO_INPUT.format(instruction=instruction)

    def _encode(self, texts: List[str]) -> List[List[int]]:
        encoded = self.tokenizer(texts, add_special_tokens=False)["input_ids"]
        return [list(ids) for ids in encoded]

    def _pad_token_id(self) -> int:
        for attr in ("pad_token_id", "eos_token_id", "bos_token_id"):
            value = getattr(self.tokenizer, attr, None)
            if value is not None:
                return int(value)
        return 0

    def _device(self) -> torch.device:
        if getattr(self.model, "hf_device_map", None):
            # Model was dispatched across devices (e.g. device_map="auto").
            return next(self.model.parameters()).device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        return device


class IFDScorer(_InstructionScorer):
    """
    Instruction-Following Difficulty (IFD) scorer from Li et al., NAACL 2024,
    "From Quantity to Quality: Boosting LLM Performance with Self-Guided Data
    Selection for Instruction Tuning" (https://arxiv.org/abs/2308.12032).

    For an instruction/response pair (Q, A), a causal language model scores the
    response twice: once conditioned on the prompt built from Q, and once on its
    own. The IFD score is the ratio

        IFD(Q, A) = PPL(A | Q) / PPL(A)

    where PPL is the perplexity over the response tokens only. A low score means
    the instruction makes the response much easier to predict, so the model
    already follows it well. A high score means the instruction helps little and
    the example is hard (informative) to learn from. A score >= 1 means the
    instruction does not help at all, which usually signals a misaligned or
    noisy pair.

    The paper selects the examples with the highest IFD scores (e.g. the top
    5-10% of Alpaca/WizardLM) after discarding those with IFD >= 1::

        scored = IFDScorer(model, tokenizer).score(dataset)
        valid = ThresholdPruner(threshold=1.0, keep="below").prune(scored)
        selected = TopKPruner(k=0.1).prune(valid)

    Any causal LM works. Using a small model such as GPT-2 (as in
    "Superfiltering", Li et al., ACL 2024, https://arxiv.org/abs/2402.00530)
    gives scores that are consistent with those of much larger models at a
    fraction of the cost.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        instruction_column: str = "instruction",
        response_column: str = "output",
        input_column: Optional[str] = "input",
        prompt_template: Optional[Union[str, Callable[[Dict], str]]] = None,
        max_length: int = 512,
        batch_size: int = 8,
        add_bos_token: bool = True,
        return_components: bool = False,
    ):
        """
        Args:
            model (PreTrainedModel): A causal language model (e.g.
                ``AutoModelForCausalLM``). Ideally the base model you are about
                to instruction-tune, or a small proxy model such as GPT-2.
            tokenizer (PreTrainedTokenizer): The model's tokenizer.
            instruction_column (str): Column holding the instruction.
            response_column (str): Column holding the target response.
            input_column (Optional[str]): Column holding the optional extra
                input (as in Alpaca). Ignored if missing from the dataset or None.
            prompt_template (Optional[Union[str, Callable]]): How to build the
                prompt Q. Either a format string using ``{instruction}`` and
                optionally ``{input}``, or a callable mapping an example (dict)
                to the prompt string. Defaults to the Alpaca template used in
                the paper.
            max_length (int): Maximum number of tokens of the conditioned
                sequence. The response is truncated first if needed and the
                prompt is truncated from the left, so both scores use exactly
                the same response tokens.
            batch_size (int): Batch size for scoring.
            add_bos_token (bool): Prepend the tokenizer's BOS token (if it has
                one) so that the first response token can be scored without a
                prompt. If no BOS token is used, the first response token is
                excluded from both perplexities.
            return_components (bool): If True, also add ``ppl_conditioned`` and
                ``ppl_direct`` columns.
        """
        if not isinstance(max_length, int) or max_length < 2:
            raise ValueError("max_length must be an integer >= 2")
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if prompt_template is not None and not (
            isinstance(prompt_template, str) or callable(prompt_template)
        ):
            raise ValueError("prompt_template must be a format string or a callable")
        self.model = model
        self.tokenizer = tokenizer
        self.instruction_column = instruction_column
        self.response_column = response_column
        self.input_column = input_column
        self.prompt_template = prompt_template
        self.max_length = max_length
        self.batch_size = batch_size
        self.add_bos_token = add_bos_token
        self.return_components = return_components

    def score(self, dataset: Dataset, **kwargs) -> Dataset:
        """
        Adds a ``score`` column with the IFD score of each example. Examples
        whose response has no scorable token get a score of NaN.
        """
        required = [self.response_column]
        if not callable(self.prompt_template):
            required.append(self.instruction_column)
        missing = [c for c in required if c not in dataset.column_names]
        if missing:
            raise ValueError(f"Dataset is missing column(s): {missing}")

        self.model.eval()
        device = self._device()
        pad_id = self._pad_token_id()
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        bos = [int(bos_id)] if self.add_bos_token and bos_id is not None else []
        # Without a BOS token the first response token cannot be predicted in
        # the direct case, so it is skipped in both cases.
        skip = 0 if bos else 1

        cond_nll, direct_nll = [], []
        for start in tqdm(range(0, len(dataset), self.batch_size), desc="Scoring IFD"):
            batch = dataset[start : start + self.batch_size]
            n = len(batch[self.response_column])
            examples = [{k: v[i] for k, v in batch.items()} for i in range(n)]
            prompts = self._encode([self._build_prompt(ex) for ex in examples])
            responses = self._encode(
                [str(ex[self.response_column]) for ex in examples]
            )

            cond_seqs, cond_starts, dir_seqs, dir_starts = [], [], [], []
            for prompt, response in zip(prompts, responses):
                response = response[: self.max_length - len(bos)]
                budget = self.max_length - len(bos) - len(response)
                prompt = prompt[max(0, len(prompt) - budget) :] if budget > 0 else []
                cond_seqs.append(bos + prompt + response)
                cond_starts.append(len(bos) + len(prompt) + skip)
                dir_seqs.append(bos + response)
                dir_starts.append(len(bos) + skip)

            cond_nll.append(
                _mean_response_nll(self.model, cond_seqs, cond_starts, pad_id, device)
            )
            direct_nll.append(
                _mean_response_nll(self.model, dir_seqs, dir_starts, pad_id, device)
            )

        cond_nll = np.concatenate(cond_nll) if cond_nll else np.array([])
        direct_nll = np.concatenate(direct_nll) if direct_nll else np.array([])
        ppl_cond = np.exp(cond_nll)
        ppl_direct = np.exp(direct_nll)
        ifd = np.exp(cond_nll - direct_nll)

        scored = dataset.add_column("score", [float(x) for x in ifd])
        if self.return_components:
            scored = scored.add_column("ppl_conditioned", [float(x) for x in ppl_cond])
            scored = scored.add_column("ppl_direct", [float(x) for x in ppl_direct])
        return scored


@dataclass
class LESSCheckpoint:
    """
    A training checkpoint used by `LESSScorer`. Usually recorded by a
    `LESSCallback`, but it can also be built by hand from saved files.

    Attributes:
        params: Trainable parameters by name (as in ``model.named_parameters()``).
        learning_rate: Average learning rate around this checkpoint, used as its
            weight. Only the ratio between checkpoints matters.
        exp_avg: Adam first moments by parameter name. If either moment is None,
            training gradients are used as is (the SGD variant of LESS).
        exp_avg_sq: Adam second moments by parameter name.
        betas: Adam betas.
        eps: Adam epsilon.
    """

    params: Dict[str, torch.Tensor]
    learning_rate: float = 1.0
    exp_avg: Optional[Dict[str, torch.Tensor]] = None
    exp_avg_sq: Optional[Dict[str, torch.Tensor]] = None
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8


class _SparseProjection:
    """
    Random projection to ``dim`` dimensions that adds each coordinate, with a
    random sign, to one random output bucket (CountSketch). Inner products are
    preserved in expectation, with error on the order of ``1 / sqrt(dim)``.
    """

    def __init__(self, input_dim: int, dim: int, seed: int, device: torch.device):
        generator = torch.Generator().manual_seed(seed)
        self.dim = dim
        self.bucket = torch.randint(
            0, dim, (input_dim,), generator=generator, dtype=torch.int32
        ).to(device)
        self.sign = (
            torch.randint(0, 2, (input_dim,), generator=generator, dtype=torch.int8)
            .mul_(2)
            .sub_(1)
            .to(device)
        )

    def __call__(self, vector: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.dim, dtype=vector.dtype, device=vector.device)
        return out.index_add_(0, self.bucket, vector * self.sign)


class LESSScorer(_InstructionScorer):
    """
    LESS scorer from Xia et al., ICML 2024, "LESS: Selecting Influential Data
    for Targeted Instruction Tuning" (https://arxiv.org/abs/2402.04333).

    Given a few examples of a target task, LESS estimates how much a training
    step on each candidate would reduce the target loss. The score of a
    candidate x is

        sum_i w_i * cos(g_adam(x; theta_i), g(z; theta_i))

    averaged over the target examples z, where theta_i are checkpoints of a
    short warmup run, w_i their normalised learning rates, g the loss gradient
    and g_adam the update Adam would make given its state at theta_i. With
    several target subtasks (``target_group_column``) the score is the largest
    of the per-subtask averages. Scores lie in [-1, 1] (up to projection error)
    and higher means more useful for the target. The paper keeps the top 5%.

    Recommended use, as in the paper: wrap the model with LoRA, train it briefly
    on a random ~5% of the data with a `LESSCallback`, then score the full pool::

        callback = LESSCallback()
        Trainer(model=lora_model, ..., callbacks=[callback]).train()
        scorer = LESSScorer(
            lora_model, tokenizer, target_dataset, checkpoints=callback.checkpoints
        )
        selected = TopKPruner(k=0.05).prune(scorer.score(dataset))

    Without ``checkpoints`` the model's current weights and plain gradients are
    used, which is cheaper but less faithful to the paper.

    Gradients are taken over the parameters with ``requires_grad=True``, one
    example at a time, so the cost is one forward and backward pass per example
    and checkpoint. Use LoRA or ``param_filter`` to keep this tractable for
    large models. Only target gradients are held in memory.

    The official code projects with a dense Rademacher matrix. This class uses a
    sparse random projection, which has the same purpose and needs no extra
    dependency.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        target_dataset: Dataset,
        checkpoints: Optional[Sequence[LESSCheckpoint]] = None,
        target_group_column: Optional[str] = None,
        instruction_column: str = "instruction",
        response_column: str = "output",
        input_column: Optional[str] = "input",
        prompt_template: Optional[Union[str, Callable[[Dict], str]]] = None,
        max_length: int = 512,
        proj_dim: Optional[int] = 8192,
        param_filter: Optional[Callable[[str], bool]] = None,
        add_bos_token: bool = True,
        add_eos_token: bool = True,
        seed: int = 42,
    ):
        """
        Args:
            model (PreTrainedModel): A causal language model, ideally with LoRA
                adapters. Its weights are restored after scoring.
            tokenizer (PreTrainedTokenizer): The model's tokenizer.
            target_dataset (Dataset): A few examples of the target task, with
                the same columns as the data to score.
            checkpoints (Optional[Sequence[LESSCheckpoint]]): Warmup checkpoints,
                e.g. ``LESSCallback().checkpoints``.
            target_group_column (Optional[str]): Column of ``target_dataset``
                naming the subtask of each target example.
            instruction_column, response_column, input_column, prompt_template:
                As in `IFDScorer`.
            max_length (int): Maximum number of tokens per example. The response
                is truncated first, then the prompt from the left.
            proj_dim (Optional[int]): Dimension gradients are projected to, or
                None to use full gradients.
            param_filter (Optional[Callable]): Keep only the trainable parameters
                whose name satisfies this predicate.
            add_bos_token (bool): Prepend the BOS token if the tokenizer has one.
            add_eos_token (bool): Append the EOS token to the response if the
                tokenizer has one.
            seed (int): Seed of the random projection.
        """
        if not isinstance(max_length, int) or max_length < 2:
            raise ValueError("max_length must be an integer >= 2")
        if proj_dim is not None and (not isinstance(proj_dim, int) or proj_dim <= 0):
            raise ValueError("proj_dim must be a positive integer or None")
        if prompt_template is not None and not (
            isinstance(prompt_template, str) or callable(prompt_template)
        ):
            raise ValueError("prompt_template must be a format string or a callable")
        if len(target_dataset) == 0:
            raise ValueError("target_dataset is empty")
        if (
            target_group_column is not None
            and target_group_column not in target_dataset.column_names
        ):
            raise ValueError(
                f"target_dataset has no column '{target_group_column}'"
            )
        if checkpoints is not None:
            checkpoints = list(checkpoints)
            if not checkpoints:
                raise ValueError(
                    "checkpoints is empty. Did the warmup training run?"
                )
            rates = [c.learning_rate for c in checkpoints]
            if min(rates) < 0 or sum(rates) <= 0:
                raise ValueError(
                    "checkpoint learning rates must be non-negative and not all zero"
                )
        self.model = model
        self.tokenizer = tokenizer
        self.target_dataset = target_dataset
        self.checkpoints = checkpoints
        self.target_group_column = target_group_column
        self.instruction_column = instruction_column
        self.response_column = response_column
        self.input_column = input_column
        self.prompt_template = prompt_template
        self.max_length = max_length
        self.proj_dim = proj_dim
        self.param_filter = param_filter
        self.add_bos_token = add_bos_token
        self.add_eos_token = add_eos_token
        self.seed = seed

    def _tokenize(self, example: Dict) -> Tuple[List[int], int]:
        """Returns the token ids of an example and where its response starts."""
        prompt, response = self._encode(
            [self._build_prompt(example), str(example[self.response_column])]
        )
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        bos = [int(bos_id)] if self.add_bos_token and bos_id is not None else []
        if self.add_eos_token and eos_id is not None and response:
            response = response + [int(eos_id)]
        response = response[: self.max_length - len(bos)]
        budget = self.max_length - len(bos) - len(response)
        prompt = prompt[max(0, len(prompt) - budget) :] if budget > 0 else []
        # The first token of a sequence has no context to be predicted from.
        start = max(1, len(bos) + len(prompt))
        return bos + prompt + response, start

    def _gradient(
        self, example: Dict, params: List[torch.Tensor], device: torch.device
    ) -> Optional[torch.Tensor]:
        """Flat gradient of the mean response loss, or None if there is no response token."""
        ids, start = self._tokenize(example)
        if start >= len(ids):
            return None
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.enable_grad():
            logits = self.model(
                input_ids=input_ids, attention_mask=torch.ones_like(input_ids)
            ).logits[0, start - 1 : -1]
            loss = torch.nn.functional.cross_entropy(
                logits.float(), input_ids[0, start:].to(logits.device)
            )
            grads = torch.autograd.grad(loss, params, allow_unused=True)
        return torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).reshape(-1).float().to(device)
                for g, p in zip(grads, params)
            ]
        )

    @staticmethod
    def _flatten_state(
        state: Dict[str, torch.Tensor],
        names: List[str],
        params: List[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        # Parameters Adam has never updated have no state, i.e. zero moments.
        return torch.cat(
            [
                (state[n] if n in state else torch.zeros_like(p))
                .reshape(-1)
                .float()
                .to(device)
                for n, p in zip(names, params)
            ]
        )

    def score(self, dataset: Dataset, **kwargs) -> Dataset:
        """
        Adds a ``score`` column with the influence of each example on the target
        task. Examples without any response token have no gradient and score 0.
        """
        required = [self.response_column]
        if not callable(self.prompt_template):
            required.append(self.instruction_column)
        for name, ds in (("Dataset", dataset), ("target_dataset", self.target_dataset)):
            missing = [c for c in required if c not in ds.column_names]
            if missing:
                raise ValueError(f"{name} is missing column(s): {missing}")

        named = [
            (n, p)
            for n, p in self.model.named_parameters()
            if p.requires_grad and (self.param_filter is None or self.param_filter(n))
        ]
        if not named:
            raise ValueError("The model has no trainable parameters to take gradients of")
        names = [n for n, _ in named]
        for ckpt in self.checkpoints or []:
            absent = [n for n in names if n not in ckpt.params]
            if absent:
                raise ValueError(f"Checkpoint is missing parameter(s): {absent[:5]}")

        if self.target_group_column is None:
            group_ids = [0] * len(self.target_dataset)
        else:
            values = self.target_dataset[self.target_group_column]
            index = {v: i for i, v in enumerate(dict.fromkeys(values))}
            group_ids = [index[v] for v in values]

        device = self._device()
        # Moving a model can replace its parameters, so look them up again.
        all_params = dict(self.model.named_parameters())
        params = [all_params[n] for n in names]
        size = sum(p.numel() for p in params)
        project = (
            _SparseProjection(size, self.proj_dim, self.seed, device)
            if self.proj_dim is not None and self.proj_dim < size
            else lambda vector: vector
        )

        was_training = self.model.training
        # A checkpoint holds every trainable parameter, including filtered-out ones.
        original = (
            {n: p.detach().cpu().clone() for n, p in all_params.items() if p.requires_grad}
            if self.checkpoints
            else {}
        )
        checkpoints = self.checkpoints or [None]
        total_lr = sum(c.learning_rate for c in self.checkpoints or []) or 1.0
        influence = np.zeros((len(dataset), max(group_ids) + 1))
        self.model.eval()
        try:
            for i, ckpt in enumerate(checkpoints):
                weight = 1.0
                exp_avg = exp_avg_sq = None
                if ckpt is not None:
                    weight = ckpt.learning_rate / total_lr
                    self._load_params(all_params, ckpt.params)
                    if ckpt.exp_avg is not None and ckpt.exp_avg_sq is not None:
                        exp_avg = self._flatten_state(ckpt.exp_avg, names, params, device)
                        exp_avg_sq = self._flatten_state(
                            ckpt.exp_avg_sq, names, params, device
                        )

                targets = self._target_directions(group_ids, params, project, device)
                desc = f"Scoring LESS (checkpoint {i + 1}/{len(checkpoints)})"
                for j, example in enumerate(tqdm(dataset, desc=desc)):
                    grad = self._gradient(example, params, device)
                    if grad is None:
                        continue
                    if exp_avg is not None:
                        beta1, beta2 = ckpt.betas
                        second = beta2 * exp_avg_sq + (1 - beta2) * grad**2
                        grad = beta1 * exp_avg + (1 - beta1) * grad
                        grad = grad / torch.sqrt(second + ckpt.eps)
                    unit = torch.nn.functional.normalize(project(grad), dim=0)
                    influence[j] += weight * (targets @ unit).cpu().numpy()
        finally:
            self._load_params(all_params, original)
            self.model.train(was_training)

        scores = influence.max(axis=1)
        return dataset.add_column("score", [float(s) for s in scores])

    @staticmethod
    def _load_params(
        all_params: Dict[str, torch.Tensor], values: Dict[str, torch.Tensor]
    ) -> None:
        with torch.no_grad():
            for name, value in values.items():
                if name in all_params:
                    all_params[name].copy_(value)

    def _target_directions(
        self,
        group_ids: List[int],
        params: List[torch.Tensor],
        project: Callable[[torch.Tensor], torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Mean of the normalised target gradients of each group. Its dot product
        with a unit vector is the mean cosine similarity to the group.
        """
        sums: Dict[int, torch.Tensor] = {}
        counts: Dict[int, int] = {}
        for example, group in zip(self.target_dataset, group_ids):
            grad = self._gradient(example, params, device)
            if grad is None:
                continue
            unit = torch.nn.functional.normalize(project(grad), dim=0)
            sums[group] = sums[group] + unit if group in sums else unit
            counts[group] = counts.get(group, 0) + 1
        if len(sums) < max(group_ids) + 1:
            raise ValueError(
                "Every target group needs at least one example with a non-empty response"
            )
        return torch.stack([sums[g] / counts[g] for g in sorted(sums)])


class DeitaScorer(_InstructionScorer):
    """
    Complexity and quality scorer of DEITA, from Liu et al., ICLR 2024, "What Makes
    Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in
    Instruction Tuning" (https://arxiv.org/abs/2312.15685).

    Two causal LMs, fine-tuned to rate data from 1 to 6, read each example: one
    rates the complexity of the instruction, the other the quality of the response.
    A rating is the expected value of the next token over the tokens "1" to "6".
    The score is ``complexity * quality`` (1 to 36, higher is better), summed over
    the turns of a conversation.

    The paper then selects with `ReprFilterPruner`, which skips examples too
    similar to better-scoring ones::

        tokenizer = AutoTokenizer.from_pretrained("hkust-nlp/deita-quality-scorer")
        scorer = DeitaScorer(
            tokenizer,
            complexity_model=AutoModelForCausalLM.from_pretrained(
                "hkust-nlp/deita-complexity-scorer"),
            quality_model=AutoModelForCausalLM.from_pretrained(
                "hkust-nlp/deita-quality-scorer"),
        )
        scored = scorer.score(dataset)
        selected = ReprFilterPruner(k=6000, threshold=0.9).prune(scored, embeddings=emb)

    The released scorers are large. To hold one at a time in memory, score twice
    with one model each: a rating whose model is missing is read from the
    ``complexity_score`` / ``quality_score`` column if the dataset has it.
    """

    _RATINGS = ("complexity", "quality")

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        complexity_model: Optional[PreTrainedModel] = None,
        quality_model: Optional[PreTrainedModel] = None,
        instruction_column: str = "instruction",
        response_column: str = "output",
        input_column: Optional[str] = "input",
        conversation_column: Optional[str] = None,
        max_length: int = 2048,
        batch_size: int = 8,
        score_token_ids: Optional[Sequence[int]] = None,
    ):
        """
        Args:
            tokenizer (PreTrainedTokenizer): Tokenizer shared by both models.
            complexity_model (Optional[PreTrainedModel]): Rates instructions.
            quality_model (Optional[PreTrainedModel]): Rates responses. At least
                one of the two models is required.
            instruction_column (str): Column holding the instruction.
            response_column (str): Column holding the response.
            input_column (Optional[str]): Column holding optional extra input (as
                in Alpaca), appended to the instruction on a new line.
            conversation_column (Optional[str]): Column of multi-turn
                conversations, used instead of the three columns above. Messages
                use ``role``/``content`` or ShareGPT ``from``/``value`` keys.
            max_length (int): Maximum number of prompt tokens. Longer prompts are
                cut just before the closing part that asks for the rating.
            batch_size (int): Batch size for scoring.
            score_token_ids (Optional[Sequence[int]]): Ids of the tokens "1" to
                "6", in that order. Looked up in the tokenizer by default.
        """
        if complexity_model is None and quality_model is None:
            raise ValueError("Provide complexity_model, quality_model, or both")
        if not isinstance(max_length, int) or max_length < 64:
            raise ValueError("max_length must be an integer >= 64")
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.tokenizer = tokenizer
        self.complexity_model = complexity_model
        self.quality_model = quality_model
        self.instruction_column = instruction_column
        self.response_column = response_column
        self.input_column = input_column
        self.conversation_column = conversation_column
        self.max_length = max_length
        self.batch_size = batch_size
        if score_token_ids is None:
            # SentencePiece tokenizers may put a word-boundary token before a digit.
            encoded = self._encode([str(i) for i in range(1, 7)])
            score_token_ids = [ids[-1] for ids in encoded if ids]
        self.score_token_ids = [int(i) for i in score_token_ids]
        if len(set(self.score_token_ids)) != 6:
            raise ValueError(
                "score_token_ids must hold six distinct ids, for the tokens '1' to '6'"
            )

    def _turns(self, example: Dict) -> List[Tuple[str, str]]:
        """The (instruction, response) pairs of an example."""
        if self.conversation_column is None:
            instruction = str(example[self.instruction_column])
            extra = example.get(self.input_column) if self.input_column else None
            if extra and extra.strip():
                instruction = f"{instruction}\n{extra}"
            return [(instruction, str(example.get(self.response_column) or ""))]

        turns: List[Tuple[str, str]] = []
        for message in example[self.conversation_column]:
            role = message.get("role") or message.get("from")
            text = message.get("content") or message.get("value") or ""
            if role in ("user", "human"):
                turns.append((text, ""))
            elif role in ("assistant", "gpt") and turns and not turns[-1][1]:
                turns[-1] = (turns[-1][0], text)
        return turns

    def _rate(
        self, model: PreTrainedModel, name: str, turns: List[Tuple[str, str]]
    ) -> np.ndarray:
        """Expected rating in [1, 6] of each turn."""
        template = (
            DEITA_COMPLEXITY_PROMPT if name == "complexity" else DEITA_QUALITY_PROMPT
        )
        # Text after the last placeholder, kept when a prompt is truncated.
        n_tail = len(self._encode([template[template.rindex("}") + 1 :]])[0])
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        bos = [int(bos_id)] if bos_id is not None else []
        limit = self.max_length - len(bos)
        pad_id = self._pad_token_id()

        self.model = model
        device = self._device()
        values = torch.arange(1, 7, dtype=torch.float32)
        ratings = []
        was_training = model.training
        model.eval()
        try:
            for start in tqdm(
                range(0, len(turns), self.batch_size), desc=f"Scoring {name}"
            ):
                prompts = [
                    template.format(instruction=q, output=a)
                    for q, a in turns[start : start + self.batch_size]
                ]
                sequences = [
                    bos
                    + (
                        ids
                        if len(ids) <= limit
                        else ids[: limit - n_tail] + ids[-n_tail:]
                    )
                    for ids in self._encode(prompts)
                ]
                lengths = torch.tensor([len(s) for s in sequences])
                input_ids = torch.full(
                    (len(sequences), int(lengths.max())), pad_id, dtype=torch.long
                )
                for i, seq in enumerate(sequences):
                    input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask = (torch.arange(input_ids.size(1))[None] < lengths[:, None]).long()
                with torch.no_grad():
                    logits = model(
                        input_ids=input_ids.to(device), attention_mask=mask.to(device)
                    ).logits
                rows = torch.arange(len(sequences), device=logits.device)
                last = logits[rows, lengths.to(logits.device) - 1]
                probs = last[:, self.score_token_ids].float().softmax(dim=-1).cpu()
                ratings.append((probs @ values).numpy())
        finally:
            model.train(was_training)
            self.model = None
        return np.concatenate(ratings) if ratings else np.array([])

    def score(self, dataset: Dataset, **kwargs) -> Dataset:
        """
        Adds a ``score`` column, plus ``complexity_score`` and/or ``quality_score``
        (one float per example, or a list with one float per turn when
        ``conversation_column`` is set). Conversations without a user turn score 0.
        Existing columns with these names are overwritten.
        """
        if self.conversation_column is not None:
            required = [self.conversation_column]
        else:
            required = [self.instruction_column]
            if self.quality_model is not None:
                required.append(self.response_column)
        missing = [c for c in required if c not in dataset.column_names]
        if missing:
            raise ValueError(f"Dataset is missing column(s): {missing}")

        per_example = [self._turns(example) for example in dataset]
        turns = [turn for example in per_example for turn in example]
        bounds = np.cumsum([0] + [len(example) for example in per_example])

        product = np.ones(len(turns))
        computed = {}
        for name in self._RATINGS:
            model = getattr(self, f"{name}_model")
            column = f"{name}_score"
            if model is not None:
                ratings = self._rate(model, name, turns).astype(np.float64)
                computed[column] = ratings
            elif column in dataset.column_names:
                ratings = np.array(
                    [
                        r
                        for value in dataset[column]
                        for r in (value if isinstance(value, list) else [value])
                    ],
                    dtype=np.float64,
                )
                if len(ratings) != len(turns):
                    raise ValueError(
                        f"Column '{column}' does not have one rating per turn"
                    )
            else:
                continue
            product = product * ratings

        spans = list(zip(bounds[:-1], bounds[1:]))
        columns = {"score": [float(product[a:b].sum()) for a, b in spans]}
        for column, ratings in computed.items():
            if self.conversation_column is None:
                columns[column] = [float(r) for r in ratings]
            else:
                columns[column] = [[float(r) for r in ratings[a:b]] for a, b in spans]

        stale = [c for c in columns if c in dataset.column_names]
        if stale:
            dataset = dataset.remove_columns(stale)
        for column, values in columns.items():
            dataset = dataset.add_column(column, values)
        return dataset
