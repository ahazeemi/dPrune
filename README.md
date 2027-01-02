# 🌿 dPrune: A Framework for Data Pruning

[![CI](https://github.com/ahazeemi/dPrune/actions/workflows/ci.yml/badge.svg)](https://github.com/ahazeemi/dPrune/actions/workflows/ci.yml)
[![PyPI version](https://badge.fury.io/py/dprune.svg?icon=si%3Apython)](https://badge.fury.io/py/dprune)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

`dPrune` is a lightweight, extensible Python library designed to make data selection and pruning simple and accessible for NLP and speech tasks, with first-class support for Hugging Face `datasets` and `transformers`.

Data pruning is the process of selecting a smaller, more informative, and a higher quality subset of a large training dataset. This can lead to faster training, lower computational costs, and even better model performance by removing noisy or redundant examples. `dPrune` provides a modular framework to experiment with various pruning strategies.

---

## ⭐ Key Features
* 🤗 **Hugging Face Integration**: Works seamlessly with Hugging Face datasets and transformers.
* 🧩 **Modular Design**: Separates the scoring logic from the pruning criteria.
* 🔌 **Extensible**: Easily create your own custom scoring functions and pruning methods.
* 🧠 **Supervised & Unsupervised Scoring Methods**: Includes a variety of common pruning techniques.
* 🎯 **Supervised**: Score data based on model outputs (e.g., cross-entropy loss, forgetting scores).
* 🔍 **Unsupervised**: Score data based on intrinsic properties (e.g., clustering embeddings, perplexity scores).
* 🧹 **Deduplication**: Remove exact and near-duplicate documents with MinHash + LSH (lexical) or SemDeDup (semantic).
* 🏷️ **Label-Noise Detection**: Find and remove mislabeled examples with Area Under the Margin (AUM).
* 🧭 **Targeted Selection**: Pick the data that helps a specific task, by text similarity (DSIR) or gradient influence (LESS).
* ✂️ **Multiple Pruning Strategies**: Supports top/bottom-k, threshold, stratified, coverage-centric, importance-resampling, graph-based (D2), moderate (median-band), score-first diversity filtering (DEITA) and random pruning.

## 📦 Installation

You can install `dPrune` via pip:

```bash
pip install dprune
```

Alternatively, you can use [`uv`](https://github.com/astral-sh/uv):

```bash
uv pip install dprune
```

To install the library with all testing dependencies, run:

```bash
pip install "dprune[test]"
```

## 🚀 Quick Start

Here's a simple example of how to prune a dataset using unsupervised K-Means clustering. This approach keeps the most representative examples (closest to cluster centroids) without requiring labels or fine-tuning.

```python
from datasets import Dataset
from dprune import PruningPipeline, KMeansCentroidDistanceScorer, BottomKPruner
from transformers import AutoTokenizer, AutoModelForSequenceClassification

data = {'text': ['A great movie!', 'Waste of time.', 'Amazing.', 'So predictable.']}
raw_dataset = Dataset.from_dict(data)

model_name = 'distilbert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

scorer = KMeansCentroidDistanceScorer(
    model=model,
    tokenizer=tokenizer,
    text_column='text',
    num_clusters=2
)
pruner = BottomKPruner(k=0.5)

pipeline = PruningPipeline(scorer=scorer, pruner=pruner)
pruned_dataset = pipeline.run(raw_dataset)

print(f"Original dataset size: {len(raw_dataset)}")
print(f"Pruned dataset size: {len(pruned_dataset)}")
```

## 💡 Core Concepts

`dPrune` is built around three core components:

#### `Scorer`

A `Scorer` takes a `Dataset` and adds a new `score` column to it. The score is a numerical value that represents some property of the example (e.g., how hard it is for the model to classify).

#### `Pruner`

A `Pruner` takes a scored `Dataset` and selects a subset of it based on the `score` column.

#### `PruningPipeline`

The `PruningPipeline` is a convenience wrapper that chains a `Scorer` and a `Pruner` together into a single, easy-to-use workflow.

## 🛠️ Available Components

### Scorers

- **`KMeansCentroidDistanceScorer`**: (Unsupervised) Embeds the data, performs k-means clustering, and scores each example by its distance to its cluster centroid.
- **`PerplexityScorer`**: (Unsupervised) Calculates perplexity score for each example using the KenLM n-gram language model.
- **`SemDeDupScorer`**: (Unsupervised) [SemDeDup](https://arxiv.org/abs/2303.09540) semantic deduplication: clusters embeddings and scores each example by its max cosine similarity to another example in the cluster (near 1 = near-duplicate). Prune with `ThresholdPruner(threshold=1 - eps)` or `BottomKPruner`.
- **`MinHashDedupScorer`**: (Unsupervised, deduplication) [NearDup / MinHash + LSH](https://arxiv.org/abs/2107.06499) (Lee et al., ACL 2022, "Deduplicating Training Data Makes Language Models Better"): shingles each document into word 5-grams, estimates Jaccard similarity with MinHash signatures, finds candidate pairs with LSH banding, links pairs at or above `threshold` (default 0.8) and keeps one document per connected component. Adds `score` (0 for kept documents, similarity for removed ones), `duplicate_cluster` and `is_duplicate`. Remove duplicates with `scorer.deduplicate(scored)` or `ThresholdPruner(threshold=0.8, keep="below")`. Pure NumPy, no model or GPU, so it is a cheap first step before any other scorer.
- **`DSIRScorer`**: (Unsupervised, targeted) [DSIR](https://arxiv.org/abs/2302.03169) (Xie et al., NeurIPS 2023): selects data that resembles a small *target* set. Fits hashed unigram/bigram models on the target and raw data and scores each example by its log importance weight (higher = more target-like). No model or GPU needed, so it scales to very large corpora. Pair with `ImportanceResamplingPruner` (as in the paper) or `TopKPruner`.
- **`IFDScorer`**: (Instruction tuning) [IFD / Cherry LLM](https://arxiv.org/abs/2308.12032) (Li et al., NAACL 2024): Instruction-Following Difficulty, `PPL(response | instruction) / PPL(response)` under a causal LM. High = the instruction barely helps, so the example is hard and informative; `>= 1` usually means a misaligned pair. Drop `>= 1` with `ThresholdPruner(threshold=1.0)`, then keep the top few percent with `TopKPruner`. A small proxy model such as GPT-2 works well ([Superfiltering](https://arxiv.org/abs/2402.00530)).
- **`DeitaScorer`**: (Instruction tuning) [DEITA](https://arxiv.org/abs/2312.15685) (Liu et al., ICLR 2024): rates the complexity of each instruction and the quality of each response from 1 to 6 with two fine-tuned LMs, and scores the example by their product (summed over the turns of a conversation). Works with the released `hkust-nlp/deita-complexity-scorer` and `hkust-nlp/deita-quality-scorer`. Pair with `ReprFilterPruner`.
- **`LESSScorer`**: (Instruction tuning, targeted) [LESS](https://arxiv.org/abs/2402.04333) (Xia et al., ICML 2024): given a few examples of a target task, scores each candidate by the cosine similarity between its Adam-adjusted gradient and the target gradients, summed over the checkpoints of a short warmup run recorded by a `LESSCallback`. Higher = more helpful for the target. The paper keeps the top 5% with `TopKPruner`. Works best with LoRA models.
- **`ModerateScorer`**: (Training-free) [Moderate Coreset](https://openreview.net/forum?id=7D5EECbOaf9) (Xia et al., ICLR 2023): Euclidean distance from each example's embedding to the mean embedding of its class (or a global centre without labels). Small = easy and prototypical, large = hard, outlier or likely mislabeled. Pair with `ModeratePruner`. Works with any frozen encoder, precomputed `embeddings=`, or an `embedding` column.
- **`CrossEntropyScorer`**: (Supervised) Scores examples based on the cross-entropy loss from a given model.
- **`EL2NScorer`**: (Supervised) [EL2N](https://arxiv.org/abs/2107.07075) (Paul et al., 2021): L2 norm of the error between predicted probabilities and the one-hot label; keep the highest scores with `TopKPruner`.
- **`ForgettingScorer`**: (Supervised) Works with a `ForgettingCallback` to score examples based on how many times they are "forgotten" during training.
- **`DataMapsScorer`**: (Supervised) [Dataset Cartography / Data Maps](https://arxiv.org/abs/2009.10795) (Swayamdipta et al., 2020): scores examples by training-dynamics statistics (`variability`, `confidence`, `correctness`) recorded by a `DataMapsCallback`. Keep high-variability (ambiguous) examples with `TopKPruner`.
- **`AUMScorer`**: (Supervised, label noise) [Area Under the Margin](https://arxiv.org/abs/2001.10528) (Pleiss et al., NeurIPS 2020): the assigned-label logit minus the largest other logit, averaged over training and recorded by an `AUMCallback`. Low or negative AUM = likely mislabeled. Use `add_aum_threshold_samples` to move a random `N/(c+1)` subset to a fake extra class, then `AUMScorer(cb, threshold_column="is_threshold_sample")` picks the cut-off (99th percentile of the fake-class AUMs, as in the paper) and `scorer.prune_mislabeled(scored)` removes the flagged examples. Without threshold samples, use `ThresholdPruner(threshold, keep="above")` or `TopKPruner`.
- ...many more coming soon!


### Pruners

- **`TopKPruner`**: Selects the `k` examples with the highest scores.
- **`BottomKPruner`**: Selects the `k` examples with the lowest scores.
- **`StratifiedPruner`**: Divides the data into strata based on score quantiles and samples proportionally from each.
- **`ThresholdPruner`**: Keeps examples whose score is below (or above) a given threshold.
- **`CoveragePruner`**: [Coverage-centric Coreset Selection](https://arxiv.org/abs/2210.15809) (Zheng et al., 2023): drops the hardest fraction (likely noisy), then samples evenly across score strata so the subset covers easy-to-hard examples. Strong at high pruning rates; use with difficulty scores such as `EL2NScorer`.
- **`ImportanceResamplingPruner`**: Samples `k` examples without replacement with probability proportional to `exp(score / temperature)` via the Gumbel top-k trick, the resampling step of [DSIR](https://arxiv.org/abs/2302.03169). Use with log-weight scores such as `DSIRScorer`. It keeps more diversity than `TopKPruner`.
- **`D2Pruner`**: [D2 Pruning](https://arxiv.org/abs/2310.07931) (Maharana et al., ICLR 2024): builds a kNN graph over example embeddings, spreads difficulty scores to neighbours (forward message passing), then greedily selects the highest-scoring example and down-weights its neighbours (reverse message passing). The subset favours hard examples and still covers the whole embedding space. Use with any difficulty scorer (`EL2NScorer`, `CrossEntropyScorer`, `ForgettingScorer`, ...) plus embeddings from an `embedding` column, `prune(..., embeddings=...)`, or a `model`/`tokenizer`.
- **`ModeratePruner`**: [Moderate Coreset](https://openreview.net/forum?id=7D5EECbOaf9) (Xia et al., ICLR 2023): keeps the `k` examples whose scores are closest to the median and drops both tails (easy/redundant and outlier/noisy). Robust to label noise and corrupted inputs, and a strong, cheap baseline. Works with any score; pass `class_column="label"` to take the median band within each class.
- **`ReprFilterPruner`**: The score-first, diversity-aware filter of [DEITA](https://arxiv.org/abs/2312.15685) (Liu et al., ICLR 2024): goes through examples from best to worst score and skips any whose cosine similarity to an already kept example exceeds `threshold`, until `k` are kept. Works with any score where higher is better, plus an `embedding` column or `prune(..., embeddings=...)`.
- **`RandomPruner`**: Randomly selects `k` examples, ignoring scores. Useful for establishing a baseline.

### Callbacks

- **`ForgettingCallback`**: A `TrainerCallback` that records learning events during training to be used with the `ForgettingScorer`.
- **`DataMapsCallback`**: A `TrainerCallback` that records per-epoch gold-label probabilities, to be used with the `DataMapsScorer`.
- **`AUMCallback`**: A `TrainerCallback` that records per-epoch margins (assigned-label logit minus the largest other logit), to be used with the `AUMScorer`.
- **`LESSCallback`**: A `TrainerCallback` that records per-epoch trainable parameters, Adam moments and learning rates, to be used with the `LESSScorer`.

## 🧹 Near-Duplicate Removal with MinHash

```python
from datasets import load_dataset
from dprune import MinHashDedupScorer

ds = load_dataset("imdb", split="train")
scorer = MinHashDedupScorer(text_column="text", threshold=0.8, ngram_size=5, num_perm=128)
scored = scorer.score(ds)
print(f"Near-duplicates found: {sum(scored['is_duplicate'])}")
deduped = scorer.deduplicate(scored)  # one document per duplicate cluster
```

`num_bands` is picked automatically so the LSH S-curve sits just below `threshold`; raise `num_perm` for more accurate similarity estimates. Use `unit="char"` for short or non-space-delimited text, and `keep="longest"` to keep the longest document of each cluster.

## 🏷️ Removing Mislabeled Examples with AUM

```python
from transformers import AutoModelForSequenceClassification, Trainer
from dprune import AUMCallback, AUMScorer, add_aum_threshold_samples

num_classes = 2
# Move a random N/(c+1) subset to a fake class `num_classes`: mislabeled by construction.
train_ds = add_aum_threshold_samples(tokenized_train, num_classes=num_classes, seed=0)
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=num_classes + 1
)

callback = AUMCallback()
trainer = Trainer(model=model, args=training_args, train_dataset=train_ds, callbacks=[callback])
callback.trainer = trainer
trainer.train()

scorer = AUMScorer(callback, threshold_column="is_threshold_sample", percentile=99)
scored = scorer.score(train_ds)
print(f"AUM threshold: {scorer.threshold_:.3f}, flagged: {sum(scored['is_mislabeled'])}")
clean_ds = scorer.prune_mislabeled(scored)  # drops threshold samples and flagged examples
```

The paper runs this twice with disjoint threshold sets (`exclude_indices=...`) so every example is scored with its real label at least once.

## 🎨 Extending dPrune

Creating your own custom components is straightforward.

### Custom Scorer

Simply inherit from the `Scorer` base class and implement the `score` method.

```python
from dprune import Scorer
from datasets import Dataset
import random

class RandomScorer(Scorer):
    def score(self, dataset: Dataset, **kwargs) -> Dataset:
        scores = [random.random() for _ in range(len(dataset))]
        return dataset.add_column("score", scores)
```

### Custom Pruner

Inherit from the `Pruner` base class and implement the `prune` method.

```python
from dprune import Pruner
from datasets import Dataset

class ThresholdPruner(Pruner):
    def __init__(self, threshold: float):
        self.threshold = threshold

    def prune(self, scored_dataset: Dataset, **kwargs) -> Dataset:
        indices_to_keep = [i for i, score in enumerate(scored_dataset['score']) if score > self.threshold]
        return scored_dataset.select(indices_to_keep)
```

## 📓 Example Notebooks

### 1. Supervised Pruning with Forgetting Score
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1nVqcudRUbz_LTy5P1zAmf1Qfl9jR2bVm?usp=sharing)

`examples/supervised_pruning_with_forgetting_score.ipynb`

Shows how to use forgetting scores to prune dataset.

### 2. Unsupervised Pruning with K-Means
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19Ry58KZ-szBfPX3AdSr-X5VjNwBYR0of)

`examples/unsupervised_pruning_with_kmeans.ipynb` 

Demonstrates clustering-based pruning using K-means to remove outlier examples.

### 3. Unsupervised Pruning with Perplexity
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1uGpg5ZTKbHVOUnQZeDWLA9JYyF00gVVP?usp=sharing)

`examples/unsupervised_pruning_with_perplexity.ipynb`

Shows how to use perplexity scoring for data pruning in text summarization.

## 🎓 Advanced Usage: Forgetting Score

Some pruning strategies require observing the model's behavior _during_ training. `dPrune` supports this via Hugging Face `TrainerCallback`. Here is how you would use the `ForgettingScorer`:

```python
from dprune import ForgettingCallback, ForgettingScorer

# 1. Initialize the callback and trainer
forgetting_callback = ForgettingCallback()
trainer = Trainer(
    model=model,
    train_dataset=raw_dataset,
    callbacks=[forgetting_callback],
)

# 2. Assign the trainer to the callback
forgetting_callback.trainer = trainer

# 3. Train the model. The callback will record events automatically.
trainer.train()

# 4. Create the scorer from the populated callback
scorer = ForgettingScorer(forgetting_callback)

# 5. Use the scorer in a pipeline as usual
pipeline = PruningPipeline(scorer=scorer, pruner=TopKPruner(k=0.8)) # Keep 80%
pruned_dataset = pipeline.run(raw_dataset)

print(f"Pruned with forgetting scores, final size: {len(pruned_dataset)}")
```

## 🎯 Targeted Selection with DSIR

When you have a small sample of the data you *want* (e.g. in-domain text) and a large pool of raw data, `DSIRScorer` selects the raw examples that best match the target distribution:

```python
from datasets import Dataset
from dprune import PruningPipeline, DSIRScorer, ImportanceResamplingPruner

target_texts = [
    "The patient was prescribed 20mg of the drug daily.",
    "Clinical trial results show reduced symptoms.",
]
raw_dataset = Dataset.from_dict({"text": [
    "The doctor adjusted the patient's medication.",
    "The striker scored in the final minute.",
    "A new drug trial enrolled 300 patients.",
    "Stocks fell sharply on Monday.",
]})

scorer = DSIRScorer(target_texts=target_texts, text_column="text")
pruner = ImportanceResamplingPruner(k=0.5, seed=0)  # sample proportional to importance weights

selected = PruningPipeline(scorer=scorer, pruner=pruner).run(raw_dataset)
print(selected["text"])
```

## 🕸️ Balancing Difficulty and Diversity with D2 Pruning

Picking only the hardest examples tends to oversample a few dense, hard regions. `D2Pruner` combines any difficulty score with embedding-space diversity:

```python
from dprune import EL2NScorer, D2Pruner

scored = EL2NScorer(model=model, tokenizer=tokenizer, text_column="text", label_column="label").score(train_dataset)

pruner = D2Pruner(
    k=0.3,              # keep 30%
    n_neighbors=10,     # kNN graph size
    forward_gamma=1.0,  # how far difficulty spreads to neighbours
    reverse_gamma=1.0,  # how strongly selected examples suppress their neighbours
    model=model, tokenizer=tokenizer, text_column="text",  # or pass embeddings=...
)
coreset = pruner.prune(scored)
```

If you already have embeddings (e.g. from a sentence encoder), pass them directly: `pruner.prune(scored, embeddings=emb)`.

## 🎯 Training-Free Selection with Moderate Coreset

`ModerateScorer` + `ModeratePruner` need no training run. Embed the data with any frozen encoder, measure each example's distance to its class centre, and keep the examples closest to the median distance. That drops the easiest, most redundant examples and the outliers (often noisy labels), so it is a good default when the data may be dirty:

```python
from dprune import PruningPipeline, ModerateScorer, ModeratePruner

scorer = ModerateScorer(
    model=model, tokenizer=tokenizer, text_column="text", label_column="label",
)  # or ModerateScorer(embeddings=emb) with precomputed sentence embeddings
pruner = ModeratePruner(k=0.5)  # keep the middle 50% of distances

coreset = PruningPipeline(scorer=scorer, pruner=pruner).run(train_dataset)
```

`ModeratePruner` works on any score. For example, `ModeratePruner(k=0.5).prune(EL2NScorer(...).score(ds))` keeps the median-difficulty band, which the paper reports also works. Use `class_column="label"` to keep class proportions.

## 🍒 Selecting Instruction-Tuning Data with IFD

`IFDScorer` picks the instruction/response pairs that a language model finds hardest to follow. That subset is often only 5-10% of the data. It works on Alpaca-style datasets (`instruction`, `input`, `output` columns) with any causal LM:

```python
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from dprune import IFDScorer, ThresholdPruner, TopKPruner

dataset = load_dataset("tatsu-lab/alpaca", split="train")

# A small proxy model is enough to rank data (Superfiltering); use your base model for the paper's setup.
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

scorer = IFDScorer(
    model, tokenizer,
    instruction_column="instruction", input_column="input", response_column="output",
    max_length=512, batch_size=16,
)
scored = scorer.score(dataset)

valid = ThresholdPruner(threshold=1.0, keep="below").prune(scored)  # instruction must help
cherry = TopKPruner(k=0.1).prune(valid)                               # keep the hardest 10%
```

The prompt defaults to the Alpaca template from the paper. Pass `prompt_template="..."` (with `{instruction}` / `{input}`) or a callable such as `lambda ex: tokenizer.apply_chat_template(...)` for chat models.

## 🥇 Quality, Complexity and Diversity with DEITA

[DEITA](https://arxiv.org/abs/2312.15685) picks instruction data that is complex, well answered and not redundant. The authors report strong chat models from only 6K selected examples. `DeitaScorer` rates the data and `ReprFilterPruner` takes the best examples while skipping near-duplicates:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from dprune import DeitaScorer, ReprFilterPruner

tokenizer = AutoTokenizer.from_pretrained("hkust-nlp/deita-quality-scorer")

# The scorers are large, so load one at a time. The second pass reuses the
# `complexity_score` column and multiplies both ratings into `score`.
complexity_model = AutoModelForCausalLM.from_pretrained("hkust-nlp/deita-complexity-scorer", torch_dtype="auto")
scored = DeitaScorer(tokenizer, complexity_model=complexity_model).score(dataset)
del complexity_model

quality_model = AutoModelForCausalLM.from_pretrained("hkust-nlp/deita-quality-scorer", torch_dtype="auto")
scored = DeitaScorer(tokenizer, quality_model=quality_model).score(scored)

# `embeddings`: one vector per example, from any encoder.
selected = ReprFilterPruner(k=6000, threshold=0.9).prune(scored, embeddings=embeddings)
```

For chat data, pass `conversation_column="messages"` (`role`/`content` or ShareGPT `from`/`value` keys). Similarity scales differ between encoders, so check how many examples pass and adjust `threshold`. `ReprFilterPruner` also works with other scores, for example `IFDScorer` after dropping values `>= 1`.

## 🧭 Targeted Instruction Selection with LESS

`LESSScorer` answers "which training examples would help *this* task the most?" from a handful of target examples. Train a LoRA model briefly on a small random subset, then rank the full pool by gradient similarity to the target. This example uses [`peft`](https://github.com/huggingface/peft) (`pip install peft`):

```python
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer
from dprune import LESSCallback, LESSScorer, RandomPruner, TopKPruner

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8))

# 1. Warm up on a random 5% of the pool. The callback stores one checkpoint per epoch.
warmup = RandomPruner(k=0.05).prune(dataset)
callback = LESSCallback()
trainer = Trainer(model=model, args=training_args, train_dataset=tokenize(warmup), callbacks=[callback])
trainer.train()

# 2. Score the whole pool against a few target examples and keep the top 5%.
scorer = LESSScorer(
    model, tokenizer,
    target_dataset=target_examples,     # same columns as `dataset`
    checkpoints=callback.checkpoints,
    # target_group_column="subtask",    # optional: score against the best-matching subtask
)
selected = TopKPruner(k=0.05).prune(scorer.score(dataset))
```

`tokenize` stands for your usual SFT preprocessing. Scoring costs one forward and backward pass per example and checkpoint. Without `checkpoints`, the current model weights and plain gradients are used, which skips the warmup but departs from the paper. Fine-tune the final model from the original base weights, not from the warmup model.

## 🧪 Running Tests

To run the full test suite, clone the repository and run `pytest` from the root directory:

```bash
git clone https://github.com/ahazeemi/dPrune.git
cd dPrune
# Install in editable mode with test dependencies
pip install -e ".[test]"
# Or, with uv
uv pip install -e ".[test]"

pytest
```

## 🤝 Contributing

Contributions are welcome! If you have a feature request, bug report, or want to add a new scorer or pruner, please open an issue or submit a pull request on GitHub.

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.


## 📝 Citation

If you use `dPrune` in your research, please cite it as follows:

```bibtex
@software{dprune2025,
  author = {Azeemi, Abdul Hameed and Qazi, Ihsan Ayyub and Raza, Agha Ali},
  title = {dPrune: A Framework for Data Pruning},
  year = {2025},
  url = {https://github.com/ahazeemi/dPrune}
}
```

Alternatively, you can cite it in text as:

> Abdul Hameed Azeemi, Ihsan Ayyub Qazi, and Agha Ali Raza. (2025). dPrune: A Framework for Data Pruning. https://github.com/ahazeemi/dPrune
