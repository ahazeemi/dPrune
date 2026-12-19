"""
Lexical near-duplicate detection with MinHash + LSH.

Implements the approximate-matching deduplication (NearDup) of Lee et al., 2022,
"Deduplicating Training Data Makes Language Models Better" (ACL 2022,
https://arxiv.org/abs/2107.06499): each document is represented by its set of
word n-grams, MinHash signatures estimate the Jaccard similarity between sets,
locality-sensitive hashing (banding) proposes candidate pairs, pairs above a
Jaccard threshold are linked, and duplicate clusters are the connected
components of that graph. One document per cluster is kept.
"""

import hashlib
import re
from typing import Callable, Dict, List, Optional

import numpy as np
from datasets import Dataset
from tqdm.auto import tqdm

from ..base import Scorer

_MERSENNE_PRIME = np.uint64((1 << 61) - 1)
_MAX_HASH = np.uint64((1 << 32) - 1)
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _hash32(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")


def _shingles(text: str, ngram_size: int, unit: str, lowercase: bool) -> set:
    if lowercase:
        text = text.lower()
    if unit == "word":
        tokens = _TOKEN_RE.findall(text)
        if not tokens:
            return set()
        if len(tokens) <= ngram_size:
            return {" ".join(tokens)}
        return {" ".join(tokens[i:i + ngram_size]) for i in range(len(tokens) - ngram_size + 1)}
    # Character n-grams on whitespace-normalised text.
    text = " ".join(text.split())
    if not text:
        return set()
    if len(text) <= ngram_size:
        return {text}
    return {text[i:i + ngram_size] for i in range(len(text) - ngram_size + 1)}


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Keep the smaller index as root so cluster ids are stable.
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


class MinHashDedupScorer(Scorer):
    """
    Lexical near-duplicate scorer: MinHash + LSH, from Lee et al., 2022,
    "Deduplicating Training Data Makes Language Models Better"
    (https://arxiv.org/abs/2107.06499).

    Every document becomes a set of word (or character) n-grams. A MinHash
    signature of ``num_perm`` hashes estimates the Jaccard similarity between two
    sets, and LSH with ``num_bands`` bands proposes candidate pairs. Candidates
    whose estimated Jaccard similarity is at least ``threshold`` are linked, and
    each connected component is one duplicate cluster. One representative per
    cluster is kept (``keep="first"`` or ``"longest"``).

    Columns added by :meth:`score`:

    * ``score``: 0.0 for unique documents and cluster representatives; for every
      other duplicate, its highest estimated Jaccard similarity to a linked
      document (always ``>= threshold``).
    * ``duplicate_cluster``: index of the cluster's representative (equal to the
      example's own index for unique documents).
    * ``is_duplicate``: ``True`` for documents that should be removed.

    Remove duplicates with ``scorer.deduplicate(scored)``,
    ``ThresholdPruner(threshold=scorer.threshold, keep="below")`` or
    ``BottomKPruner``. No model or GPU is needed, so it scales to large corpora.
    The paper uses word 5-grams and a Jaccard threshold of 0.8, which are the
    defaults here.
    """

    def __init__(
        self,
        text_column: str,
        threshold: float = 0.8,
        ngram_size: int = 5,
        num_perm: int = 128,
        num_bands: Optional[int] = None,
        unit: str = "word",
        lowercase: bool = True,
        keep: str = "first",
        seed: int = 42,
        tokenizer: Optional[Callable[[str], set]] = None,
        show_progress: bool = False,
    ):
        """
        Args:
            text_column (str): Column with the text to deduplicate.
            threshold (float): Estimated Jaccard similarity at or above which two
                documents are near-duplicates. Must be in (0, 1].
            ngram_size (int): Shingle length (words, or characters if
                ``unit="char"``). Documents shorter than this form a single shingle.
            num_perm (int): Number of MinHash permutations. More = more accurate
                Jaccard estimates, slower.
            num_bands (Optional[int]): Number of LSH bands. ``num_perm`` must be
                divisible by it. If None, picks the divisor of ``num_perm`` whose
                S-curve midpoint ``(1/b)^(1/r)`` is closest to, but below,
                ``threshold`` (so few true duplicates are missed).
            unit (str): ``"word"`` or ``"char"`` n-grams.
            lowercase (bool): Lowercase text before shingling.
            keep (str): Which document of a cluster to keep: ``"first"`` (lowest
                index) or ``"longest"`` (most characters; ties go to lowest index).
            seed (int): Seed for the MinHash permutations.
            tokenizer (Optional[Callable]): Custom function mapping a text to its
                set of shingles; overrides ``ngram_size``, ``unit`` and ``lowercase``.
            show_progress (bool): Show a progress bar while hashing.
        """
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], but got {threshold}")
        if not isinstance(ngram_size, int) or ngram_size <= 0:
            raise ValueError("ngram_size must be a positive integer")
        if not isinstance(num_perm, int) or num_perm <= 0:
            raise ValueError("num_perm must be a positive integer")
        if unit not in ("word", "char"):
            raise ValueError(f"unit must be 'word' or 'char', but got {unit!r}")
        if keep not in ("first", "longest"):
            raise ValueError(f"keep must be 'first' or 'longest', but got {keep!r}")
        if num_bands is None:
            num_bands = self._optimal_bands(num_perm, threshold)
        if not isinstance(num_bands, int) or num_bands <= 0 or num_perm % num_bands != 0:
            raise ValueError(
                f"num_bands must be a positive divisor of num_perm ({num_perm}), but got {num_bands}"
            )

        self.text_column = text_column
        self.threshold = threshold
        self.ngram_size = ngram_size
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        self.unit = unit
        self.lowercase = lowercase
        self.keep = keep
        self.seed = seed
        self.tokenizer = tokenizer
        self.show_progress = show_progress

        rng = np.random.RandomState(seed)
        # a in [1, 2^32), b in [0, 2^32), x < 2^32  =>  a*x + b < 2^64 (no overflow).
        self._a = rng.randint(1, 1 << 32, size=num_perm, dtype=np.uint64)
        self._b = rng.randint(0, 1 << 32, size=num_perm, dtype=np.uint64)

    @staticmethod
    def _optimal_bands(num_perm: int, threshold: float) -> int:
        best, best_mid = 1, -1.0
        for b in range(1, num_perm + 1):
            if num_perm % b:
                continue
            r = num_perm // b
            mid = (1.0 / b) ** (1.0 / r)
            if mid <= threshold and mid > best_mid:
                best, best_mid = b, mid
        return best

    def _shingle(self, text: str) -> set:
        if self.tokenizer is not None:
            return set(self.tokenizer(text))
        return _shingles(text, self.ngram_size, self.unit, self.lowercase)

    def signature(self, text: str) -> np.ndarray:
        """MinHash signature (``num_perm`` uint32 values) of one text."""
        shingles = self._shingle(text)
        if not shingles:
            return np.full(self.num_perm, _MAX_HASH, dtype=np.uint64)
        x = np.fromiter((_hash32(s) for s in shingles), dtype=np.uint64, count=len(shingles))
        perm = (self._a[:, None] * x[None, :] + self._b[:, None]) % _MERSENNE_PRIME
        return (perm & _MAX_HASH).min(axis=1)

    def _signatures(self, texts: List[str]) -> np.ndarray:
        it = tqdm(texts, desc="MinHash", disable=not self.show_progress)
        return np.stack([self.signature(t) for t in it]) if texts else np.zeros((0, self.num_perm), dtype=np.uint64)

    def score(self, dataset: Dataset, **kwargs) -> Dataset:
        if self.text_column not in dataset.column_names:
            raise ValueError(f"Column '{self.text_column}' not found in dataset.")
        for col in ("score", "duplicate_cluster", "is_duplicate"):
            if col in dataset.column_names:
                raise ValueError(f"Dataset already has a '{col}' column.")

        texts = [t if t is not None else "" for t in dataset[self.text_column]]
        n = len(texts)
        sigs = self._signatures(texts)

        uf = _UnionFind(n)
        best_sim = np.zeros(n)
        r = self.rows_per_band
        for band in range(self.num_bands):
            buckets: Dict[bytes, List[int]] = {}
            band_sigs = np.ascontiguousarray(sigs[:, band * r:(band + 1) * r])
            for i in range(n):
                buckets.setdefault(band_sigs[i].tobytes(), []).append(i)
            for members in buckets.values():
                # Verify members against an anchor; those that fail are re-bucketed
                # with a new anchor. Avoids all-pairs work on big exact-dup groups.
                while len(members) > 1:
                    anchor, rest = members[0], np.asarray(members[1:])
                    sims = (sigs[rest] == sigs[anchor]).mean(axis=1)
                    matched = sims >= self.threshold
                    for j, s in zip(rest[matched], sims[matched]):
                        uf.union(anchor, int(j))
                        best_sim[j] = max(best_sim[j], s)
                        best_sim[anchor] = max(best_sim[anchor], s)
                    members = rest[~matched].tolist()

        roots = np.array([uf.find(i) for i in range(n)], dtype=np.int64)
        if self.keep == "first":
            # Union-find keeps the smallest index as root.
            rep = roots
        else:
            lengths = np.array([len(t) for t in texts])
            rep_of_root: Dict[int, int] = {}
            for i in range(n):
                root = int(roots[i])
                cur = rep_of_root.get(root)
                if cur is None or lengths[i] > lengths[cur]:
                    rep_of_root[root] = i
            rep = np.array([rep_of_root[int(root)] for root in roots], dtype=np.int64)

        is_dup = rep != np.arange(n)
        scores = np.where(is_dup, best_sim, 0.0)

        dataset = dataset.add_column("score", scores.tolist())
        dataset = dataset.add_column("duplicate_cluster", rep.tolist())
        return dataset.add_column("is_duplicate", is_dup.tolist())

    def deduplicate(self, scored_dataset: Dataset) -> Dataset:
        """Keep one document per duplicate cluster (drops ``is_duplicate`` rows)."""
        if "is_duplicate" not in scored_dataset.column_names:
            raise ValueError("Dataset has no 'is_duplicate' column; run `score` first.")
        keep = [i for i, d in enumerate(scored_dataset["is_duplicate"]) if not d]
        return scored_dataset.select(keep)
