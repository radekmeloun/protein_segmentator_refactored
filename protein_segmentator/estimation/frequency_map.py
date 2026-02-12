"""N-gram frequency map with multiple probability estimation methods.

Stores n-gram counts and estimated probabilities/frequencies for all
n-gram sizes up to ``max_n``.  Supports four estimation methods
(thesis §1.4):
- MLE (Maximum Likelihood Estimate)
- ELE (Expected Likelihood Estimate / Lidstone λ=0.5)
- Add-One (Laplace smoothing)
- SGT (Simple Good-Turing)

Also provides serialization to/from a legacy text format for backward
compatibility with the original C++ implementation's ``.data`` files.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

from protein_segmentator.estimation.good_turing import SimpleGoodTuring


class FrequencyMap:
    """Container for n-gram frequency counts and probability estimates.

    Faithful port of the original FrequencyMap class. Key data structures:

    - ``observed_freqs[k-1][ngram]``: raw observed count of ngram (0-indexed by order-1)
    - ``estimated_probs[k-1][observed_count]``: estimated probability for n-grams with that count
    - ``estimated_freqs[k-1][observed_count]``: estimated frequency for n-grams with that count
    - ``unseen_probs[k]``: TOTAL probability mass for all unseen k-grams (1-indexed)
    - ``unseen_freqs[k]``: TOTAL frequency mass for all unseen k-grams (1-indexed)
    - ``diff_observations[k-1][count]``: frequency-of-frequency (Nr count) (0-indexed)
    """

    def __init__(self, max_ngram: int = 0, alphabet_size: int = 0) -> None:
        self.max_n = max_ngram
        self.a_size = alphabet_size

        # 1-indexed: ngram_counts[k] = total count of k-grams
        self.ngram_counts: dict[int, int] = {}
        self.uniq_counts: dict[int, int] = {}
        self.unseen_probs: dict[int, float] = {}
        self.unseen_freqs: dict[int, float] = {}

        # 0-indexed lists
        self.observed_freqs: list[dict[str, int]] = []
        self.estimated_freqs: list[dict[int, float]] = []
        self.estimated_probs: list[dict[int, float]] = []
        self.diff_observations: list[dict[int, int]] = []

        if max_ngram > 0:
            self._init_structures(max_ngram)

    def _init_structures(self, max_ngram: int) -> None:
        """Initialize all internal data structures."""
        for i in range(1, max_ngram + 1):
            self.ngram_counts.setdefault(i, 0)
            self.uniq_counts.setdefault(i, 0)
            self.unseen_probs.setdefault(i, 0.0)
            self.unseen_freqs.setdefault(i, 0.0)
        while len(self.observed_freqs) < max_ngram:
            self.observed_freqs.append(defaultdict(int))
        while len(self.estimated_freqs) < max_ngram:
            self.estimated_freqs.append({})
        while len(self.estimated_probs) < max_ngram:
            self.estimated_probs.append({})
        while len(self.diff_observations) < max_ngram:
            self.diff_observations.append({})

    # -- Counting ----------------------------------------------------------

    def count_diff_observations(self) -> None:
        """Build frequency-of-frequency tables for each n-gram order.

        Must be called after all n-grams have been counted and before
        calling any estimation method.
        """
        for i in range(self.max_n):
            self.diff_observations[i] = {}
            for observed_freq in self.observed_freqs[i].values():
                self.diff_observations[i][observed_freq] = (
                    self.diff_observations[i].get(observed_freq, 0) + 1
                )
            self.uniq_counts[i + 1] = len(self.observed_freqs[i])

    # -- Estimation Methods ------------------------------------------------

    def estimate_probs(self, estimator: str) -> None:
        """Estimate n-gram probabilities using the named method.

        Args:
            estimator: One of ``"m"`` (MLE), ``"e"`` (ELE), ``"o"`` (Add-One),
                       ``"g"`` (SGT).
        """
        dispatch = {
            "m": self.mle_estimate,
            "e": self.ele_estimate,
            "o": self.addone_estimate,
            "g": self.sgt_estimate,
        }
        if estimator not in dispatch:
            raise ValueError(
                f"Unknown estimator: {estimator!r}. "
                f"Expected one of {list(dispatch.keys())}"
            )
        dispatch[estimator]()

    def mle_estimate(self) -> None:
        """Maximum Likelihood Estimate: p(ngram) = count(ngram) / N."""
        for i in range(self.max_n):
            self.estimated_freqs[i] = {}
            self.estimated_probs[i] = {}
            n_total = self.ngram_counts.get(i + 1, 0)
            for observed_count, _nr in sorted(self.diff_observations[i].items()):
                self.estimated_freqs[i][observed_count] = float(observed_count)
                self.estimated_probs[i][observed_count] = (
                    float(observed_count) / float(n_total) if n_total > 0 else 0.0
                )
            self.unseen_probs[i + 1] = 0.0
            self.unseen_freqs[i + 1] = 0.0

    def ele_estimate(self) -> None:
        """Expected Likelihood Estimate (Lidstone, λ=0.5).

        p(ngram) = (count + 0.5) / (N + 0.5 * V)
        """
        for i in range(self.max_n):
            self.estimated_freqs[i] = {}
            self.estimated_probs[i] = {}
            n_total = self.ngram_counts.get(i + 1, 0) + 0.5 * self.uniq_counts.get(i + 1, 0)
            for observed_count, _nr in sorted(self.diff_observations[i].items()):
                self.estimated_freqs[i][observed_count] = float(observed_count) + 0.5
                self.estimated_probs[i][observed_count] = (
                    (float(observed_count) + 0.5) / float(n_total) if n_total > 0 else 0.0
                )
            self.unseen_probs[i + 1] = (0.5 / float(n_total)) if n_total > 0 else 0.0
            self.unseen_freqs[i + 1] = 0.5

    def addone_estimate(self) -> None:
        """Add-One (Laplace) smoothing: p(ngram) = (count + 1) / (N + V)."""
        for i in range(self.max_n):
            self.estimated_freqs[i] = {}
            self.estimated_probs[i] = {}
            n_total = self.ngram_counts.get(i + 1, 0) + self.uniq_counts.get(i + 1, 0)
            for observed_count, _nr in sorted(self.diff_observations[i].items()):
                self.estimated_freqs[i][observed_count] = float(observed_count) + 1.0
                self.estimated_probs[i][observed_count] = (
                    (float(observed_count) + 1.0) / float(n_total) if n_total > 0 else 0.0
                )
            self.unseen_probs[i + 1] = (1.0 / float(n_total)) if n_total > 0 else 0.0
            self.unseen_freqs[i + 1] = 1.0

    def sgt_estimate(self) -> None:
        """Simple Good-Turing estimation (thesis §1.4.3).

        Faithful port of the original implementation:
        - Adds ONLY observed freq-of-freq data to SGT (no synthetic unseen count)
        - Iterates SGT output to populate estimated_freqs and estimated_probs
        - Stores TOTAL unseen prob/freq mass (divided per-ngram in count_unseen_*)
        """
        for i in range(self.max_n):
            self.estimated_freqs[i] = {}
            self.estimated_probs[i] = {}

            sgt = SimpleGoodTuring()
            for observed_count, nr in sorted(self.diff_observations[i].items()):
                sgt.add(observed_count, nr)
            sgt.analyse()

            for obs, data in sgt.iterate():
                self.estimated_freqs[i][obs] = data.estimate * float(sgt.total())
                self.estimated_probs[i][obs] = data.estimate

            _ok, est = sgt.estimate(0)
            self.unseen_probs[i + 1] = est
            self.unseen_freqs[i + 1] = est * float(sgt.total())

    # -- Lookup helpers ----------------------------------------------------

    def get_prob(self, ngram: str) -> float:
        """Return estimated probability for an n-gram.

        For observed n-grams: uses the smoothed probability from
        estimated_probs[k-1][observed_count].
        For unseen n-grams: divides the total unseen probability mass
        by the number of unseen n-grams.
        """
        size = len(ngram)
        if size < 1 or size > self.max_n:
            return 0.0
        observed = self.observed_freqs[size - 1].get(ngram)
        if observed is None:
            return self.count_unseen_prob(size)
        return self.estimated_probs[size - 1].get(observed, 0.0)

    def get_freq(self, ngram: str) -> float:
        """Return estimated frequency for an n-gram.

        For observed n-grams: uses the smoothed frequency from
        estimated_freqs[k-1][observed_count].
        For unseen n-grams: divides the total unseen frequency mass
        by the number of unseen n-grams.
        """
        size = len(ngram)
        if size < 1 or size > self.max_n:
            return 0.0
        observed = self.observed_freqs[size - 1].get(ngram)
        if observed is None:
            return self.count_unseen_freq(size)
        return self.estimated_freqs[size - 1].get(observed, 0.0)

    def count_unseen_prob(self, nsize: int) -> float:
        """Return per-ngram unseen probability for order nsize.

        Divides the total unseen probability mass by V - observed,
        where V = alphabet_size^nsize.
        """
        denominator = (self.a_size ** nsize) - self.uniq_counts.get(nsize, 0)
        if denominator <= 0:
            return 0.0
        return self.unseen_probs.get(nsize, 0.0) / float(denominator)

    def count_unseen_freq(self, nsize: int) -> float:
        """Return per-ngram unseen frequency for order nsize."""
        denominator = (self.a_size ** nsize) - self.uniq_counts.get(nsize, 0)
        if denominator <= 0:
            return 0.0
        return self.unseen_freqs.get(nsize, 0.0) / float(denominator)

    # -- Legacy serialization ----------------------------------------------

    def to_legacy_string(self) -> str:
        """Serialize to the legacy text format used by the original code."""
        lines: list[str] = []
        lines.append(f"max: {self.max_n}")
        lines.append(f"alph: {self.a_size}")

        for key in sorted(self.ngram_counts):
            lines.append(f"nc: {key} {self.ngram_counts[key]}")
        for key in sorted(self.uniq_counts):
            lines.append(f"uc: {key} {self.uniq_counts[key]}")
        for key in sorted(self.unseen_probs):
            lines.append(f"up: {key} {self.unseen_probs[key]:.12f}")
        for key in sorted(self.unseen_freqs):
            lines.append(f"uf: {key} {self.unseen_freqs[key]:.12f}")

        for i in range(self.max_n):
            for ngram, freq in sorted(self.observed_freqs[i].items()):
                lines.append(f"of: {i + 1} {ngram} {freq}")

        for i in range(self.max_n):
            for count, freq in sorted(self.estimated_freqs[i].items()):
                lines.append(f"ef: {i + 1} {count} {freq:.12f}")

        for i in range(self.max_n):
            for count, prob in sorted(self.estimated_probs[i].items()):
                lines.append(f"ep: {i + 1} {count} {prob:.12f}")

        for i in range(self.max_n):
            for count, diff in sorted(self.diff_observations[i].items()):
                lines.append(f"do: {i + 1} {count} {diff}")

        return "\n".join(lines) + "\n"

    @classmethod
    def from_legacy_string(cls, content: str) -> FrequencyMap:
        """Deserialize from the legacy text format."""
        fm = cls()

        def ensure_core() -> None:
            if fm.max_n <= 0:
                return
            fm._init_structures(fm.max_n)

        for raw in content.splitlines():
            line = raw.strip()
            if not line or ":" not in line:
                continue
            key, payload = line.split(":", 1)
            key = key.strip()
            payload = payload.strip()

            if key == "max":
                fm.max_n = int(payload)
                ensure_core()
                continue
            if key == "alph":
                fm.a_size = int(payload)
                ensure_core()
                continue

            ensure_core()
            parts = payload.split()

            if key == "nc":
                fm.ngram_counts[int(parts[0])] = int(parts[1])
            elif key == "uc":
                fm.uniq_counts[int(parts[0])] = int(parts[1])
            elif key == "up":
                fm.unseen_probs[int(parts[0])] = float(parts[1])
            elif key == "uf":
                fm.unseen_freqs[int(parts[0])] = float(parts[1])
            elif key == "of":
                n_size, ngram, count = int(parts[0]), parts[1], int(parts[2])
                fm.observed_freqs[n_size - 1][ngram] = count
            elif key == "ef":
                n_size = int(parts[0])
                fm.estimated_freqs[n_size - 1][int(parts[1])] = float(parts[2])
            elif key == "ep":
                n_size = int(parts[0])
                fm.estimated_probs[n_size - 1][int(parts[1])] = float(parts[2])
            elif key == "do":
                n_size = int(parts[0])
                fm.diff_observations[n_size - 1][int(parts[1])] = int(parts[2])

        return fm

    @classmethod
    def from_legacy_file(cls, path: str | Path) -> FrequencyMap:
        """Load from a legacy ``.data`` file."""
        return cls.from_legacy_string(Path(path).read_text(encoding="utf-8"))

    def save_legacy_file(self, path: str | Path) -> None:
        """Save to a legacy ``.data`` file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.to_legacy_string(), encoding="utf-8")
