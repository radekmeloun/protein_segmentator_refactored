"""Simple Good-Turing frequency estimation.

Faithful port of the original C++ SGT estimator used in
SequenceSegmentator. Based on the algorithm described by
Gale & Sampson (1995), referenced in thesis §1.4.3.

The SGT estimator re-estimates observed frequencies using the
frequency-of-frequency spectrum and assigns probability mass to
unseen events.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class SGTData:
    """Entry in the frequency-of-frequency spectrum."""
    freq: int
    estimate: float = 0.0


class SimpleGoodTuring:
    """Simple Good-Turing smoothing estimator.

    Faithful port of the original implementation. Usage:
        1. Call ``add(observation, frequency)`` for each freq-of-freq entry
        2. Call ``analyse()`` to fit the log-linear model
        3. Call ``estimate(obs)`` or ``iterate()`` to retrieve smoothed values

    The interface uses "observation" for the n-gram frequency r and
    "frequency" for the count Nr (how many n-grams have frequency r).
    """

    MIN_INPUT = 5

    def __init__(self) -> None:
        self._data: dict[int, SGTData] = {}
        self._total_obs: int = 0
        self._p_zero: float = 0.0

    def add(self, observation: int, frequency: int) -> None:
        """Register that ``frequency`` distinct n-grams occur exactly ``observation`` times."""
        if observation in self._data:
            self._data[observation].freq += frequency
        else:
            self._data[observation] = SGTData(freq=frequency)
        self._total_obs += observation * frequency

    def total(self) -> int:
        """Return the total number of observations (bigN)."""
        return self._total_obs

    def _smoothed(self, observation: int, intercept: float, slope: float) -> float:
        """Compute smoothed Nr from the log-linear model."""
        return math.exp(intercept + slope * math.log(float(observation)))

    def analyse(self) -> bool:
        """Fit the SGT model to the added frequency-of-frequency data.

        Returns:
            True if analysis succeeded, False if insufficient data.
        """
        if len(self._data) < self.MIN_INPUT:
            return False

        obs_values = sorted(self._data)
        rows = len(obs_values)
        big_n = sum(obs * self._data[obs].freq for obs in obs_values)
        if big_n <= 0:
            return False

        row1 = self._data.get(1)
        self._p_zero = 0.0 if row1 is None else row1.freq / float(big_n)

        log_obs: list[float] = [0.0] * rows
        log_z: list[float] = [0.0] * rows
        r_star: list[float] = [0.0] * rows

        xy_sum = 0.0
        x_sq_sum = 0.0
        mean_x = 0.0
        mean_y = 0.0
        prev_obs = 0

        for idx, obs in enumerate(obs_values):
            freq = self._data[obs].freq
            if idx + 1 == rows:
                k = float(2 * obs - prev_obs)
            else:
                k = float(obs_values[idx + 1])

            z = 2.0 * float(freq) / (k - prev_obs)
            log_obs[idx] = math.log(float(obs))
            log_z[idx] = math.log(z)

            mean_x += log_obs[idx]
            mean_y += log_z[idx]
            prev_obs = obs

        mean_x /= rows
        mean_y /= rows

        for idx in range(rows):
            xy_sum += (log_obs[idx] - mean_x) * (log_z[idx] - mean_y)
            x_sq_sum += (log_obs[idx] - mean_x) ** 2

        slope = xy_sum / x_sq_sum if x_sq_sum != 0 else 0.0
        intercept = mean_y - slope * mean_x

        indiff_vals_seen = False

        for idx, obs in enumerate(obs_values):
            freq = self._data[obs].freq
            obs1 = obs + 1

            y = obs1 * self._smoothed(obs1, intercept, slope) / self._smoothed(obs, intercept, slope)

            next_exists = obs1 in self._data
            if not next_exists:
                indiff_vals_seen = True
            elif not indiff_vals_seen:
                next_n = self._data[obs1].freq
                x = obs1 * next_n / float(freq)

                interval = 1.96 * math.sqrt(
                    (obs1 ** 2) * next_n / (float(freq) ** 2) * (1.0 + next_n / float(freq))
                )
                if abs(x - y) <= interval:
                    indiff_vals_seen = True
                else:
                    r_star[idx] = x

            if indiff_vals_seen:
                r_star[idx] = y

        big_n_prime = 0.0
        for idx, obs in enumerate(obs_values):
            big_n_prime += self._data[obs].freq * r_star[idx]

        for idx, obs in enumerate(obs_values):
            if big_n_prime > 0:
                self._data[obs].estimate = (1.0 - self._p_zero) * r_star[idx] / big_n_prime
            else:
                self._data[obs].estimate = 0.0

        return True

    def analyze(self) -> bool:
        """Alias for analyse() (American spelling)."""
        return self.analyse()

    def estimate(self, observation: int) -> tuple[bool, float]:
        """Get the smoothed probability for a given observed frequency.

        Args:
            observation: The observed frequency r.

        Returns:
            Tuple of (success, estimated_probability).
            For r=0, returns (True, P0).
        """
        if observation == 0:
            return True, self._p_zero

        item = self._data.get(observation)
        if item is None:
            return False, 0.0

        return True, item.estimate

    def iterate(self) -> list[tuple[int, SGTData]]:
        """Return all (observation, SGTData) pairs sorted by observation."""
        return [(obs, self._data[obs]) for obs in sorted(self._data)]
