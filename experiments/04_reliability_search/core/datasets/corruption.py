"""Damage the recorded history at test time. Marks are returned for scoring only; no method may read them."""
import numpy as np

KINDS = ("false", "late", "missing")


def corrupt(facts, kind, rate, seed, last_day, min_delay=7, max_delay=180):
    """facts: [N, 4]. Returns (recorded facts, boolean mark per recorded fact)."""
    rng = np.random.default_rng(seed)
    facts = facts.copy()
    chosen = np.zeros(len(facts), dtype=bool)
    chosen[rng.choice(len(facts), size=int(round(rate * len(facts))), replace=False)] = True
    if kind == "missing":
        return facts[~chosen], np.zeros(int((~chosen).sum()), dtype=bool)
    if kind == "false":
        original = facts[chosen, 2]
        replacement = rng.choice(facts[:, 2], size=int(chosen.sum()))      # as frequent as real objects
        clash = (replacement == original) | (replacement == facts[chosen, 0])
        while clash.any():
            replacement[clash] = rng.choice(facts[:, 2], size=int(clash.sum()))
            clash = (replacement == original) | (replacement == facts[chosen, 0])
        facts[chosen, 2] = replacement
        return facts, chosen
    if kind == "late":
        # Only later, never earlier: an earlier date would show a future event before it happened.
        facts[chosen, 3] += rng.integers(min_delay, max_delay + 1, size=int(chosen.sum()))
        keep = facts[:, 3] <= last_day
        return facts[keep], chosen[keep]
    raise ValueError(f"unknown corruption: {kind}")
