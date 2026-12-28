"""Reliability of a recorded fact, judged only from what was recorded before it. The damage marks are never used here."""
import numpy as np

INPUTS = ("support", "recency", "typicality", "coverage")

# (support, recency, typicality, coverage) -> conclusion; None = any. Written by hand before any result was seen.
RULES = [
    ((1, 1, None, None), 0.95),
    ((1, 0, 1, None), 0.80),
    ((1, 0, 0, None), 0.60),
    ((0, None, 1, 1), 0.35),      # plenty of records, yet nothing supports it: suspicious
    ((0, None, 0, 1), 0.10),
    ((0, None, 1, 0), 0.60),      # too few records to expect support: unknown, not wrong
    ((0, None, 0, 0), 0.50),
]


def earlier_count(keys, days):
    """For each row: how many rows with the same key have an earlier day, and the latest such day (-1 = none)."""
    order = np.lexsort((days, keys))
    k, d = keys[order], days[order]
    new_key = np.r_[True, k[1:] != k[:-1]]
    new_day = new_key | np.r_[True, d[1:] != d[:-1]]
    position = np.arange(len(k))
    key_start = np.maximum.accumulate(np.where(new_key, position, 0))
    day_start = np.maximum.accumulate(np.where(new_day, position, 0))      # rows on the same day do not count
    count = day_start - key_start
    last = np.where(count > 0, d[np.maximum(day_start - 1, 0)], -1)
    out_count, out_last = np.empty(len(k), dtype=np.int64), np.empty(len(k), dtype=np.int64)
    out_count[order], out_last[order] = count, last
    return out_count, out_last


def saturate(count, full):
    return np.clip(np.log1p(count) / np.log1p(full), 0.0, 1.0)


def reliability_inputs(facts, num_ent, num_rel):
    """[N, 4] values in 0..1, in the order of INPUTS."""
    s, r, o, t = facts.T
    low, high = np.minimum(s, o), np.maximum(s, o)
    pair_count, pair_last = earlier_count(low * num_ent + high, t)
    subject_relation, _ = earlier_count(s * num_rel + r, t)
    object_relation, _ = earlier_count(o * num_rel + r, t)
    both_days = np.concatenate([t, t])
    entity_count, _ = earlier_count(np.concatenate([s, o]), both_days)
    seen = np.minimum(entity_count[:len(t)], entity_count[len(t):])
    recency = np.where(pair_last >= 0, np.exp(-(t - pair_last) / 30.0), 0.0)
    return np.stack([
        saturate(pair_count, 10),
        recency,
        saturate(np.minimum(subject_relation, object_relation), 10),
        saturate(seen, 50),
    ], axis=1)


def fuzzy_score(x):
    """Zero-order Takagi-Sugeno: membership of 'high' is x itself, of 'low' is 1 - x; product of the parts of a rule."""
    weight_sum, total = np.zeros(len(x)), np.zeros(len(x))
    for parts, conclusion in RULES:
        weight = np.ones(len(x))
        for column, part in enumerate(parts):
            if part is not None:
                weight = weight * (x[:, column] if part == 1 else 1.0 - x[:, column])
        weight_sum += weight
        total += weight * conclusion
    return total / weight_sum


def mean_score(x):
    return x.mean(axis=1)


def fit_logistic(features, correct):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=100.0, max_iter=1000)).fit(features, correct)


def probability(model, features, floor=0.02):
    return np.clip(model.predict_proba(features)[:, 1], floor, 1.0)
