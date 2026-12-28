"""Time-aware filtered ranks and the evidence used by the top-ranked answer."""
import numpy as np
import torch
from core.algorithms.rollout import beam_search


class TrueAnswers:
    """All correct answers of a query (s, r, day); other correct answers do not count against the rank."""

    def __init__(self, quads_both_ways, num_ent, num_rel, device):
        self.num_ent, self.width = num_ent + 1, 2 * num_rel + 2
        q = torch.as_tensor(quads_both_ways, device=device)
        self.keys = torch.unique(self.key(q[:, 0], q[:, 1], q[:, 3], q[:, 2]))

    def key(self, s, r, t, o):
        return ((s * self.width + r) * 10000 + t) * self.num_ent + o

    def contains(self, s, r, t, o):
        k = self.key(s, r, t, o)
        i = torch.searchsorted(self.keys, k).clamp(max=len(self.keys) - 1)
        return self.keys[i] == k


@torch.no_grad()
def evaluate(agent, env, cfg, queries, truth, damaged, batch_size=128, **search):
    """queries [N, 4] on the device; damaged: bool per recorded fact. Returns numpy arrays, one value per query."""
    agent.eval()
    ranks, bad, steps, known = [], [], [], []
    for start in range(0, len(queries), batch_size):
        s, r, o, t = queries[start:start + batch_size].unbind(1)
        ent, score, facts = beam_search(agent, env, cfg, s, r, t, **search)
        n = ent.shape[1]
        impossible = score < -1e8
        score = score.masked_fill(impossible, -1e18)
        expand = lambda v: v.unsqueeze(1).expand(-1, n)
        other_true = truth.contains(expand(s), expand(r), expand(t), ent) & (ent != o.unsqueeze(1))
        same = ent.unsqueeze(2) == ent.unsqueeze(1)
        repeated = (same & torch.ones(n, n, dtype=torch.bool, device=ent.device).tril(-1)).any(2)   # beams are sorted
        counted = ~other_true & ~repeated & ~impossible
        hit = (ent == o.unsqueeze(1)) & counted
        found = hit.any(1)
        answer_score = torch.where(hit, score, torch.full_like(score, -1e18)).max(1).values
        rank = 1 + (counted & (score > answer_score.unsqueeze(1))).sum(1)
        ranks.append(torch.where(found, rank, torch.full_like(rank, env.num_ent)))
        path = facts[:, 0]                                              # best path = path of the top-ranked answer
        used = path >= 0
        bad.append((used & damaged[path.clamp(min=0)]).any(1))
        steps.append(used.sum(1))
        known.append(counted[:, 0])
    return {k: torch.cat(v).cpu().numpy() for k, v in (("rank", ranks), ("bad", bad), ("steps", steps))}


def summary(result):
    rank = result["rank"].astype(float)
    return {"mrr": float(np.mean(1 / rank)), "hits1": float(np.mean(rank <= 1)), "hits3": float(np.mean(rank <= 3)),
            "hits10": float(np.mean(rank <= 10)), "bad_evidence": float(np.mean(result["bad"])),
            "has_evidence": float(np.mean(result["steps"] > 0))}
