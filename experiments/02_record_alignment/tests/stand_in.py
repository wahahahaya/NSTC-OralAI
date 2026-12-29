"""第二年程式（methods.NTSC_p7，未公開）的替代模組，只供測試使用。

這些函式是為了測試另外寫的簡化版本，**不是**原始程式，也不能用來重現計畫書的數字。
train 只記錄收到什麼資料，不訓練。"""
import sys
import types

import numpy as np
import torch
from torch.nn import functional as F

CALLS = []                                                            # train 每次被呼叫時的內容


def cosines(z, text, owner, A=None, w=None):
    """原順序：先投影，再乘類別特定權重（F(z)⊙g），逐句算餘弦。text 每列長度為 1。"""
    x = z.float() if A is None else z.float() @ A.t()
    if w is None:
        return F.normalize(x, dim=-1) @ text.t()
    return torch.stack([(F.normalize(x * w[l], dim=-1) @ t) for t, l in zip(text, owner)], -1)


def finding_heat(z, means, A, w=None):
    owner = torch.arange(len(means), device=means.device)
    return alignment.cosines(z, means, owner, A, w)


def wins(score, y):
    a, b = score[y][:, None], score[~y][None]
    return (a > b) + 0.5 * (a == b)


def label_auroc(score, y):
    return np.array([wins(score[:, l], y[:, l]).mean() if 0 < y[:, l].sum() < len(y) else np.nan for l in range(y.shape[1])])


def balanced_parts(labels, k, seed):
    return np.random.default_rng(seed).permutation(len(labels)) % k


def shuffle_in_bands(bands, seed):
    """同年齡層內輪轉一格，因此沒有人保留自己的病歷。"""
    order = np.arange(len(bands))
    for b in np.unique(bands):
        i = np.random.default_rng([seed, 0]).permutation(np.flatnonzero(bands == b))
        order[i] = np.roll(i, 1)
    return order


class Space:
    def __init__(self, z, text, owner):
        self.z, self.text, self.owner = z, text, owner
        self.means = F.normalize(torch.stack([text[owner == l].mean(0) for l in range(int(owner.max()) + 1)]), dim=-1)
        self.pools = None

    def set_sentences(self, pools, score_pools):
        self.pools, self.score_pools = pools, score_pools


def scores_of(space, index, tau, A=None, w=None):
    c = experiments.cosines(space.z[index], space.text, space.owner, A, w).amax(1)
    return torch.stack([c[:, space.owner == l].mean(1) for l in range(len(space.means))], 1).numpy() / tau


def tooth_scores(space, index, regions, hot_share, A=None, w=None):
    return np.zeros((len(index), len(space.means))), np.ones((len(index), len(space.means)))


def train(space, index, target, step, tau, lam, epoch, seed, config, A=None, check=None):
    CALLS.append(dict(space=space, index=np.array(index), target=target.copy(), step=step, tau=tau, lam=lam, epoch=epoch, seed=seed, A=A, check=check))
    d = space.z.shape[-1]
    g = torch.Generator().manual_seed(seed + 1)
    if step == "F":
        return torch.eye(d) + 0.1 * torch.randn(d, d, generator=g), epoch
    value = torch.exp(0.1 * lam * torch.randn(target.shape[1], d, generator=g))
    return (value, 7, {0.1: 0.6, 1.0: 0.8, 10.0: 0.7}[lam]) if check is not None else (value, epoch)


alignment = types.ModuleType("methods.NTSC_p7.core.algorithms.alignment")
experiments = types.ModuleType("methods.NTSC_p7.experiments")


def install():
    CALLS.clear()
    for f in (cosines, finding_heat, wins, label_auroc, balanced_parts, shuffle_in_bands):
        setattr(alignment, f.__name__, f)
    for f in (cosines, Space, scores_of, tooth_scores, train):
        setattr(experiments, f.__name__, f)
    for name in ("methods", "methods.NTSC_p7", "methods.NTSC_p7.core", "methods.NTSC_p7.core.algorithms"):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = []
    sys.modules["methods.NTSC_p7"].experiments = experiments
    sys.modules["methods.NTSC_p7.core.algorithms"].alignment = alignment
    sys.modules[experiments.__name__], sys.modules[alignment.__name__] = experiments, alignment
