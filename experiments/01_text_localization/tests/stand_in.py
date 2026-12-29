"""第一年程式（methods.NTSC，未公開）的替代模組，只供測試使用。

這些函式是為了測試另外寫的簡化版本，**不是**原始程式，也不能用來重現計畫書的數字。
只包含 summarize.py、fast.py、run_one.py 匯入時需要的名稱。"""
import sys
import types

import torch
from torch.nn import functional as F

FINDINGS = ["caries", "periapical_radiolucency", "root_canal_filling", "implant", "filling", "crown_bridge", "root_remnant"]


def to_cell_grid(small, cell, shape):
    """[C, h, w] -> [C, H, W]：每格重複 cell 次，再裁成目標大小。"""
    return small.repeat_interleave(cell, 1).repeat_interleave(cell, 2)[:, :shape[0], :shape[1]]


def multi_positive_loss(vectors, sentences, positive, ignore, weight, scale):
    logits = scale * vectors @ sentences.t() + weight.log()
    logits = logits.masked_fill(ignore, -torch.inf)
    per_row = torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~positive, -torch.inf), 1)
    return per_row[positive.any(1)].mean()


def cell_auroc(score, positive, negative):
    """每個區塊有 positive 個陽性格、negative 個陰性格；同分算一半。"""
    if positive.sum() == 0 or negative.sum() == 0:
        return float("nan")
    win = (score[:, None] > score[None]).double() + 0.5 * (score[:, None] == score[None]).double()
    return float((positive.double() @ win @ negative.double()) / (positive.sum() * negative.sum()))


def finding_scores(z, sentences, text_finding, train_findings, findings):
    similarity = z @ sentences.t()
    mean_of = lambda f: similarity[:, text_finding == FINDINGS.index(f)].mean(1)
    base = torch.stack([mean_of(f) for f in train_findings], 1).mean(1)
    return torch.stack([mean_of(f) - base for f in findings], 1)


def top_area_hit(score, lab, inside, cells, pixels, lengths, top_area):
    return True


def install():
    """把替代模組放進 sys.modules，回傳新增的名稱。"""
    content = {
        "methods.NTSC.core.datasets.masking": dict(FINDINGS=FINDINGS),
        "methods.NTSC.core.algorithms.losses": dict(multi_positive_loss=multi_positive_loss),
        "methods.NTSC.core.algorithms.metrics": dict(cell_auroc=cell_auroc, finding_scores=finding_scores, top_area_hit=top_area_hit),
        "methods.NTSC.core.models.aligner": dict(to_cell_grid=to_cell_grid),
        "methods.NTSC.engines.trainer": dict(batch_loss=None, evaluate=None, run=None),
    }
    for full, attributes in content.items():
        parts = full.split(".")
        for k in range(1, len(parts) + 1):
            name = ".".join(parts[:k])
            if name not in sys.modules:
                module = types.ModuleType(name)
                module.__path__ = []
                sys.modules[name] = module
                if k > 1:
                    setattr(sys.modules[".".join(parts[:k - 1])], parts[k - 1], module)
        for key, value in attributes.items():
            setattr(sys.modules[full], key, value)
