"""fast.py：省略計算的寫法，須等於『全部區塊都算』的寫法。

原始的 trainer 未公開，這裡比較的對象是測試中另外寫的直接算法，不是原始程式；
與原始程式的比較由 bench2.py、check_old.py 完成，需要私人資料與 GPU。"""
import importlib
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from stand_in import FINDINGS, cell_auroc, finding_scores, multi_positive_loss, to_cell_grid


@pytest.fixture
def fast(ws):
    sys.path.insert(0, str(ws.exp))
    torch.manual_seed(0)
    return importlib.import_module("fast")


class Block(nn.Module):
    """一般的 pre-norm transformer 層，屬性名稱依 fast.last 的用法。"""

    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.qkv, self.out = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        n, d = x.shape
        q, k, v = (t.view(n, self.heads, d // self.heads).transpose(0, 1) for t in self.qkv(self.norm1(x)).chunk(3, -1))
        weight = (q @ k.transpose(1, 2) / (d // self.heads) ** 0.5).softmax(-1)
        x = x + self.out((weight @ v).transpose(0, 1).reshape(n, d))
        return x + self.mlp(self.norm2(x))


class Model(nn.Module):
    """兩層影像特徵、兩層 transformer 的小模型。"""

    def __init__(self, channels=(3, 5), cells=(2, 4), d=16, text=6, out=8):
        super().__init__()
        self.cells = cells
        self.linear = nn.ModuleList(nn.Linear(c, d) for c in channels)
        for k, c in enumerate(channels):
            self.register_buffer(f"mean{k}", torch.randn(c)); self.register_buffer(f"std{k}", torch.rand(c) + 0.5)
        self.register_buffer("frequencies", 2.0 ** torch.arange(4))
        self.position = nn.Linear(4 * 2 * 4, d)
        self.blocks = nn.ModuleList(Block(d, 4) for _ in range(2))
        self.project, self.embed_text_layer = nn.Linear(d, out), nn.Linear(text, out)
        self.scale = nn.Parameter(torch.tensor(5.0))

    def embed_text(self, t):
        return F.normalize(self.embed_text_layer(t), dim=-1)

    def patches(self, levels, lab, geometry):
        """直接算法：逐區塊、逐格平均。"""
        grid = sum(to_cell_grid(torch.stack([self.linear[k]((level[:, r, c].float() - getattr(self, f"mean{k}")) / getattr(self, f"std{k}"))
                                             for r in range(level.shape[1]) for c in range(level.shape[2])], 1).unflatten(1, level.shape[1:]),
                                self.cells[k], lab.shape) for k, level in enumerate(levels))
        x = torch.stack([grid[:, lab == p].mean(1) for p in range(len(geometry))])
        where = torch.cat([geometry[:, :2] / 2048, torch.log2(geometry[:, 2:] / 64) / 4], 1)
        wave = where[..., None] * self.frequencies
        return x + self.position(torch.cat([wave.sin(), wave.cos()], -1).flatten(1))

    def forward(self, levels, lab, geometry):
        x = self.patches(levels, lab, geometry)
        for b in self.blocks:
            x = b(x)
        return self.project(x)


def make_item(seed, rows=3):
    g = torch.Generator().manual_seed(seed)
    lab = torch.arange(6).view(2, 3).repeat_interleave(4, 0).repeat_interleave(4, 1)        # 8 x 12 格，6 個區塊
    weight = torch.zeros(rows, 6)
    for r in range(rows):
        weight[r, torch.randperm(5, generator=g)[:2]] = torch.rand(2, generator=g) + 0.1     # 第 5 區塊從不出現
    return {"levels": [torch.randn(3, 4, 6, generator=g), torch.randn(5, 2, 3, generator=g)], "lab": lab, "rows": weight,
            "geometry": torch.rand(6, 4, generator=g) * 500 + 64, "finding": torch.tensor([0, 1, -1])[:rows]}


def test_counts_equal_cells_per_patch(fast):
    item = {"lab": torch.tensor([[0, 0, 1], [3, 1, 1]]), "geometry": torch.zeros(4, 4)}
    assert fast.counts(item).tolist() == [2, 3, 1, 1]                                      # 空的區塊記為 1，避免除以 0


def test_embed_equals_plain_average_over_cells(fast):
    model, item = Model(), make_item(1)
    got = fast.embed(model, item["levels"], item["lab"], item["geometry"], fast.counts(item))
    assert torch.allclose(got, model.patches(item["levels"], item["lab"], item["geometry"]), atol=1e-5)


def test_last_layer_for_some_patches_equals_the_full_layer(fast):
    block, x = Block(16, 4).double(), torch.randn(9, 16, dtype=torch.double)
    keep = torch.tensor([7, 0, 4])
    assert torch.allclose(fast.last(block, x, keep), block(x)[keep], atol=1e-12)


def test_batch_loss_and_gradient_equal_the_direct_computation(fast):
    model, items = Model(), [make_item(1), make_item(2)]
    text, own, weight = torch.randn(4, 6), torch.tensor([0, 0, 1, 1]), torch.full((4,), 0.5)
    empty = {**make_item(3), "rows": torch.zeros(0, 6), "finding": torch.zeros(0, dtype=torch.long)}
    def gradient(loss):
        model.zero_grad(); loss.backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])
    quick = fast.batch_loss(model, items + [empty], text, own, weight, torch.device("cpu"))
    vectors = [F.normalize(i["rows"] @ model(i["levels"], i["lab"], i["geometry"]) / i["rows"].sum(1, keepdim=True), dim=-1) for i in items]
    positive = torch.cat([i["finding"] for i in items])[:, None] == own[None]
    direct = multi_positive_loss(torch.cat(vectors), model.embed_text(text), positive, torch.zeros_like(positive), weight, model.scale)
    assert quick.item() == pytest.approx(direct.item(), rel=0.02)                          # fast.py 以 bfloat16 計算，只求接近
    a, b = gradient(quick), gradient(direct)
    assert (a - b).norm() / b.norm() < 0.05


def test_batch_without_any_label_is_skipped(fast):
    item = {**make_item(1), "finding": torch.tensor([-1, -1, -1])}
    assert fast.batch_loss(Model(), [item], torch.randn(2, 6), torch.tensor([0, 1]), torch.ones(2), torch.device("cpu")) is None


def test_evaluate_counts_cells_and_skips_unlocated_findings(fast):
    """與逐格計算的 AUROC 比較：先把區塊分數攤回每一格，再逐對比較。"""
    model, item = Model().eval(), make_item(5)
    cells = item["lab"].numel()
    lesion = {0: [0, 1, 2, 12, 13], 1: [40, 41, 42, 43], 2: [90, 91]}                       # 徵象 0、1、2 各一個病灶
    unlocated = torch.zeros(7, dtype=torch.bool); unlocated[2] = True                      # 徵象 2 沒有位置，須略過
    inside = torch.ones_like(item["lab"], dtype=torch.bool); inside[0, 0] = False          # 病灶有一格在評估範圍外
    item.update(position=0, inside=inside, unlocated=unlocated, lesion_finding=torch.tensor([0, 1, 2]),
                lesion_cell=torch.tensor(sum(lesion.values(), [])), lesion_start=torch.tensor([0, 5, 9, 11]), lesion_pixels=torch.ones(11))
    text = {"vectors": torch.randn(14, 6), "finding": torch.arange(7).repeat(2)}
    dataset = type("D", (), {"rows": [{"image_id": "s0OPT1", "patient_id": "s0"}]})()
    train = FINDINGS[1:]
    got = fast.evaluate(model, [(item,)], dataset, text, train, FINDINGS, torch.device("cpu"), 0.05)
    assert got.finding.tolist() == FINDINGS[:2]
    assert got.positive_cells.tolist() == [4, 4]
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        z = model(item["levels"], item["lab"], item["geometry"])
    score = finding_scores(F.normalize(z.float(), dim=-1), model.embed_text(text["vectors"]), text["finding"], train, FINDINGS)
    for k in (0, 1):
        flat = score[:, k][item["lab"].flatten()].detach().numpy()
        use, hit = inside.flatten().numpy(), np.isin(np.arange(cells), lesion[k])
        a, b = flat[use & hit][:, None], flat[use & ~hit][None]
        assert got.auroc[k] == pytest.approx(((a > b) + 0.5 * (a == b)).mean(), abs=1e-6)
    assert isinstance(got, pd.DataFrame)
