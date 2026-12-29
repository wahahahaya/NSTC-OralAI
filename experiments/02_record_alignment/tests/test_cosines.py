"""cosines_wfirst：先乘權重、再投影的餘弦 cos(A(w_l⊙z), t_r)，l 為句子 r 所屬的 finding。"""
import numpy as np
import pytest
import torch
from torch.nn import functional as F

D, L, R = 6, 3, 7
OWNER = torch.tensor([0, 0, 1, 1, 1, 2, 2])


@pytest.fixture
def case(ws):
    g = torch.Generator().manual_seed(0)
    return dict(f=ws.load().cosines_wfirst, z=torch.randn(4, 5, D, generator=g), text=F.normalize(torch.randn(R, D, generator=g), dim=-1),
                A=torch.eye(D) + 0.4 * torch.randn(D, D, generator=g), w=torch.exp(0.7 * torch.randn(L, D, generator=g)))


def one_by_one(z, text, A, w):
    """逐區塊、逐句，照定義計算。"""
    out = np.zeros((*z.shape[:-1], R))
    z, text, A, w = (x.double().numpy() for x in (z, text, A, w))
    for place in np.ndindex(z.shape[:-1]):
        for r in range(R):
            v = A @ (w[OWNER[r]] * z[place])
            out[(*place, r)] = v @ text[r] / np.linalg.norm(v)
    return out


def test_equals_the_definition_for_every_patch_and_sentence(case):
    f, z, text, A, w = case.values()
    assert np.allclose(f(z, text, OWNER, A, w).numpy(), one_by_one(z, text, A, w), atol=1e-6)
    assert np.allclose(f(z[0, 0], text, OWNER, A, w).numpy(), one_by_one(z[0, 0], text, A, w), atol=1e-6)      # 沒有批次維度
    assert np.allclose(f(z, text, OWNER, None, w).numpy(), one_by_one(z, text, torch.eye(D), w), atol=1e-6)     # 沒有投影


def test_all_ones_equals_projection_only(case):
    f, z, text, A, w = case.values()
    plain = F.normalize(z @ A.t(), dim=-1) @ text.t()
    assert torch.allclose(f(z, text, OWNER, A, torch.ones(L, D)), plain, atol=1e-6)
    assert torch.allclose(f(z, text, OWNER, A), plain, atol=1e-6)                                                # 不給 w：交給原本的函式


def test_scaling_the_weights_or_the_patch_changes_nothing(case):
    f, z, text, A, w = case.values()
    base = f(z, text, OWNER, A, w)
    assert torch.allclose(f(z, text, OWNER, A, w * torch.tensor([[0.01], [3.0], [50.0]])), base, atol=1e-6)      # 每種 finding 各自的倍數
    assert torch.allclose(f(7 * z, text, OWNER, A, w), base, atol=1e-6)
    assert torch.allclose(f(-z, text, OWNER, A, w), -base, atol=1e-6)


def test_weights_of_one_finding_only_change_its_own_sentences(case):
    f, z, text, A, w = case.values()
    other = w.clone(); other[1] = torch.rand(D) + 0.1
    a, b = f(z, text, OWNER, A, w), f(z, text, OWNER, A, other)
    assert torch.equal(a[..., OWNER != 1], b[..., OWNER != 1])
    assert not torch.allclose(a[..., OWNER == 1], b[..., OWNER == 1], atol=1e-3)


def test_the_two_orders_agree_only_when_the_projection_is_diagonal(case):
    """F(w⊙z) 與 F(z)⊙w 是兩種不同的模型；投影為對角矩陣時才相同。"""
    f, z, text, A, w = case.values()
    after = lambda A: torch.stack([F.normalize((z @ A.t()) * w[l], dim=-1) @ t for t, l in zip(text, OWNER)], -1)
    diagonal = torch.diag(torch.linspace(0.5, 2, D))
    assert torch.allclose(f(z, text, OWNER, diagonal, w), after(diagonal), atol=1e-6)
    assert (f(z, text, OWNER, A, w) - after(A)).abs().max() > 0.05


def test_empty_patch_gives_zero_not_nan(case):
    f, z, text, A, w = case.values()
    assert torch.equal(f(torch.zeros(2, D), text, OWNER, A, w), torch.zeros(2, R))


def test_new_order_is_installed_in_both_modules(ws):
    R_ = ws.load()
    assert R_.E.cosines is R_.AL.cosines is R_.original_cosines
    R_.use_new_order()
    assert R_.E.cosines is R_.AL.cosines is R_.cosines_wfirst


def test_validation_script_passes(ws):
    ws.run("validate_weight_order.py")
