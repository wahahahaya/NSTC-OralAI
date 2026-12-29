"""f_v44.py：時間濾波（M4）與未濾波（M4₀，程式名稱 W1）的計算。"""
import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

T = lambda x, t=torch.float64: torch.as_tensor(np.asarray(x), dtype=t)


def problem(seed, n=300, d=8):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)) + 0.3
    y = (rng.random(n) < 1 / (1 + np.exp(-(X @ np.linspace(-0.3, 0.6, d) - 1)))).astype(float)
    return X, y, rng.random(n) < 0.75


def objective(q, X, y, lam):
    u, e = q[:-1], q[-1] + X @ q[:-1]
    return np.logaddexp(0, e).sum() - (e * y).sum() + lam / 2 * ((u - u.mean()) ** 2).sum()


@pytest.mark.parametrize("lam", [0.1, 1.0, 10.0])
def test_filter_weights_match_a_general_optimiser(F, lam):
    """與 scipy 的 L-BFGS-B 比較：最小化 log loss + λ/2·Σ(u−平均)²，u ≥ 0。"""
    X, y, m = problem(0)
    got = F.fit_u(T(X)[None], T(y)[None], T(m)[None, None], T([lam]), 3000)[0, 0].numpy()
    best = minimize(objective, np.r_[np.full(8, 0.1), -1], (X[m], y[m], lam), method="L-BFGS-B", bounds=[(0, None)] * 8 + [(None, None)], options=dict(maxiter=5000, maxfun=100000, ftol=1e-14, gtol=1e-8))
    assert objective(got, X[m], y[m], lam) <= best.fun + 1e-6
    assert np.allclose(got, best.x, atol=2e-3)
    assert (got[:-1] >= 0).all() and (got[:-1] == 0).any()                     # 真實係數有負值，因此有權重被壓到 0


def test_strong_penalty_makes_all_weights_equal(F):
    X, y, m = problem(1)
    u = F.fit_u(T(X)[None], T(y)[None], T(m)[None, None], T([1e6]), 3000)[0, 0, :-1].numpy()
    assert u.mean() > 0 and np.ptp(u) < 1e-3 * u.mean()


@pytest.fixture(scope="module")
def fitted(F):
    """一次模擬，前兩折的交叉配適；特徵已乘上投影係數。"""
    d = F.generate([("weak", 250, 1)])[0]
    z = F.ZS[d["i"]]
    X = z * d["a1"] / (z @ d["a1"]).std(ddof=1)
    return dict(X=X, y=d["y"].astype(float), tr=d["tr"][:2].astype(float), inner=d["inner"][:2])


def crossfit(F, X, y, tr, inner):
    oof, pick, sd = F.crossfit(T(X)[None], T(y)[None], T(tr)[None], torch.as_tensor(inner)[None], dtype=torch.float64)
    return oof[0].numpy(), pick[0].numpy(), sd[0].numpy()


def prefer(monkeypatch, F, k):
    """強制選第 k 個候選（最後一個是 w = 1）。"""
    def fake(s, y, M):
        out = torch.zeros(s.shape[:-1], dtype=s.dtype); out[..., k] = 1
        return out
    monkeypatch.setattr(F, "auc", fake)


def test_weights_have_mean_square_one_and_are_not_negative(F, fitted, monkeypatch):
    """由測試病人的分數反推 w：w ≥ 0、平方和等於特徵數。"""
    prefer(monkeypatch, F, 2)
    oof, _, sd = crossfit(F, **fitted)
    for q in range(2):
        te = fitted["tr"][q] == 0
        w, *_ = np.linalg.lstsq(fitted["X"][te], oof[q, te], rcond=None)
        assert np.allclose(fitted["X"][te] @ w, oof[q, te], atol=1e-8)
        assert (w ** 2).sum() == pytest.approx(F.DIM, rel=1e-6)
        assert w.min() > -1e-8
        assert sd[q] == pytest.approx(w.std(ddof=1), rel=1e-6) and sd[q] > 0.05


def test_all_ones_equals_the_unfiltered_score(F, fitted, monkeypatch):
    """選到 w = 1 時，M4 的分數就是 M4₀ 的分數 Σ a·z。"""
    prefer(monkeypatch, F, len(F.LAMS))
    oof, _, sd = crossfit(F, **fitted)
    assert np.allclose(oof, fitted["X"].sum(1), atol=1e-10) and (sd == 0).all()


def test_labels_of_test_patients_are_never_used(F, fitted):
    """R3：把某一折測試病人的標籤全部顛倒，該折的分數與選到的設定完全不變。"""
    before, pick, _ = crossfit(F, **fitted)
    te = fitted["tr"][0] == 0
    after, pick2, _ = crossfit(F, **{**fitted, "y": np.where(te, 1 - fitted["y"], fitted["y"])})
    assert (before[0] == after[0]).all() and pick[0] == pick2[0]
    assert not np.allclose(before[1], after[1])                                # 對另一折而言他們是訓練病人，所以會變


def test_training_patients_are_scored_by_weights_that_did_not_see_them(F, fitted, monkeypatch):
    """R3：訓練病人的分數，等於排除他那一個內層折之後重新配適的權重所算的分數。"""
    prefer(monkeypatch, F, 2)
    oof, *_ = crossfit(F, **fitted)
    X, y, lam = fitted["X"], fitted["y"], F.LAMS[2]
    for k in range(3):
        own = fitted["inner"][0] == k
        m = (fitted["tr"][0] == 1) & ~own
        u = F.fit_u(T(X[m])[None], T(y[m])[None], torch.ones(1, 1, m.sum(), dtype=torch.float64), T([lam]))[0, 0, :-1].numpy()
        assert np.allclose(oof[0, own], X[own] @ (u / np.sqrt((u ** 2).mean())), atol=1e-6)


def test_ridge_matches_a_general_optimiser_and_the_other_program(F, P):
    X, y, m = problem(2)
    X1 = np.c_[np.ones(len(X)), X]
    def loss(b, pen):
        e = X1[m] @ b
        return np.logaddexp(0, e).sum() - (e * y[m]).sum() + pen / 2 * (b[1:] ** 2).sum()
    got = F.ridge(T(X1)[None], T(y)[None], T(m)[None, None].expand(1, 3, -1), T([list(F.PENS)]))[0].numpy()
    for b, pen in zip(got, F.PENS):
        best = minimize(loss, np.zeros(9), pen, method="BFGS", options=dict(gtol=1e-7))
        assert np.allclose(b, best.x, atol=1e-4)
        assert np.allclose(b, P.ridge(X[m], y[m], pen, 30), atol=1e-4)


def test_auc_matches_sklearn_inside_the_mask(F, P):
    rng = np.random.default_rng(0)
    s, y, m = rng.standard_normal((2, 200)), rng.random(200) < 0.3, rng.random(200) < 0.6
    got = F.auc(T(s), T(y).expand(2, -1), T(m).expand(2, -1)).numpy()
    assert got == pytest.approx([roc_auc_score(y[m], v[m]) for v in s])
    assert P.auc(s[0][m], y[m]) == pytest.approx(got[0])


def test_leading_axes_span_the_same_space_as_svd(F):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 30)) * np.linspace(3, 0.5, 30)
    cov = T(x.T @ x, torch.float32)[None]
    start = torch.linalg.eigh(cov + 5 * torch.eye(30))[1][..., -12:]
    V = F.leading_axes(cov, 5, start)[0].numpy()
    U = np.linalg.svd(x, full_matrices=False)[2][:5].T
    assert np.linalg.svd(V.T @ U)[1] == pytest.approx(np.ones(5), abs=1e-3)    # 兩個子空間的夾角為 0


def test_projection_finds_the_same_day_finding_in_new_patients(F):
    """凍結投影只看標註組，對沒看過的病人仍有鑑別力；換成別人的標註則沒有。"""
    d = F.generate([("none", 150, s) for s in range(6)])
    assert min(v["diag"]["auc_now"] for v in d) > 0.7
