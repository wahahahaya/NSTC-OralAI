"""rho = 1 must give the original labels, loss and rewards; the soft labels must equal brute force."""
import torch, numpy as np, itertools
from common import Data
from core.algorithms.rollout import reachable_labels, supervised_loss, pick
from core.env_gpu import GpuEnv
from core.models.agent import AgentModel
from soft import SoftReach, soft_supervised_loss
D = Data(0); cfg = D.cfg; env, marks, rho = D.recorded("train"); q = D.queries("train")
from sklearn.metrics import roc_auc_score
for k in ("fuzzy", "logistic"):
    v = rho[k].cpu().numpy(); m = marks.cpu().numpy(); print("train graph rho", k, "AUROC %.3f mean right %.3f wrong %.3f" % (roc_auc_score(~m, v), v[~m].mean(), v[m].mean()), "deciles", np.quantile(v, [0, .1, .5, .9, 1]).round(3))
torch.manual_seed(0); reach = SoftReach(env, rho["ones"]); soft = SoftReach(env, rho["fuzzy"]); same = total = 0
for _ in range(20):
    s, r, o, t = q[torch.randint(len(q), (512,), device="cuda")].unbind(1)
    table, tab1, tabs = env.reachability(o, t, 2), reach.tables(o, t), soft.tables(o, t)
    here, now, pe, pr = s, torch.zeros_like(t), [s], []
    for step in range(3):
        act, f = env.next_actions(here, now, t, 150, pe, pr); h = 2 - step
        old, new, sl = reachable_labels(act, table, h, here, o), reach.labels(act, f, tab1, h, here, o), soft.labels(act, f, tabs, h, here, o)
        assert torch.equal(old.float(), new), step
        assert torch.equal(sl > 0, old); assert (sl <= 1).all()
        same += int(old.sum()); total += old.numel()
        w = torch.where(old.any(1, keepdim=True), old.float(), (act[:, :, 0] != env.rPAD).float()); c = torch.multinomial(w, 1)
        rr, here, now = pick(act, c); pe, pr = pe + [here], pr + [rr]
print("labels equal the original; positives", same, "of", total)
for seed in (0, 1):
    out = []
    for fn in (lambda ag, *x: supervised_loss(ag, env, cfg, *x), lambda ag, *x: soft_supervised_loss(ag, env, cfg, reach, *x)):
        torch.manual_seed(seed); ag = AgentModel(cfg).cuda(); s, r, o, t = q[torch.randint(len(q), (512,), device="cuda")].unbind(1)
        out.append(fn(ag, s, r, o, t)[0].item())
    print("first-batch loss original / new", out); assert abs(out[0] - out[1]) < 1e-3
# brute force on a small random graph
rng = np.random.default_rng(1); n = 12
F = np.stack([rng.integers(0, n, 60), rng.integers(0, 3, 60), rng.integers(0, n, 60), rng.integers(1, 20, 60)], 1); F = F[F[:, 0] != F[:, 2]]
R = rng.uniform(.05, 1, len(F)); e2 = GpuEnv(F, n, 3, "cuda"); sr = SoftReach(e2, torch.tensor(R, dtype=torch.float32, device="cuda"))
E = [(a, b, d, w) for (a, _, b, d), w in zip(F.tolist(), R)] + [(b, a, d, w) for (a, _, b, d), w in zip(F.tolist(), R)]
def V(h, u, d, ans, qt):
    if u == ans: return 1.0
    return 0.0 if h == 0 else max([w * V(h - 1, b, dd, ans, qt) for a, b, dd, w in E if a == u and d <= dd < qt] + [0.0])
ans, qt = torch.arange(n, device="cuda"), torch.tensor(rng.integers(5, 21, n), device="cuda"); T = sr.tables(ans, qt); worst = 0
for h, qi, u, d in itertools.product((1, 2), range(n), range(n), range(0, 20, 3)):
    x = max(float(u == qi), T[h][qi, sr.position(torch.tensor([u], device="cuda"), torch.tensor([d], device="cuda"))].item() / 65535) if d < 21 else 0
    worst = max(worst, abs(x - V(h, u, d, qi, int(qt[qi]))))
print("largest difference from brute force", worst); assert worst < 1e-4
