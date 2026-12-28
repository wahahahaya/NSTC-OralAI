"""python train.py --rel ones|fuzzy|logistic|oracle --seed S [--out runs --debug N]. Continues from last.pt if it exists."""
import argparse, json, os, random, time
from pathlib import Path
import numpy as np, torch
from common import Data
from core.algorithms.a2c import A2C
from core.models.agent import AgentModel
from engines.evaluator import evaluate, summary
from soft import SoftReach, soft_sample_walk, soft_supervised_loss
p = argparse.ArgumentParser(); p.add_argument("--rel", required=True); p.add_argument("--seed", type=int, required=True)
p.add_argument("--out", default="runs"); p.add_argument("--debug", type=int, default=0); a = p.parse_args()
torch.cuda.set_per_process_memory_fraction(0.085)
out = Path(a.out) / f"{a.rel}_seed{a.seed}"; out.mkdir(parents=True, exist_ok=True)
if (out / "done.json").exists():
    print("already done", out); raise SystemExit
def log(*x):
    s = time.strftime("%m-%d %H:%M:%S ") + " ".join(map(str, x)); print(s, flush=True); open(out / "train.log", "a").write(s + "\n")
D = Data(a.seed); cfg = D.cfg
if a.debug: cfg.update(sl_epochs=2, rl_epochs=2, valid_epoch=1)
env, marks, rho = D.recorded("train"); rho = rho[a.rel]
venv, vmarks, _ = D.recorded("valid"); valid = D.queries("valid")
first = D.splits["train"]; assert first[:, 3].max() < D.first_valid
train = D.queries("train"); reach = SoftReach(env, rho)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
agent = AgentModel(cfg).cuda()
adam = lambda: torch.optim.Adam(agent.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
a2c = A2C(rel_num=cfg["num_rel"], value_loss_coef=cfg["value_loss_coef"], path_length=3, gamma=cfg["gamma"], ita=cfg["ita"], zita=cfg["zita"])
opt, start, best, history = adam(), 0, -1.0, []
plan = [("SL", i) for i in range(1, cfg["sl_epochs"] + 1)] + [("RL", i) for i in range(1, cfg["rl_epochs"] + 1)]
if (out / "last.pt").exists():
    z = torch.load(out / "last.pt", weights_only=False)
    agent.load_state_dict(z["agent"]); opt.load_state_dict(z["opt"]); start, best, history, a2c.now_epoch = z["done"], z["best"], z["history"], z["now"]
    torch.set_rng_state(z["rng"]); torch.cuda.set_rng_state(z["crng"]); log("resume after", plan[start - 1])
else:
    log("start", a.rel, a.seed, "train facts", len(marks), "rho right/wrong %.3f %.3f" % (rho[~marks].mean(), rho[marks].mean()))
trace = []
for i in range(start, len(plan)):
    stage, epoch = plan[i]
    if stage == "RL" and epoch == 1: opt = adam()
    agent.train(); t0, losses, info = time.time(), [], []
    order = torch.randperm(len(train), device="cuda")
    for j, b in enumerate(range(0, len(train), cfg["batch_size"])):
        if a.debug and j >= a.debug: break
        s, r, o, t = train[order[b:b + cfg["batch_size"]]].unbind(1)
        if stage == "SL":
            loss, hit = soft_supervised_loss(agent, env, cfg, reach, s, r, o, t); info.append(hit)
        else:
            wl, lg, vals, end, prod = soft_sample_walk(agent, env, cfg, rho, s, r, t)
            reward, _ = a2c.get_reward(end, o); info.append(reward.mean()); reward = reward * prod
            loss = a2c.calc_a2c_loss(wl, lg, vals, a2c.calc_cum_discounted_reward(reward)); a2c.now_epoch += 1
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg["clip_gradient"]); opt.step()
        losses.append(loss.detach())
    L = torch.stack(losses); assert torch.isfinite(L).all(); trace += L.tolist() if a.debug else []
    log(stage, epoch, "loss %.4f arrive %.4f %.1fs peak %.1fGB" % (L.mean(), torch.stack(info).mean(), time.time() - t0, torch.cuda.max_memory_reserved() / 2**30))
    if epoch % cfg["valid_epoch"] == 0:
        m = summary(evaluate(agent, venv, cfg, valid[:512] if a.debug else valid, D.truth, vmarks)); history.append({"stage": stage, "epoch": epoch, **m})
        log("VALID", stage, epoch, {k: round(v, 4) for k, v in m.items()})
        if m["mrr"] > best:
            best = m["mrr"]; torch.save({"agent": agent.state_dict(), "stage": stage, "epoch": epoch, "valid": m}, out / "best.pt")
    if epoch % 5 == 0:
        torch.save({"agent": agent.state_dict(), "opt": opt.state_dict(), "done": i + 1, "best": best, "history": history, "now": a2c.now_epoch,
                    "rng": torch.get_rng_state(), "crng": torch.cuda.get_rng_state()}, out / "last.tmp"); os.replace(out / "last.tmp", out / "last.pt")
(out / "done.json").write_text(json.dumps({"history": history, "best": best, "trace": trace}, indent=1)); log("DONE")
