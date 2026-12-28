"""python eval_seed.py S [--quick]. lambda chosen on validation only, then the test graph with 30% false facts and the clean one."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from common import Data
import paths
from core.models.agent import AgentModel
from engines.evaluator import evaluate, summary
torch.cuda.set_per_process_memory_fraction(0.12)
S, quick = int(sys.argv[1]), "--quick" in sys.argv; LAMBDAS = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
D = Data(S); runs = Path("runs"); names = [r for r in ("ones", "fuzzy", "logistic", "oracle") if (runs / f"{r}_seed{S}/done.json").exists()]
out = Path("eval_quick" if quick else "eval"); out.mkdir(exist_ok=True)
def load(path):
    a = AgentModel(D.cfg).cuda(); z = torch.load(path, weights_only=False); a.load_state_dict(z["agent"]); return a, (z["stage"], z["epoch"])
agents = {r: load(runs / f"{r}_seed{S}/best.pt") for r in names}
agents["p9clean"] = load(paths.get("clean_models") / f"seed{S}/best.pt")
arms = [("A", "ones", None), ("P9", "p9clean", None), ("P9+B-fuzzy", "p9clean", "fuzzy")]
for x in ("fuzzy", "logistic", "oracle"):
    arms.append((f"B-{x}", "ones", x))
    if x in names: arms += [(f"C-{x}", x, None), (f"D-{x}", x, x)]
from sklearn.metrics import roc_auc_score
venv, vm, vr = D.recorded("valid"); valid = D.queries("valid"); valid = valid[:512] if quick else valid
opts = lambda rho, x, lam: {} if x is None else {"log_rho": rho[x].log(), "strength": lam}
tuning, chosen = {}, {}
for arm, model, x in arms:
    if x is None: continue
    tuning[arm] = {l: summary(evaluate(agents[model][0], venv, D.cfg, valid, D.truth, vm, **opts(vr, x, l))) for l in LAMBDAS}
    chosen[arm] = max(LAMBDAS, key=lambda l: tuning[arm][l]["mrr"])
    print(time.strftime("%H:%M:%S"), S, arm, "lambda", chosen[arm], {l: (round(v["mrr"], 4), round(v["bad_evidence"], 4)) for l, v in tuning[arm].items()}, flush=True)
test = D.queries("test"); test = test[:512] if quick else test
rows, arrays = [], {}
for graph in ("test", "clean"):
    env, marks, rho = D.recorded(graph)
    auc = {k: float(roc_auc_score((~marks).cpu(), rho[k].cpu())) for k in ("fuzzy", "logistic")} if marks.any() else None
    for arm, model, x in arms:
        r = evaluate(agents[model][0], env, D.cfg, test, D.truth, marks, **opts(rho, x, chosen.get(arm)))
        rows.append({"seed": S, "graph": graph, "arm": arm, "lambda": chosen.get(arm), "best_epoch": agents[model][1], "mean_steps": float(r["steps"].mean()), **summary(r), "auc": auc})
        for k in ("rank", "bad", "steps"): arrays[f"{graph}|{arm}|{k}"] = r[k].astype(np.int16)
np.savez_compressed(out / f"seed{S}.npz", **arrays)
(out / f"seed{S}.json").write_text(json.dumps({"rows": rows, "tuning": tuning, "chosen": chosen}, indent=1))
for r in rows: print(r["graph"], r["arm"], "mrr %.4f h1 %.4f h10 %.4f bad %.4f evid %.4f steps %.2f" % (r["mrr"], r["hits1"], r["hits10"], r["bad_evidence"], r["has_evidence"], r["mean_steps"]))
