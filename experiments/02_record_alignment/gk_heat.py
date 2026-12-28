"""Heat maps of F(z) * g_k (stored weights, no training) for fig. 11, compared with the grids of F(w_f * z)."""
import argparse, json, logging, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
OLD = Path(__file__).resolve().parent
sys.path.insert(0, str(OLD))
import run_wfirst as R                                   # sets the module stand-ins; use_new_order() is NOT called
AL, BASE = R.AL, R.BASE
P = str(R.paths.get("example_patient"))
ap = argparse.ArgumentParser(); ap.add_argument("--log", default="outputs/gk_heat.log"); a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(a.log, mode="w")])
log = logging.info
config = torch.load(BASE / "experiments/fold_0.pt", map_location="cpu", weights_only=False)["config"]
table, names, sentences, named, labels, *_ = R.read_inputs(config, torch.device("cpu"))
k = table.index[table["patient_id"] == P][0]; fold = int(table["fold"][k])
old = [torch.load(BASE / f"experiments/fold_{j}.pt", map_location="cpu", weights_only=False) for j in range(5)]
new = torch.load(OLD / f"folds/fold_{fold}.pt", map_location="cpu", weights_only=False)
f = old[fold]; A, g = f["steps"]["Fw"]; assert torch.equal(A, new["models"]["wF0"][0])
log("fold %d, g range %.3f-%.3f, tau etc unchanged", fold, g.min(), g.max())
row = int(np.flatnonzero(f["test"] == k)[0])
with np.load(BASE / "z" / f"{P}.npz") as s:
    lab, inside = s["lab"], s["inside"]; z = torch.from_numpy(s["z"][inside]).float()
heat = AL.finding_heat(z, f["means"], A, g); assert torch.isfinite(heat).all()
grids, out = {"lab": lab, "inside_grid": inside[lab]}, {}
prev = np.load(OLD / "heat" / f"{P}_heat.npz")
for name in ("periapical_radiolucency", "residual_root"):
    l = names.index(name); full = np.full(len(inside), np.nan, np.float32); full[inside] = heat[:, l].numpy(); grid = full[lab]
    grids[f"{name}_Fg"] = grid; b = prev[f"{name}_wF"]; ok = ~np.isnan(grid)
    c = slice(16, 136), slice(32, 232); top = lambda x: x[c] >= np.percentile(x[c], 95)
    x, y = top(grid), top(b)
    lifts = np.concatenate([o["runs"]["Fw0"]["lift"][:, l] for o in old]); lifts = lifts[~np.isnan(lifts)]
    mine = float(f["runs"]["Fw0"]["lift"][row, l])
    out[name] = {"corr_with_wF": float(np.corrcoef(grid[ok], b[ok])[0, 1]), "hottest5pct_overlap": float((x & y).sum() / x.sum()), "lift_Fw0": mine,
                 "place": int((lifts > mine).sum() + 1), "of": int(len(lifts)), "g_row": [float(g[l].min()), float(g[l].max())]}
    log("%s %s", name, out[name])
np.savez_compressed(f"outputs/{P}_gk_heat.npz", **grids); json.dump(out, open("outputs/gk_heat.json", "w"), indent=1)
