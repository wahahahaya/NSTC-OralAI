"""Collect old seed0 runs and the new runs; patient bootstrap. Writes results.json, results.md. Works with any number of finished runs."""
from common import *
import json, numpy as np
from methods.NTSC.core.datasets.masking import FINDINGS
B = 10000
def load(f, c, s):
    p = (OLD/f"runs/aidpr_embeddinggemma_box_16384_no-{f}_{c}_seed0" if s == 0 else HERE/f"runs/no-{f}_{c}_seed{s}")
    if not (p/"metrics.json").exists(): return None
    t = pd.read_csv(p/"val_images.csv"); t = t[t.finding == f].set_index("image_id")
    return t[["patient_id","auroc","hit"]].astype({"hit": float})
R = {(f,c,s): load(f,c,s) for f in FINDINGS for c,S in (("facts",range(3)),("names",range(3)),("shuffled",range(5))) for s in S}
R = {k:v for k,v in R.items() if v is not None}
pats = manifest("nl_val").patient_id.unique(); ix = {p:i for i,p in enumerate(pats)}
W = np.random.default_rng(0).multinomial(len(pats), np.full(len(pats),1/len(pats)), B)      # same patients drawn for all findings
def boot(v, pid):
    i = np.array([ix[p] for p in pid]); n=len(pats)
    return W @ np.bincount(i,weights=v,minlength=n) / np.maximum(W @ np.bincount(i,minlength=n),1)
rng = np.random.default_rng(1)
def both(f, c, m):
    """(B,): patients resampled (same W) AND seeds / arrangements of this finding and condition resampled with replacement."""
    ss = [s for s in range(5) if (f,c,s) in R]; runs = np.stack([boot(R[f,c,s][m].to_numpy(), R[f,c,s].patient_id) for s in ss])
    return np.stack([runs[rng.integers(len(ss), size=B), np.arange(B)] for _ in ss]).mean(0)
def stat(x, d): 
    p = min(1.0, 2*min((np.sum(d<=0)+1)/(B+1), (np.sum(d>=0)+1)/(B+1)))
    return {"diff": float(x), "ci": [float(q) for q in np.quantile(d,[.025,.975])], "p": float(p)}
out = {"metrics": {}, "runs": {f"{f}|{c}|{s}": {m: float(v[m].mean()) for m in ("auroc","hit")} for (f,c,s),v in R.items()},
       "n": {f: {"images": len(R[f,"facts",0]), "patients": int(R[f,"facts",0].patient_id.nunique())} for f in FINDINGS}}
md = ["# P6 multi-seed (nl_val, held-out finding only)", f"Patient bootstrap, {B} samples, two-sided p; seeds/shuffles averaged per image first. '+runs': patients and training runs (seeds, arrangements) resampled together. nl_val also served early stopping (trained findings only). Shuffled run s = arrangement s and training seed s together. Provisional facts."]
for m in ("auroc","hit"):
    T, D, D2 = {}, {"shuffled":[], "names":[]}, {"shuffled":[], "names":[]}
    for f in FINDINGS:
        row = {}; avg = {}
        for c in ("facts","shuffled","names"):
            ss = [s for s in range(5) if (f,c,s) in R]
            avg[c] = pd.concat([R[f,c,s][m] for s in ss],axis=1).mean(axis=1); each=[float(R[f,c,s][m].mean()) for s in ss]
            row[c] = {"mean": float(np.mean(each)), "each": each, "min": min(each), "max": max(each), "sd": float(np.std(each,ddof=1)) if len(each)>1 else None}
        pid = R[f,"facts",0].patient_id
        for c in D:
            d = avg["facts"] - avg[c]; assert d.notna().all()
            b = boot(d.to_numpy(), pid.loc[d.index]); D[c].append((d.mean(), b)); row["facts-"+c] = stat(d.mean(), b)
            b2 = both(f,"facts",m) - both(f,c,m); D2[c].append(b2); q = stat(d.mean(), b2); row["facts-"+c].update(ci_patients_and_runs=q["ci"], p_patients_and_runs=q["p"])
        row["facts_mean_above_all_shuffles"] = row["facts"]["mean"] > row["shuffled"]["max"]
        row["facts_seed0_above_all_shuffles"] = row["facts"]["each"][0] > row["shuffled"]["max"]
        row["rank_of_facts_mean"] = 1 + sum(x >= row["facts"]["mean"] for x in row["shuffled"]["each"])
        T[f] = row
    mean = {c: {"mean": float(np.mean([T[f][c]["mean"] for f in FINDINGS]))} for c in ("facts","shuffled","names")}
    for c in mean:
        k = min(len(T[f][c]["each"]) for f in FINDINGS); mean[c]["each"] = [float(np.mean([T[f][c]["each"][i] for f in FINDINGS])) for i in range(k)]
    for c in D: mean["facts-"+c] = stat(np.mean([x for x,_ in D[c]]), np.mean([b for _,b in D[c]],0))
    for c in D: q = stat(mean["facts-"+c]["diff"], np.mean(D2[c],0)); mean["facts-"+c].update(ci_patients_and_runs=q["ci"], p_patients_and_runs=q["p"])
    # also over the 7 findings as units (they are the units one generalises to): exact sign-flip test
    import itertools
    for c in D:
        x = np.array([v for v,_ in D[c]]); s = np.array([np.mean(x*np.array(g)) for g in itertools.product([1,-1],repeat=len(x))])
        mean["facts-"+c]["p_findings_signflip"] = float(np.mean(np.abs(s) >= abs(x.mean())-1e-12)); mean["facts-"+c]["findings_positive"] = int((x>0).sum())
    mean["findings_facts_mean_above_all_shuffles"] = [f for f in FINDINGS if T[f]["facts_mean_above_all_shuffles"]]
    out["metrics"][m] = {"findings": T, "mean": mean}
    g = lambda r: f"{r['mean']:.3f}" + (f" ({min(r['each']):.3f}–{max(r['each']):.3f}, n={len(r['each'])})" if len(r['each'])>1 else " (n=1)")
    h = lambda r: f"{r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] p={r['p']:.4f}; +runs [{r['ci_patients_and_runs'][0]:+.3f}, {r['ci_patients_and_runs'][1]:+.3f}] p={r['p_patients_and_runs']:.4f}"
    md += ["", f"## {m}", "| held-out | facts | shuffled | names | facts-shuffled | facts-names | rank of facts among shuffles |", "|---|---|---|---|---|---|---|"]
    md += [f"| {f} | {g(T[f]['facts'])} | {g(T[f]['shuffled'])} | {g(T[f]['names'])} | {h(T[f]['facts-shuffled'])} | {h(T[f]['facts-names'])} | {T[f]['rank_of_facts_mean']}/{len(T[f]['shuffled']['each'])+1} |" for f in FINDINGS]
    md += [f"| mean of 7 | {g(mean['facts'])} | {g(mean['shuffled'])} | {g(mean['names'])} | {h(mean['facts-shuffled'])} | {h(mean['facts-names'])} | above all in {len(mean['findings_facts_mean_above_all_shuffles'])}/7 |",
           "", f"Findings as units (sign flip, 7): facts-shuffled p={mean['facts-shuffled']['p_findings_signflip']:.3f}, {mean['facts-shuffled']['findings_positive']}/7 positive; facts-names p={mean['facts-names']['p_findings_signflip']:.3f}, {mean['facts-names']['findings_positive']}/7 positive",
           "", "Shuffled, each arrangement: " + "; ".join(f"{f}: {', '.join(f'{x:.3f}' for x in T[f]['shuffled']['each'])}" for f in FINDINGS)]
(HERE/"results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)); (HERE/"results.md").write_text("\n".join(md)+"\n"); print("\n".join(md)); print(len(R), "runs")
