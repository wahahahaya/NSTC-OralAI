"""Summary of p8_rows_v44.jsonl -> p8_v44.json. Usage: python summary_v44.py"""
import json, os
import numpy as np
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); rows = [json.loads(l) for l in open(os.path.join(HERE, "results/raw", "p8_rows_v44.jsonl")) if l.endswith("}\n")]; rows = [r for r in rows if r["seed"] < 300]   # 300 complete replicates per cell
def table(rows, which=1):                      # which: 1 bootstrap p, 2 normal p
    out = []
    for sch in ("single", "rep_auc", "rep_pred"):
        for s in ("none", "signal_weak", "signal", "shortcut"):
            for e in (50, 100, 150, 200, 250, 300):
                q = [r for r in rows if r["scenario"] == s and r["target"] == e]
                if not q: continue
                win = lambda r, k: r[sch][k][which] < 0.05 and r[sch][k][0] > 0; lose = lambda r, k: r[sch][k][which] < 0.05 and r[sch][k][0] < 0
                m = lambda f: round(float(np.mean([f(r) for r in q])), 4)
                out.append(dict(scheme=sch, scenario=s, events=e, n=len(q), m2=m(lambda r: r[sch]["m2"]), gain=m(lambda r: r[sch]["m3_m2"][0]), gain_sd=round(float(np.std([r[sch]["m3_m2"][0] for r in q])), 4), boot_se=m(lambda r: r[sch]["m3_m2"][3]),
                    gain_swap=m(lambda r: r[sch]["swap_m2"][0]), m3_m2_win=m(lambda r: win(r, "m3_m2")), m3_m2_lose=m(lambda r: lose(r, "m3_m2")),
                    m3_swap_win=m(lambda r: win(r, "m3_swap")), m3_swap_lose=m(lambda r: lose(r, "m3_swap")), m3_fine_win=m(lambda r: win(r, "m3_fine")), m3_fine_lose=m(lambda r: lose(r, "m3_fine")),
                    claim=m(lambda r: win(r, "m3_m2") and win(r, "m3_swap")), claim_fine=m(lambda r: win(r, "m3_m2") and win(r, "m3_fine"))))
    return out
if __name__ == "__main__":
    a, b = table(rows), table(rows, 2)
    json.dump(dict(patients=1000, bootstrap=1000, repeats=5, note="win/lose: two-sided p<0.05 with positive/negative difference; claim: beats M2 and the swap control", bootstrap_p=a, normal_p=b), open(os.path.join(HERE, "results", "p8_v44.json"), "w"), indent=1)
    print(len(rows)); print("scheme scen ev n m2 gain sd se gswap | >M2 <M2 | >sw <sw | >fine <fine | claim claim_fine | normal-p claim, fine")
    for x, y in zip(a, b): print(x["scheme"], x["scenario"], x["events"], x["n"], x["m2"], x["gain"], x["gain_sd"], x["boot_se"], x["gain_swap"], "|", x["m3_m2_win"], x["m3_m2_lose"], "|", x["m3_swap_win"], x["m3_swap_lose"], "|", x["m3_fine_win"], x["m3_fine_lose"], "|", x["claim"], x["claim_fine"], "|", y["claim"], y["claim_fine"])
