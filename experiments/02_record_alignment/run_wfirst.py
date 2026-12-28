"""P7 with the order F(z * w_l) instead of F(z) * w_l. Reuses the functions of the original experiments.py; changes no original file.

Order wF: patch vector for finding l = A (w_l * z), then the cosine to the sentences of l. Training as in the original: A first
(w absent, so step F is identical to the original), then w = exp(v) from 1 on the frozen A. Step F takes tau, lambda and epoch
that the original grid search chose (stored in fold_<k>.pt); step w has its own search over lambda and epoch, as in the original.
Runs: z, F<s>, wF<s>, wF_shuffled<k> (records exchanged inside age bands, A and w trained again, same order), no_textbook<s> (same order).
    python run_wfirst.py --folds 0 2 4 [--debug]
"""
import argparse, json, logging, sys, time
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.nn import functional as F
import paths                                                          # noqa: E402
sys.path.insert(0, str(paths.get("oral_code")))
# The original imports two helpers of a folder that is no longer on this machine (tools of the original repository). They read AIDPR
# masks and set up a log file; nothing here calls them, so empty stand-ins let the original modules load unchanged.
import types                                                          # noqa: E402
for _name, _attr in (("tools", None), ("tools.psg", "psg_to_npa"), ("tools.run_with_log", "setup_file_logging")):
    _module = types.ModuleType(_name)
    _module.__path__ = []
    if _attr:
        setattr(_module, _attr, lambda *a, _n=_name, **k: (_ for _ in ()).throw(RuntimeError(f"{_n} is a stand-in")))
    sys.modules[_name] = _module
from methods.NTSC_p7 import experiments as E                          # noqa: E402
from methods.NTSC_p7.core.algorithms import alignment as AL           # noqa: E402

BASE = paths.get("second_year_outputs")
HERE = Path(__file__).resolve().parent
log = logging.getLogger("p7.wfirst")
original_cosines = AL.cosines


def cosines_wfirst(z, text, owner, A=None, w=None):
    """(..., R): cosine of A (w_l * z) with every sentence r, l = finding of r. Without w: the original function."""
    if w is None:
        return original_cosines(z, text, owner, A, None)
    z = z.float()
    A = torch.eye(z.shape[-1], device=z.device) if A is None else A
    # length of A (w_l * z), one finding at a time;  A (w * z) . t = z . (w * A^T t)
    length = torch.stack([((z * w_l) @ A.t()).square().sum(-1) for w_l in w], -1).clamp_min(1e-24).sqrt()
    return z @ (w[owner] * (text @ A)).t() / length[..., owner]


def use_new_order():
    E.cosines = AL.cosines = cosines_wfirst          # in this process only


def read_inputs(config, device):
    stored = torch.load(BASE / "experiments/fold_0.pt", map_location="cpu", weights_only=False)
    table = pd.read_csv(BASE / "records.csv").set_index("patient_id").loc[stored["patients"]].reset_index()
    names = config["taught"] + config["untaught"]
    findings = pd.read_csv(BASE / "findings/findings.csv", keep_default_na=False).assign(text=lambda d: d["text"].str.lower())
    with np.load(BASE / "extra/text.npz") as f:
        position = {s: k for k, s in enumerate(f["sentences"].tolist())}
        vectors = {k: torch.from_numpy(f[k]).to(device) for k in f.files if k not in ("sentences", "scale")}
        scale = float(f["scale"])
    order = {p: k for k, p in enumerate(table["patient_id"])}
    sentences, named = ([[set() for _ in names] for _ in order] for _ in range(2))
    for row in findings[findings["patient_id"].isin(order) & findings["label"].isin(names)].itertuples():
        k, l = order[row.patient_id], names.index(row.label)
        sentences[k][l].add(position[row.text])
        named[k][l].update(int(t) for t in row.teeth.split())
    labels = np.array([[bool(x) for x in s] for s in sentences])
    part = np.full(len(table), -1)
    for k in range(config["folds"]):
        part[torch.load(BASE / f"experiments/fold_{k}.pt", map_location="cpu", weights_only=False)["test"]] = k
    assert (part >= 0).all()
    table["fold"] = part
    return table, names, sentences, named, labels, vectors, scale


def run_fold(spaces, table, labels, sentences, regions, fold, config, old, debug):
    bands, part = table["age_band"].to_numpy(str), table["fold"].to_numpy()
    outer, test = np.flatnonzero(part != fold), np.flatnonzero(part == fold)
    assert (test == old["test"]).all()
    is_inner = AL.balanced_parts(labels[outer], round(1 / config["inner_share"]), fold) == 0
    index, inner = outer[~is_inner], outer[is_inner]
    check = (inner, labels[inner])
    counts = [Counter(s for k in index for s in sentences[k][l]) for l in range(labels.shape[1])]
    pools = [sorted(c) for c in counts]
    score_pools = [sorted(c, key=lambda s: (-c[s], s))[:config["sentences_per_score"]] for c in counts]
    for space in spaces.values():
        space.set_sentences(pools, score_pools)
    first = spaces["first"]
    facts = {"means_max_abs_diff_to_stored": float((first.means - old["means"].to(first.means.device)).abs().max())}
    chosen_old = {c["run"]: c for c in old["chosen"]}
    runs, chosen, models = {}, [], {}
    t0 = time.time()

    def add(name, space, tau, A=None, w=None):
        rank, lift = E.tooth_scores(space, test, regions, config["hot_share"], A, w)
        runs[name] = {"score": E.scores_of(space, test, tau, A, w), "tooth": rank, "lift": lift}

    def step_F(space, target, b, seed):
        return E.train(space, index, target, "F", b["tau"], b["lambda"], int(b["epoch"]) if not debug else 2, seed, config)[0]

    def choose_w(space, A, tau):
        best = None
        for lam in config["lambda"]:
            value, epoch, inner_auroc = E.train(space, index, labels, "w", tau, lam, config["epochs"], 0, config, A, check)
            if best is None or inner_auroc > best["inner"]:
                best = {"tau": tau, "lambda": lam, "epoch": epoch, "inner": inner_auroc, "value": value}
        return best

    def step_w(space, target, b, seed, A):
        return E.train(space, index, target, "w", b["tau"], b["lambda"], b["epoch"], seed, config, A)[0]

    add("z", first, chosen_old["z"]["tau"])
    facts["z_score_max_abs_diff_to_stored"] = float(np.abs(runs["z"]["score"] - old["runs"]["z"]["score"]).max())
    for group in ("wF", "no_textbook"):
        source = "Fw" if group == "wF" else "no_textbook"
        b = chosen_old[f"{source}, step F"]
        own = [spaces[f"random{s}"] if group == "no_textbook" else first for s in range(config["seeds"])]
        A0 = step_F(own[0], labels, b, 0)
        if group == "wF":
            A_stored = old["steps"]["F"][0].to(A0.device)
            facts["A_seed0_retrained_vs_stored_max_abs"] = float((A0 - A_stored).abs().max())
            facts["A_stored_minus_I_max_abs"] = float((A_stored - torch.eye(len(A0), device=A0.device)).abs().max())
            add("F0_retrained", first, b["tau"], A0)
            A0 = A_stored                                   # seed 0: the stored A of the original
            one = torch.ones(labels.shape[1], len(A0), device=A0.device)
            facts["w1_wF_vs_F_score_max_abs"] = float(np.abs(E.scores_of(first, test, b["tau"], A0, one) - E.scores_of(first, test, b["tau"], A0)).max())
            h1, h0 = AL.finding_heat(first.z[test[0]], first.means, A0, one), AL.finding_heat(first.z[test[0]], first.means, A0)
            facts["w1_wF_vs_F_heat_max_abs"] = float((h1 - h0).abs().max())
        inner_F = float(np.nanmean(AL.label_auroc(E.scores_of(own[0], inner, b["tau"], A0), check[1])))
        best = choose_w(own[0], A0, b["tau"])
        chosen.append({"fold": fold, "run": f"{group}, step F (original choice)", **{k: b[k] for k in ("tau", "lambda", "epoch", "inner")}, "inner_now": inner_F})
        chosen.append({"fold": fold, "run": f"{group}, step w", **{k: v for k, v in best.items() if k != "value"}})
        log.info("fold %d %s chosen %s; %.1f min", fold, group, chosen[-2:], (time.time() - t0) / 60)
        for seed in range(config["seeds"]):
            A = A0 if seed == 0 else step_F(own[seed], labels, b, seed)
            w = best["value"] if seed == 0 else step_w(own[seed], labels, best, seed, A)
            add(f"{group}{seed}", own[seed], b["tau"], A, w)
            models[f"{group}{seed}"] = (A.cpu(), w.cpu())
            if group == "wF":
                add(f"F{seed}", first, b["tau"], A)
        if group == "wF":
            facts["F0_score_max_abs_diff_to_stored"] = float(np.abs(runs["F0"]["score"] - old["runs"]["F0"]["score"]).max())
            for seed in range(config["shuffles"]):
                order = AL.shuffle_in_bands(bands[index], seed)
                assert not (order == np.arange(len(index))).any() and (bands[index][order] == bands[index]).all()
                wrong = labels.copy()
                wrong[index] = labels[index][order]
                A = step_F(first, wrong, b, seed)
                w = step_w(first, wrong, best, seed, A)
                add(f"wF_shuffled{seed}", first, b["tau"], A, w)
                add(f"F_shuffled{seed}", first, b["tau"], A)
                models[f"wF_shuffled{seed}"] = (A.cpu(), w.cpu())
        log.info("fold %d %s done; %.1f min; %s", fold, group, (time.time() - t0) / 60, facts)
    return {"test": test, "runs": runs, "chosen": chosen, "models": models, "means": first.means.cpu(), "facts": facts, "tau_F": chosen_old["Fw, step F"]["tau"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    torch.set_num_threads(2)
    use_new_order()
    device = torch.device("cuda")
    out = HERE / ("folds_debug" if args.debug else "folds")
    out.mkdir(exist_ok=True)
    config = torch.load(BASE / "experiments/fold_0.pt", map_location="cpu", weights_only=False)["config"]
    table, names, sentences, named, labels, vectors, scale = read_inputs(config, device)
    log.info("%d DPRs, labels %s", len(table), dict(zip(names, labels.sum(0).tolist())))
    same = AL.balanced_parts(labels, config["folds"], 0)
    log.info("folds made again equal the stored folds: %s", bool((same == table["fold"].to_numpy()).all()))
    if args.debug:
        config = {**config, "epochs": 2, "shuffles": 1, "seeds": 2}
    t0 = time.time()
    z, inside = E.load_z(BASE / "z", table["patient_id"], device)
    spaces = {"first": E.Space(z, inside, vectors["first"], scale)}
    for s in range(config["seeds"]):
        other = torch.zeros_like(z)
        for k, p in enumerate(table["patient_id"]):
            with np.load(BASE / "extra" / f"{p}.npz") as f:
                part = torch.from_numpy(f["z"][s])
            assert len(part) == int(inside[k].sum())
            other[k, :len(part)] = part.to(device)
        spaces[f"random{s}"] = E.Space(other, inside, vectors[f"random{s}"], scale)
    regions = E.tooth_regions(table["patient_id"], named, BASE / "z", BASE / "extra", config["tooth"], device)
    log.info("loaded after %.1f min, z %s, %.1f GB", (time.time() - t0) / 60, tuple(z.shape), torch.cuda.memory_allocated() / 1e9)
    for fold in args.folds:
        old = torch.load(BASE / f"experiments/fold_{fold}.pt", map_location="cpu", weights_only=False)
        content = run_fold(spaces, table, labels, sentences, regions, fold, config, old, args.debug)
        torch.save({**content, "config": config, "patients": table["patient_id"].tolist()}, out / f"fold_{fold}.pt")
        log.info("fold %d stored after %.1f min, peak %.1f GB", fold, (time.time() - t0) / 60, torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main()
