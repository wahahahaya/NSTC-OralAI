"""Heat arrays (no image) of one patient for wF seed 0 and F seed 0, and the lift/rank of all patients for the two findings."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_wfirst as R
from run_wfirst import AL, BASE, HERE
from methods.NTSC_p7.build_z import box_edges
R.use_new_order()
P, ROOT = str(R.paths.get("example_patient")), R.paths.get("oral_code")
config = torch.load(BASE / "experiments/fold_0.pt", map_location="cpu", weights_only=False)["config"]
table, names, sentences, named, labels, *_ = R.read_inputs(config, torch.device("cpu"))
k = table.index[table["patient_id"] == P][0]
fold = int(table["fold"][k])
new = [torch.load(HERE / f"folds/fold_{j}.pt", map_location="cpu", weights_only=False) for j in range(5)]
old = torch.load(BASE / f"experiments/fold_{fold}.pt", map_location="cpu", weights_only=False)
f = new[fold]
row = int(np.flatnonzero(f["test"] == k)[0])
A, w = f["models"]["wF0"]
assert torch.equal(A, old["steps"]["F"][0])
with np.load(BASE / "z" / f"{P}.npz") as s:
    lab, inside, padding = s["lab"], s["inside"], s["padding"]
    z = torch.from_numpy(s["z"][inside]).float()
with np.load(BASE / "extra" / f"{P}.npz") as s:
    teeth = s["teeth"]
cutting = yaml.safe_load((ROOT / "methods/NTSC/configs/cutting.yaml").read_text())
CELL = 8
shape = (lab.shape[0] * CELL, lab.shape[1] * CELL)
box = [float(x) for x in box_edges(shape, cutting["tooth_box"])]
crop = yaml.safe_load((ROOT / "methods/NTSC_p7/configs/data.yaml").read_text())["crop"]
out = HERE / "heat"
out.mkdir(exist_ok=True)
t35 = teeth[teeth[:, 0] == 35][0]
m = config["tooth"]
meta = {"patient": P, "fold": fold, "seed": 0, "tau_F": f["tau_F"], "grid_shape": list(lab.shape), "cell_px": CELL, "working_image_shape_hw": list(shape),
        "padding_top_and_content_height": padding.tolist(), "box_abcd_rows_a_b_cols_c_d": box, "original_screen_capture_shape_hw": [922, 1722],
        "original_crop_rows_cols": crop, "scale_working_per_cropped_original_px": 2048 / (crop[3] - crop[2]),
        "teeth_columns": ["fdi", "x1", "y1", "x2", "y2", "confidence"], "teeth_found": teeth.round(2).tolist(), "tooth35_box_working_xyxy": t35[1:5].round(2).tolist(),
        "tooth35_box_in_4_DPR_xyxy": [round(float(v), 2) for v in (t35[1] - int(box[2]), t35[2] - int(box[0]), t35[3] - int(box[2]), t35[4] - int(box[0]))],
        "coordinates": "grid cell (r, c) covers working-image rows 8r..8r+8, columns 8c..8c+8. 4_DPR.png = working image[int(a):int(b), int(c):int(d)], so "
                       "png x = working x - int(c), png y = working y - int(a). NaN = outside the evaluated box.",
        "original_colouring_5_heatmap": "low, high = 50th and 99.5th percentile of heat inside the box (cells); strength = clip((heat-low)/(high-low)); YlOrRd(0.25+0.75*strength); opacity 0.85*strength",
        "findings": {}}
arrays = {"lab": lab, "inside_grid": inside[lab]}
runs = {"z": f["runs"]["z"], **{r: f["runs"][r] for r in ("F0", "F1", "F2", "wF0", "wF1", "wF2")}, "Fw0_original": old["runs"]["Fw0"]}
for name in ("periapical_radiolucency", "residual_root"):
    l = names.index(name)
    for run, heat in (("wF", AL.finding_heat(z, f["means"], A, w)), ("F", AL.finding_heat(z, f["means"], A))):
        full = np.full(len(inside), np.nan, np.float32)
        full[inside] = heat[:, l].numpy()
        grid = full[lab].astype(np.float32)
        arrays[f"{name}_{run}"] = grid
        np.save(out / f"{P}_{name}_{run}_heat.npy", grid)
    x, y = arrays[f"{name}_wF"], arrays[f"{name}_F"]
    ok = ~np.isnan(x)
    found = set(teeth[:, 0].astype(int))
    meta["findings"][name] = {"teeth_in_record": sorted(named[k][l]), "of_these_found_by_detector": sorted(named[k][l] & found),
                              "lift": {r: round(float(v["lift"][row, l]), 3) for r, v in runs.items()}, "tooth_rank": {r: round(float(v["tooth"][row, l]), 3) for r, v in runs.items()},
                              "correlation_wF_F_heat": round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 4)}
# every patient with a named tooth that was found
rows = []
for j, g in enumerate(new):
    for i, t in enumerate(g["test"]):
        for name in ("periapical_radiolucency", "residual_root"):
            l = names.index(name)
            if not np.isnan(g["runs"]["wF0"]["lift"][i, l]):
                rows.append({"finding": name, "patient_id": table["patient_id"][t], "fold": j, "named_teeth": " ".join(map(str, sorted(named[t][l]))),
                             **{f"{q}_{r}": round(float(g["runs"][r][key][i, l]), 3) for q, key in (("lift", "lift"), ("rank", "tooth")) for r in ("z", "F0", "wF0")}})
d = pd.DataFrame(rows)
d["place_by_lift_wF0"] = d.groupby("finding")["lift_wF0"].rank(ascending=False, method="min").astype(int)
d["place_by_lift_F0"] = d.groupby("finding")["lift_F0"].rank(ascending=False, method="min").astype(int)
d = d.sort_values(["finding", "place_by_lift_wF0"])
d.to_csv(out / "lift_all_patients.csv", index=False)
for name, g in d.groupby("finding"):
    me = g[g["patient_id"] == P].iloc[0]
    meta["findings"][name].update({"patients_with_named_tooth_found": len(g), "place_by_lift_wF0": int(me["place_by_lift_wF0"]), "place_by_lift_F0": int(me["place_by_lift_F0"]),
                                   "median_lift_wF0": round(float(g["lift_wF0"].median()), 3), "quartiles_lift_wF0": g["lift_wF0"].quantile([.25, .75]).round(3).tolist(),
                                   "share_lift_wF0_below_1": round(float((g["lift_wF0"] < 1).mean()), 3)})
    print(g.head(12).to_string(index=False)); print(g.tail(6).to_string(index=False))
np.savez_compressed(out / f"{P}_heat.npz", box=np.array(box), padding=padding, tooth35_xyxy=t35[1:5], teeth=teeth, **arrays)
from PIL import Image
for q in sorted((BASE / "experiments/four_findings").glob(f"*/*{P}/4_DPR.png")):
    with Image.open(q) as im:
        meta["4_DPR_size_wh"] = list(im.size)
meta["int_box_size_wh"] = [int(box[3]) - int(box[2]), int(box[1]) - int(box[0])]
(out / f"{P}_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
print(json.dumps({**meta, "teeth_found": "..."}, indent=1, ensure_ascii=False))
