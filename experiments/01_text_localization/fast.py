"""Same mathematics as the NTSC trainer, less work and fewer GPU round trips (the GPUs are shared):
- batch_loss: the loss reads z only at patches that occur in a row, so the queries of the LAST transformer layer are computed
  for those patches only (keys and values still come from all patches); patch counts and indices are found on the CPU.
- evaluate: model and scores on the GPU, cell AUROC / hit rate with the original functions on the CPU."""
import ctypes, math
import numpy as np, pandas as pd, torch
from torch.nn import functional as F
from methods.NTSC.core.algorithms.losses import multi_positive_loss
from methods.NTSC.core.algorithms.metrics import cell_auroc, finding_scores, top_area_hit
from methods.NTSC.core.datasets.masking import FINDINGS
from methods.NTSC.core.models.aligner import to_cell_grid

def sleep_while_waiting():
    """Blocking sync: a process that waits for the GPU does not burn a CPU core. Call before the first CUDA use."""
    c = ctypes.CDLL("libcuda.so.1"); c.cuInit(0); d = ctypes.c_int(); c.cuDeviceGet(ctypes.byref(d), 0)
    return c.cuDevicePrimaryCtxSetFlags_v2(d, 4)

def embed(model, levels, lab, geometry, count):
    grid = 0
    for k, level in enumerate(levels):
        normed = (level.flatten(1).t().float() - getattr(model, f"mean{k}")) / getattr(model, f"std{k}")
        small = model.linear[k](normed).t().unflatten(1, level.shape[1:]).float()
        grid = grid + to_cell_grid(small, model.cells[k], lab.shape)
    f = grid.flatten(1).t()
    x = torch.zeros(len(geometry), f.shape[1], dtype=f.dtype, device=f.device).index_add_(0, lab.reshape(-1), f) / count[:, None]
    size = torch.log2(geometry[:, 2:] / 64) / 4
    where = torch.cat([geometry[:, :2] / 2048, size], 1)[..., None] * model.frequencies
    return x + model.position(torch.cat([where.sin(), where.cos()], -1).flatten(1))

def last(b, x, keep):
    q, k, v = b.qkv(b.norm1(x)).unflatten(-1, (3, b.heads, -1)).permute(1, 2, 0, 3)[:, None].unbind(0)
    y = x[keep] + b.out(F.scaled_dot_product_attention(q[:, :, keep], k, v)[0].transpose(0, 1).flatten(1))
    return y + b.mlp(b.norm2(y))

def counts(item):
    return torch.bincount(item["lab"].flatten(), minlength=len(item["geometry"])).clamp(min=1)

def batch_loss(model, items, text_vectors, text_finding, fact_weight, device):
    up = lambda x: x.to(device, non_blocking=True)
    items = [i for i in items if len(i["rows"])]
    if not items or not any((i["finding"] >= 0).any() for i in items): return None
    vectors = []
    for i in items:
        rows = i["rows"]; keep = torch.nonzero((rows != 0).any(0)).flatten(); r, total = up(rows[:, keep]), up(rows.sum(1, keepdim=True))
        with torch.autocast(device.type, torch.bfloat16):
            x = embed(model, [up(l) for l in i["levels"]], up(i["lab"]), up(i["geometry"]), up(counts(i)))
            for b in model.blocks[:-1]: x = b(x)
            z = model.project(last(model.blocks[-1], x, up(keep)))
        vectors.append(F.normalize(r @ z.float() / total, dim=-1))
    pos = up(torch.cat([i["finding"] for i in items]))[:, None] == text_finding[None]
    return multi_positive_loss(torch.cat(vectors), model.embed_text(text_vectors), pos, torch.zeros_like(pos), fact_weight, model.scale.float())

@torch.no_grad()
def evaluate(model, loader, dataset, text, train_findings, findings, device, top_area, seed=0):
    """Original evaluate(); hit rate is left out when only the training findings are scored (model selection reads AUROC only)."""
    model.eval(); sentences = model.embed_text(text["vectors"]); hits = len(findings) == len(FINDINGS)
    generator = torch.Generator(device=device).manual_seed(seed); records = []
    for (item,) in loader:
        row = dataset.rows[item["position"]]
        with torch.autocast(device.type, torch.bfloat16):
            z = model([l.to(device) for l in item["levels"]], item["lab"].to(device), item["geometry"].to(device))
        s = finding_scores(F.normalize(z.float(), dim=-1), sentences, text["finding"], train_findings, findings)
        both = torch.cat([s, torch.rand(len(s), device=device, generator=generator)[:, None]], 1).cpu(); scores, noise = both[:, :-1], both[:, -1]
        lab, inside = item["lab"], item["inside"]; n = len(scores); start = item["lesion_start"].tolist()
        for j, finding in enumerate(findings):
            mine = torch.nonzero(item["lesion_finding"] == FINDINGS.index(finding)).flatten().tolist()
            if not mine or item["unlocated"][FINDINGS.index(finding)]: continue
            index = [torch.arange(start[k], start[k + 1]) for k in mine]; joined = torch.cat(index)
            mask = torch.zeros(lab.numel(), dtype=torch.bool); mask[item["lesion_cell"][joined]] = True
            positive = torch.bincount(lab.flatten()[mask & inside.flatten()], minlength=n)
            negative = torch.bincount(lab.flatten()[~mask & inside.flatten()], minlength=n)
            auroc = cell_auroc(scores[:, j], positive, negative)
            if math.isnan(auroc): continue
            lengths = np.cumsum([0] + [len(i) for i in index]).tolist()
            hit = [top_area_hit(x, lab, inside, item["lesion_cell"][joined], item["lesion_pixels"][joined], lengths, top_area) if hits else False
                   for x in (scores[:, j], noise)]
            records.append({"image_id": row["image_id"], "patient_id": row["patient_id"], "finding": finding,
                            "auroc": auroc, "hit": hit[0], "hit_random": hit[1], "positive_cells": int(positive.sum())})
    return pd.DataFrame(records, columns=["image_id", "patient_id", "finding", "auroc", "hit", "hit_random", "positive_cells"])
