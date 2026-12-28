"""Score nl_val with stored seed0 models and the new sentence vectors; compare with the stored per-image table."""
from common import *
import fast; print('sync flag', fast.sleep_while_waiting())
import torch, numpy as np
from torch.utils.data import DataLoader, Subset
from methods.NTSC.engines import trainer as T
from methods.NTSC.core.datasets.masking import FINDINGS
from methods.NTSC.core.datasets.patch_dataset import PatchDataset
from methods.NTSC.core.models.aligner import PatchAligner
from methods.NTSC.core.models.encoders import LEVELS
st = torch.load(HERE/"text_vectors.pt", weights_only=True); tab = dict(zip(st["sentences"], st["vectors"])); d = torch.device("cuda")
for h, c in (("caries","shuffled"),("filling","facts"),("root_remnant","names")):
    r = OLD/f"runs/aidpr_embeddinggemma_box_16384_no-{h}_{c}_seed0"; cfg = base_config(held_out=h, condition=c, seed=0)
    m = PatchAligner(LEVELS["aidpr"], 768); m.load_state_dict(torch.load(r/"model.pt", map_location="cpu", weights_only=True)); m.to(d)
    _, _, al = T.text_sets(facts(), cfg, lambda s: torch.stack([tab[x] for x in s]), d)
    va = PatchDataset(manifest("nl_val"), OLD, cfg); n = 200
    rec = fast.evaluate(m, DataLoader(Subset(va, range(n)), batch_size=1, num_workers=2, collate_fn=T.one), va, al, [f for f in FINDINGS if f != h], FINDINGS, d, 0.05)
    o = pd.read_csv(r/"val_images.csv"); j = rec.merge(o, on=["image_id","finding"], suffixes=("","_old")); x = (j.auroc-j.auroc_old).abs(); k = j.finding == h
    print(h, c, len(rec), len(j), "held-out images", int(k.sum()), "max|dAUROC| held-out", round(x[k].max(),5), "all", round(x.max(),5), "hit disagreements", int((j.hit.astype(bool)!=j.hit_old.astype(bool)).sum()), "| held-out mean new/old", round(j.auroc[k].mean(),4), round(j.auroc_old[k].mean(),4), flush=True)
