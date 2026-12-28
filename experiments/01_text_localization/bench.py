from common import *
import torch, numpy as np, time
from torch.utils.data import DataLoader
from methods.NTSC.core.datasets.patch_dataset import PatchDataset, balanced_batches
from methods.NTSC.core.datasets.masking import FINDINGS
from methods.NTSC.core.models.aligner import PatchAligner
from methods.NTSC.core.models.encoders import LEVELS
from methods.NTSC.engines import trainer as T
c = base_config(held_out="caries", condition="facts", seed=0)
ds = PatchDataset(manifest("nl_train"), OLD, c); found = torch.load(HERE/"found_train.pt", weights_only=False)
tf = [f for f in FINDINGS if f != "caries"]
g = torch.Generator().manual_seed(0)
own = [f for f in tf for _ in range(25)]
vec = torch.nn.functional.normalize(torch.randn(len(own), 768, generator=g), dim=-1).cuda()
tfi = torch.tensor([FINDINGS.index(f) for f in own]).cuda(); fw = torch.full((len(own),), 1/25).cuda()
m = PatchAligner(LEVELS["aidpr"], 768).cuda()
T.set_channel_statistics(m, ds)
opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
plan = [[(k,1) for k in b] for b in balanced_batches(found, tf, 8, 60, np.random.default_rng(0))]
t=time.time(); w=[]; s=[]
for items in DataLoader(ds, batch_sampler=plan, num_workers=2, collate_fn=T.one, pin_memory=True, prefetch_factor=2):
    a=time.time(); w.append(a-t)
    l=T.batch_loss(m, items, vec, tfi, fw, torch.device("cuda")); opt.zero_grad(); l.backward(); opt.step(); l.item()
    t=time.time(); s.append(t-a)
print("compute/step", np.median(s[5:]), "wait", np.mean(w[5:]), "peak GB", torch.cuda.max_memory_allocated()/1e9, "reserved", torch.cuda.max_memory_reserved()/1e9)
