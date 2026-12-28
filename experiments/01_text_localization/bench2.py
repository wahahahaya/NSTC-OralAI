from common import *
import torch, numpy as np, time, sys
from methods.NTSC.core.datasets.patch_dataset import PatchDataset, balanced_batches
from methods.NTSC.core.datasets.masking import FINDINGS
from methods.NTSC.core.models.aligner import PatchAligner
from methods.NTSC.core.models.encoders import LEVELS
from methods.NTSC.engines import trainer as T
import fast
d = torch.device("cuda")
c = base_config(held_out="caries", condition="facts", seed=0)
ds = PatchDataset(manifest("nl_train"), OLD, c); found = torch.load(HERE/"found_train.pt", weights_only=False)
tf = [f for f in FINDINGS if f != "caries"]; own = [f for f in tf for _ in range(25)]
vec = torch.nn.functional.normalize(torch.randn(len(own), 768, generator=torch.Generator().manual_seed(0)), dim=-1).cuda()
tfi = torch.tensor([FINDINGS.index(f) for f in own]).cuda(); fw = torch.full((len(own),), 1/25).cuda()
torch.manual_seed(0); m = PatchAligner(LEVELS["aidpr"], 768); T.set_channel_statistics(m, ds); m.cuda()
plan = [[(k,1) for k in b] for b in balanced_batches(found, tf, 8, 24, np.random.default_rng(0))]
t=time.time(); B = [[ds[i] for i in p] for p in plan]; print("cpu load s/step", (time.time()-t)/len(plan))
def g(f, b):
    m.zero_grad(); l=f(m,b,vec,tfi,fw,d); l.backward(); return l.item(), torch.cat([p.grad.flatten() for p in m.parameters()]).double()
for b in B[:3]:
    b=b
    l0,g0=g(T.batch_loss,b); l1,g1=g(T.batch_loss,b); l2,g2=g(fast.batch_loss,b)
    print("loss orig/orig again/fast", l0,l1,l2, "rel grad diff repeat", ((g1-g0).norm()/g0.norm()).item(), "fast", ((g2-g0).norm()/g0.norm()).item(), "kept patches", [int((i["rows"]!=0).any(0).sum()) for i in b])
for name,f in (("orig",T.batch_loss),("fast",fast.batch_loss)):
    torch.cuda.reset_peak_memory_stats(); s=[]
    for b in B:
        t=time.time(); g(f,b); torch.cuda.synchronize(); s.append(time.time()-t)
    print(name, "s/step", np.median(s[4:]), "peak GB", torch.cuda.max_memory_allocated()/1e9)
va = PatchDataset(manifest("nl_val"), OLD, c); I=[va[k] for k in range(30)]; m.eval(); s=[]
with torch.no_grad():
    for i in I:
        t=time.time(); i=T.on(i,d)
        with torch.autocast("cuda",torch.bfloat16): z=m(i["levels"],i["lab"],i["geometry"])
        z.sum().item(); s.append(time.time()-t)
print("val forward s/img", np.median(s))
