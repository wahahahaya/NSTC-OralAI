from common import *
import torch, numpy as np, time
from methods.NTSC.core.datasets.patch_dataset import PatchDataset, image_findings
from methods.NTSC.core.models.aligner import PatchAligner
from methods.NTSC.core.models.encoders import LEVELS
from methods.NTSC.engines import trainer as T
tr, va = manifest("nl_train"), manifest("nl_val")
old = pd.read_csv(OLD/"runs/aidpr_embeddinggemma_box_16384_no-caries_facts_seed0/val_images.csv")
o = old.drop_duplicates("image_id")
pos = {i:k for k,i in enumerate(va.image_id)}
print("val order same", all(np.diff([pos[i] for i in o.image_id])>0), "patient id rule ok", (o.patient_id.to_numpy()==np.array([va.patient_id[pos[i]] for i in o.image_id])).all(), "val patients", va.patient_id.nunique())
ds = PatchDataset(tr, OLD, base_config(held_out="caries", condition="facts", seed=0))
print("LEVELS", LEVELS["aidpr"])
torch.manual_seed(0)
model = PatchAligner(LEVELS["aidpr"], 768, 256, 8, 2)
t=time.time(); T.set_channel_statistics(model, ds); print("stats s", time.time()-t)
st = torch.load(OLD/"runs/aidpr_embeddinggemma_box_16384_no-caries_facts_seed0/model.pt", map_location="cpu", weights_only=True)
for k in st:
    if k.startswith(("mean","std")): print(k, tuple(st[k].shape), "max abs diff", (st[k]-model.state_dict()[k]).abs().max().item())
print({k:tuple(v.shape) for k,v in st.items() if "text" in k or "linear" in k})
t=time.time(); its=[ds[(k,1)] for k in range(20)]; print("item s", (time.time()-t)/20)
print("patches", [len(i["geometry"]) for i in its], "grid", its[0]["lab"].shape, [tuple(x.shape) for x in its[0]["levels"]], its[0]["levels"][0].dtype, "rows", [len(i["rows"]) for i in its])
t=time.time(); f=image_findings(ds); print("image_findings s", time.time()-t)
torch.save(f, HERE/"found_train.pt")
