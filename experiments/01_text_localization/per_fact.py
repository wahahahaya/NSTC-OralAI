"""Diagnosis only (after seeing the result): which of the 15 root-canal-filling facts pull the held-out localisation down? nl_val, original models and scoring."""
from common import *
import torch, numpy as np, json, fast
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from methods.NTSC.core.datasets.patch_dataset import PatchDataset
from methods.NTSC.core.datasets.masking import FINDINGS
from methods.NTSC.core.models.aligner import PatchAligner
from methods.NTSC.core.models.encoders import LEVELS
from methods.NTSC.core.algorithms.metrics import cell_auroc
from methods.NTSC.core.algorithms.conditions import training_text, test_text
torch.set_num_threads(2); fast.sleep_while_waiting(); dev=torch.device('cuda'); H='root_canal_filling'; hi=FINDINGS.index(H)
G={'材料本身':['F-ENDO-0004','F-ENDO-0006','F-ENDO-0047','F-ENDO-0049'],'根尖癒合與纖維疤痕':['F-ENDO-0011','F-ENDO-0012','F-ENDO-0013','F-ENDO-0015','F-ENDO-0016'],'垂直根裂':['F-ENDO-0030','F-ENDO-0031'],'根柱核心':['F-ENDO-0044','F-ENDO-0045','F-ENDO-0046'],'投照角度判斷':['F-ENDO-0038']}
fa=facts(); own=fa[fa.finding==H]; ids=own.fact_id.tolist(); assert sorted(sum(G.values(),[]))==sorted(ids)
st=torch.load(HERE/'text_vectors.pt',weights_only=True); tab=dict(zip(st['sentences'],st['vectors'])); enc=lambda s:torch.stack([tab[x] for x in s]).to(dev)
trf=[f for f in FINDINGS if f!=H]; tt=training_text(fa,FINDINGS,'facts',0,H)
val=PatchDataset(manifest('nl_val'),OLD,base_config(held_out=H,condition='facts',seed=0))
rows=[]; one=lambda b:b
for seed in range(3):
    p=OLD/f'runs/aidpr_embeddinggemma_box_16384_no-{H}_facts_seed0/model.pt' if seed==0 else HERE/f'outputs/models/no-{H}_facts_seed{seed}.pt'
    m=PatchAligner(LEVELS['aidpr'],768,256,8,2); m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)); m.to(dev).eval()
    with torch.no_grad():
        eo=m.embed_text(enc(test_text(fa,H,'facts').sentence.tolist())); et=m.embed_text(enc(tt.sentence.tolist())); fi=tt.finding.to_numpy()
        for (it,) in DataLoader(Subset(val,range(len(val))),batch_size=1,num_workers=4,collate_fn=one,pin_memory=True):
            lf=it['lesion_finding']
            if not (lf==hi).any() or it['unlocated'][hi]: continue
            with torch.autocast('cuda',torch.bfloat16): z=m([l.to(dev) for l in it['levels']],it['lab'].to(dev),it['geometry'].to(dev))
            z=F.normalize(z.float(),dim=-1); base=torch.stack([(z@et[torch.tensor(np.flatnonzero(fi==f),device=dev)].t()).mean(1) for f in trf],1).mean(1)
            c=z@eo.t(); S={i:c[:,k]-base for k,i in enumerate(ids)}; S['全部 15 條']=c.mean(1)-base
            for g,v in G.items(): S[g]=c[:,[ids.index(x) for x in v]].mean(1)-base
            S['不含材料 11 條']=c[:,[k for k,i in enumerate(ids) if i not in G['材料本身']]].mean(1)-base
            lab,ins=it['lab'],it['inside']; n=len(z); ls=it['lesion_start'].tolist()
            def cnt(j):
                mine=torch.nonzero(lf==j).flatten().tolist()
                if not mine or it['unlocated'][j]: return None
                k=torch.zeros(lab.numel(),dtype=torch.bool); k[it['lesion_cell'][torch.cat([torch.arange(ls[a],ls[a+1]) for a in mine])]]=True
                return torch.bincount(lab.flatten()[k&ins.flatten()],minlength=n),torch.bincount(lab.flatten()[~k&ins.flatten()],minlength=n)
            r=val.rows[it['position']]; pn=cnt(hi)
            d={'seed':seed,'image_id':r['image_id'],**{k:cell_auroc(v.cpu(),*pn) for k,v in S.items()}}
            for j,f in enumerate(FINDINGS):
                q=cnt(j)
                if q is not None: d['region:'+f]=cell_auroc(S['全部 15 條'].cpu(),*q)
            rows.append(d)
D=pd.DataFrame(rows); D.to_csv(HERE/'outputs/per_fact_per_image.csv',index=False)
M=D.drop(columns='image_id').groupby('seed').mean(numeric_only=True).T; M['mean']=M.mean(1); print('images',D.groupby('seed').size().to_dict()); print(M.round(3).to_string())
