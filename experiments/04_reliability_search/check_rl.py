import torch
from common import Data
from core.algorithms.rollout import sample_walk
from core.models.agent import AgentModel
from soft import soft_sample_walk
D = Data(0); env, marks, rho = D.recorded("train"); q = D.queries("train")[:512]; s, r, o, t = q.unbind(1); res = []
for f in (lambda ag: sample_walk(ag, env, D.cfg, s, r, t), lambda ag: soft_sample_walk(ag, env, D.cfg, rho["ones"], s, r, t)):
    torch.manual_seed(0); ag = AgentModel(D.cfg).cuda(); torch.manual_seed(5); res.append(f(ag))
print("same walks", torch.equal(res[0][3], res[1][3]), "product all one", bool((res[1][4] == 1).all()), "loss diff", float((torch.stack(res[0][0]) - torch.stack(res[1][0])).abs().max()))
