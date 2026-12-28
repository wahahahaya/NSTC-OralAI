"""Encode every sentence once (facts 'masked' + names) with the original encode_text and store it. The user copied the model folder
(snapshot a25d1dc4...) into the project; the original function is unchanged, only its model name is pointed at that local folder."""
from common import *
import torch, hashlib, transformers
from methods.NTSC.core.algorithms.conditions import name_sentences
from methods.NTSC.core.datasets.masking import FINDINGS
from methods.NTSC.core.models.encoders import encode_text
MODEL = str(paths.get("text_model"))
for cls in (transformers.AutoModel, transformers.AutoTokenizer):
    def local(tag, *a, _load=cls.from_pretrained, cache_dir=None, **k):
        assert tag == "google/embeddinggemma-biomed"; return _load(MODEL, *a, **k)
    cls.from_pretrained = local
f = facts(); d = torch.device("cuda")
sha = hashlib.sha256((OLD/"facts/facts.csv").read_bytes()).hexdigest(); assert sha.startswith("8edb2756")
s = list(dict.fromkeys(f["masked"].tolist() + name_sentences(FINDINGS)["sentence"].tolist()))
v = encode_text("embeddinggemma", s, {"hf_cache": None}, d).cpu()
torch.save({"sentences": s, "vectors": v}, HERE/"text_vectors.pt"); print(len(f), "facts,", len(s), "different sentences", tuple(v.shape), v.norm(dim=1).min().item())
