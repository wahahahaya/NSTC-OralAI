"""One run = original NTSC trainer.run() with (1) cached sentence vectors, (2) the equal but faster loss of fast.py,
(3) no hit rate during model selection (selection uses AUROC only; the final scoring uses fast.evaluate, which calls the original AUROC and hit-rate functions).
    python run_one.py --held-out caries --condition shuffled --seed 1 [--original] [--fake-text --epochs 1]
Finished = metrics.json exists. Outputs: runs/<name>/, model in outputs/models/."""
import argparse, json, logging, sys, time
from common import *
import torch
from methods.NTSC.engines import trainer as T
from methods.NTSC.core.datasets.masking import FINDINGS
import fast
a = argparse.ArgumentParser(); a.add_argument("--held-out", required=True, choices=FINDINGS); a.add_argument("--condition", required=True)
a.add_argument("--seed", type=int, required=True); a.add_argument("--original", action="store_true"); a.add_argument("--fake-text", action="store_true")
a.add_argument("--epochs", type=int); a.add_argument("--workers", type=int, default=2); a.add_argument("--tag", default=""); a = a.parse_args()
torch.set_num_threads(1); fast.sleep_while_waiting()
name = f"no-{a.held_out}_{a.condition}_seed{a.seed}{a.tag}"
out = HERE / "runs" / name; out.mkdir(parents=True, exist_ok=True)
if (out / "metrics.json").exists(): sys.exit(0)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", filename=out / "train.log", filemode="w")
cfg = base_config(held_out=a.held_out, condition=a.condition, seed=a.seed); cfg["loader_workers"] = a.workers
if a.epochs: cfg["epochs"] = a.epochs
dev = torch.device("cuda")
if a.fake_text:
    def encode(s): return torch.nn.functional.normalize(torch.randn(len(s), 768, generator=torch.Generator().manual_seed(0)), dim=-1)
else:
    store = torch.load(HERE / "text_vectors.pt", weights_only=True); table = dict(zip(store["sentences"], store["vectors"]))
    def encode(s): return torch.stack([table[x] for x in s])
if not a.original: T.batch_loss, T.evaluate = fast.batch_loss, fast.evaluate
t = time.time()
res, state, rec = T.run(manifest("nl_train"), manifest("nl_val"), facts(), encode, {"output_dir": OLD}, cfg, dev)
res["minutes"] = (time.time() - t) / 60; res["config"] = cfg; res["original_code"] = a.original; res["gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES")
rec.to_csv(out / "val_images.csv", index=False, float_format="%.5f")
m = HERE / "outputs/models"; m.mkdir(parents=True, exist_ok=True); torch.save(state, m / f"{name}.pt")
(out / "metrics.tmp").write_text(json.dumps(res, indent=1)); (out / "metrics.tmp").replace(out / "metrics.json")
