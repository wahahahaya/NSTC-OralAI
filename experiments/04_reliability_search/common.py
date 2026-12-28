import numpy as np, torch
import paths
from core.algorithms.reliability import fit_logistic, fuzzy_score, probability, reliability_inputs
from core.datasets.corruption import corrupt
from core.datasets.icews import add_inverse, load_dataset
from core.env_gpu import GpuEnv
from engines.evaluator import TrueAnswers
RATE = 0.3
CFG = dict(data_path=str(paths.get("icews14")), ent_dim=64, rel_dim=40, time_dim=24, step_dim=16, path_length=3,
           max_action_num=150, batch_size=512, lr=1e-3, weight_decay=1e-5, clip_gradient=10.0, sl_epochs=40, rl_epochs=100,
           valid_epoch=20, gamma=0.95, ita=0.01, zita=0.9, value_loss_coef=0.3, beam_size=100)
FEATURES = {"fuzzy": lambda x: fuzzy_score(x)[:, None], "logistic": lambda x: x}

class Data:
    def __init__(self, seed, device="cuda"):
        self.cfg, self.seed, self.device = dict(CFG), seed, device
        self.splits, self.ne, self.nr = load_dataset(CFG["data_path"])
        self.cfg.update(num_ent=self.ne, num_rel=self.nr)
        self.facts = np.concatenate([self.splits[k] for k in ("train", "valid", "test")])
        self.first_valid, self.last_day = int(self.splits["valid"][:, 3].min()), int(self.facts[:, 3].max())
        self.past = self.facts[self.facts[:, 3] < self.first_valid]
        self.truth = TrueAnswers(add_inverse(self.facts, self.nr), self.ne, self.nr, device)
        b, marks = corrupt(self.past, "false", RATE, 1000 + seed, self.first_valid - 1)     # calibration only
        x = reliability_inputs(b, self.ne, self.nr)
        use = b[:, 3] >= self.first_valid // 2
        self.models = {k: fit_logistic(f(x)[use], ~marks[use]) for k, f in FEATURES.items()}

    def queries(self, split):
        return torch.as_tensor(add_inverse(self.splits[split], self.nr), device=self.device)

    def recorded(self, which):
        """which: train (3000+seed), valid (500+seed), test (2000+seed), clean. Returns env, marks, rho per method."""
        if which == "clean":
            rec, marks = self.facts, np.zeros(len(self.facts), dtype=bool)
        elif which == "train":
            rec, marks = corrupt(self.past, "false", RATE, 3000 + self.seed, self.last_day)
        else:
            rec, marks = corrupt(self.facts, "false", RATE, {"valid": 500, "test": 2000}[which] + self.seed, self.last_day)
        x = reliability_inputs(rec, self.ne, self.nr)
        t = lambda v: torch.as_tensor(v, dtype=torch.float32, device=self.device)
        rho = {k: t(probability(self.models[k], f(x))) for k, f in FEATURES.items()}
        rho["oracle"], rho["ones"] = t(np.where(marks, 0.02, 1.0)), t(np.ones(len(rec)))
        return GpuEnv(rec, self.ne, self.nr, self.device), torch.as_tensor(marks, device=self.device), rho
