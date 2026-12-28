from common import *
from methods.NTSC.core.algorithms.conditions import derangement
from methods.NTSC.core.datasets.masking import FINDINGS
for h in FINDINGS:
    tr=[f for f in FINDINGS if f!=h]; ds=[tuple(derangement(tr,s).values()) for s in range(5)]
    print(h, "distinct", len(set(ds)), "of 5")
