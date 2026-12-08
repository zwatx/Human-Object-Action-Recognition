import sys
import numpy as np
sys.path.insert(0, "scripts")
from tas_causal import transcript_align
rng = np.random.default_rng(0)
truth = np.r_[np.full(5, 13), np.full(6, 2), np.full(4, 10), np.full(3, 13), np.full(5, 10), np.full(4, 3)]
prob = np.full((len(truth), 14), 0.02); prob[np.arange(len(truth)), truth] = 0.6
prob += rng.uniform(0, 0.25, prob.shape); prob /= prob.sum(1, keepdims=True)
lab = transcript_align(prob, [2, 10, 10, 3])
print("acc", (lab == truth).mean(), lab.tolist())
lab2 = transcript_align(np.full((30, 14), 1 / 14), [2, 10, 10, 3])
print("uniform posteriors still follow the transcript:", [int(c) for k, c in enumerate(lab2) if k == 0 or lab2[k - 1] != c])
