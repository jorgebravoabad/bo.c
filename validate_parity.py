"""Parity test: bo.c vs scikit-learn's GaussianProcessRegressor on the same data.

For random subsets of measured reactions, both fit the same model (Matern-5/2,
constant signal variance, white noise, standardized y) by maximum marginal
likelihood, then predict every unmeasured reaction. We compare the likelihood
reached, the predictions, and the experiment each one would pick next.
"""
import csv, subprocess, sys, warnings
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

warnings.filterwarnings("ignore")
SRC, BO, TMP = sys.argv[1], sys.argv[2], sys.argv[3]

rows = list(csv.reader(open(SRC)))
head, rows = rows[0], rows[1:]
feat_cols = [c for c in range(len(head)) if head[c] not in ("entry", "yield")]
y_all = np.array([float(r[-1]) for r in rows])


def encode(rows):
    """Independent re-implementation of the encoding: min-max numeric, one-hot text."""
    blocks = []
    for c in feat_cols:
        col = [r[c] for r in rows]
        try:
            v = np.array([float(s) for s in col])
            blocks.append(((v - v.min()) / (v.max() - v.min()))[:, None])
        except ValueError:
            levels = list(dict.fromkeys(col))
            blocks.append(np.array([[float(s == l) for l in levels] for s in col]))
    return np.hstack(blocks)


X_all = encode(rows)
N = len(rows)


def run_c(obs):
    with open(TMP, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        mask = np.zeros(N, bool); mask[obs] = True
        for i, r in enumerate(rows):
            w.writerow(r if mask[i] else r[:-1] + [""])
    p = subprocess.run([BO, "-i", "entry", "--dump", TMP], capture_output=True, text=True, check=True)
    lml = float(p.stderr.strip().split("log marginal likelihood")[1])
    out = np.array([[float(x) for x in l.split(",")] for l in p.stdout.strip().split("\n")[1:]])
    return lml, out[:, 0].astype(int) - 1, out[:, 1], out[:, 2], out[:, 3]


def run_sklearn(obs, cand, seed):
    k = ConstantKernel(1.0, (1e-5, 1e5)) * Matern(1.0, (10**-1.5, 1e2), nu=2.5) + WhiteKernel(1e-2, (1e-9, 1e2))
    gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=25, random_state=seed)
    gp.fit(X_all[obs], y_all[obs])
    mu, sd = gp.predict(X_all[cand], return_std=True)
    ystd = y_all[obs].std()
    noise = gp.kernel_.k2.noise_level
    sd = np.sqrt(np.maximum(sd**2 - noise * ystd**2, 0))      # latent (noise-free) std, as bo.c reports
    imp = mu - y_all[obs].max()
    z = imp / np.maximum(sd, 1e-12)
    ei = imp * norm.cdf(z) + sd * norm.pdf(z)
    return gp.log_marginal_likelihood_value_, mu, sd, ei


print(f"{'n':>4} {'seed':>4} {'LML bo.c':>10} {'LML sklearn':>11} {'max|dmean|':>10} {'max|dstd|':>9} {'same pick':>9} {'top10':>5}")
same, total, worst_mean, worst_std, lml_gap = 0, 0, 0, 0, []
for n in (10, 20, 40, 80, 160):
    for seed in range(8):
        rng = np.random.default_rng(1000 * n + seed)
        obs = np.sort(rng.choice(N, n, replace=False))
        lc, cand, mc, sc, ec = run_c(obs)
        ls, ms, ss, es = run_sklearn(obs, cand, seed)
        dm, ds = np.abs(mc - ms).max(), np.abs(sc - ss).max()
        pick = cand[ec.argmax()] == cand[es.argmax()]
        top = len(set(cand[np.argsort(-ec)[:10]]) & set(cand[np.argsort(-es)[:10]]))
        print(f"{n:>4} {seed:>4} {lc:>10.4f} {ls:>11.4f} {dm:>10.2e} {ds:>9.2e} {str(pick):>9} {top:>5}")
        same += pick; total += 1; lml_gap.append(lc - ls)
        worst_mean, worst_std = max(worst_mean, dm), max(worst_std, ds)
lml_gap = np.array(lml_gap)
print(f"\nsame next experiment: {same}/{total}")
print(f"LML(bo.c) - LML(sklearn): min {lml_gap.min():+.2e}, median {np.median(lml_gap):+.2e}, max {lml_gap.max():+.2e}")
print(f"worst-case prediction gap: mean {worst_mean:.2e}, std {worst_std:.2e} (yield in %)")
