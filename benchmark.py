"""Closed-loop benchmark on a fully measured reaction table.

Each run starts from the same random initial measurements and then asks a
method for the next experiment, looks the yield up in the table, and repeats.
Methods: bo.c (the binary), the same model in scikit-learn, random search.

usage: benchmark.py TABLE.csv BO_BINARY TMPDIR METHOD[,METHOD...] [N_SEEDS] [N_INIT] [N_ITER]
"""
import csv, json, subprocess, sys, warnings
import numpy as np

warnings.filterwarnings("ignore")
SRC, BO, TMP, METHODS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
SEEDS = int(sys.argv[5]) if len(sys.argv) > 5 else 20
N_INIT = int(sys.argv[6]) if len(sys.argv) > 6 else 10
N_ITER = int(sys.argv[7]) if len(sys.argv) > 7 else 40

rows = list(csv.reader(open(SRC)))
head, rows = rows[0], rows[1:]
feat_cols = [c for c in range(len(head)) if head[c] not in ("entry", "yield")]
y_all = np.array([float(r[-1]) for r in rows])
N = len(rows)


def encode():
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


X_all = encode()


def next_c(obs, seed, extra=()):
    path = f"{TMP}/loop_{seed}.csv"
    mask = np.zeros(N, bool); mask[obs] = True
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for i, r in enumerate(rows):
            w.writerow(r if mask[i] else r[:-1] + [""])
    out = subprocess.run([BO, "-i", "entry", *extra, path], capture_output=True, text=True, check=True).stdout
    return int(out.split("row ")[1].split(":")[0]) - 1


def next_sklearn(obs, seed):
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    k = ConstantKernel(1.0, (1e-5, 1e5)) * Matern(1.0, (10**-1.5, 1e2), nu=2.5) + WhiteKernel(1e-2, (1e-9, 1e2))
    gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=10, random_state=seed)
    gp.fit(X_all[obs], y_all[obs])
    cand = np.setdiff1d(np.arange(N), obs)
    mu, sd = gp.predict(X_all[cand], return_std=True)
    sd = np.sqrt(np.maximum(sd**2 - gp.kernel_.k2.noise_level * y_all[obs].var(), 0))
    imp = mu - y_all[obs].max()
    z = imp / np.maximum(sd, 1e-12)
    return cand[np.argmax(imp * norm.cdf(z) + sd * norm.pdf(z))]


results = {}
for method in METHODS:
    traces = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        obs = list(rng.choice(N, N_INIT, replace=False))
        for _ in range(N_ITER):
            if method == "random":
                nxt = rng.choice(np.setdiff1d(np.arange(N), obs))
            elif method == "sklearn":
                nxt = next_sklearn(np.array(obs), seed)
            else:
                nxt = next_c(np.array(obs), seed, () if method == "bo.c" else method.split()[1:])
            obs.append(int(nxt))
        traces.append(np.maximum.accumulate(y_all[obs]).tolist())
    results[method] = traces
    t = np.array(traces)
    top = np.sort(y_all)[::-1]
    print(f"{method:>10}: best yield after {N_INIT}+{N_ITER} experiments: mean {t[:, -1].mean():.1f}, median {np.median(t[:, -1]):.1f}, "
          f"min {t[:, -1].min():.1f}; runs reaching top-1% ({top[N // 100 - 1]:.1f}): {(t[:, -1] >= top[N // 100 - 1]).sum()}/{SEEDS}; "
          f"at +10: {t[:, N_INIT + 9].mean():.1f}, +20: {t[:, N_INIT + 19].mean():.1f}", flush=True)
json.dump(results, open(f"{TMP}/results_{'_'.join(m.replace(' ', '') for m in METHODS)}.json", "w"))
