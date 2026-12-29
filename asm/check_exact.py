"""Bit-for-bit check of the assembly core (bo_core.s) against the C core (bo.c).

Builds both programs with every number printed as a hexadecimal float, so equal
text means equal bits, then compares their output on random subsets of the
EDBO reaction tables.

usage: python check_exact.py path/to/edbo/experiments/data
"""
import csv, os, subprocess, sys, tempfile
import numpy as np

data, here = sys.argv[1], os.path.dirname(os.path.abspath(__file__))
tmp = tempfile.mkdtemp()

def exact(src):
    s = open(os.path.join(here, src)).read()
    for a, b in (('printf("%d,%.10g,%.10g,%.10g\\n"', 'printf("%d,%a,%a,%a\\n"'),
                 ("log marginal likelihood %.6f", "log marginal likelihood %a"),
                 ("lengthscale %.4g, noise/signal %.3g", "lengthscale %a, noise/signal %a")):
        assert a in s, a
        s = s.replace(a, b)
    out = os.path.join(tmp, src)
    open(out, "w").write(s)
    return out

c_bin, asm_bin = os.path.join(tmp, "c_exact"), os.path.join(tmp, "asm_exact")
subprocess.run(["gcc", "-std=c99", "-O2", "-o", c_bin, exact("bo.c"), "-lm"], check=True)
subprocess.run(["gcc", "-std=c99", "-O2", "-o", asm_bin, exact("bo_front.c"), os.path.join(here, "bo_core.s"), "-lm"], check=True)

def run(binary, path, args):
    p = subprocess.run([binary, *args, path], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr

cases = same = values = 0
case = os.path.join(tmp, "case.csv")
for ds in ("direct_arylation", "suzuki", "aryl_amination"):
    rows = list(csv.reader(open(os.path.join(data, ds, "experiment_index.csv"))))
    head, rows = rows[0], rows[1:]
    for n in (2, 3, 5, 10, 20, 40, 80, 160):
        for seed in range(6 if ds == "direct_arylation" else 3):
            rng = np.random.default_rng(7919 * n + seed)
            obs = set(rng.choice(len(rows), n, replace=False).tolist())
            with open(case, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(head)
                for i, r in enumerate(rows):
                    w.writerow(r if i in obs else r[:-1] + [""])
            for args in (["-i", "entry", "--dump"], ["-i", "entry", "--dump", "--min"], ["-i", "entry", "-b", "6"]):
                a, b = run(c_bin, case, args), run(asm_bin, case, args)
                cases += 1
                values += a[1].count("0x")
                same += a == b
                if a != b:
                    print("DIFFERENT:", ds, n, seed, args)
print(f"cases: {cases}, identical output: {same}, numbers compared bit for bit: {values:,}")
