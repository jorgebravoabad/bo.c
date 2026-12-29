# bo.c with its numerical core in hand-written assembly

An experiment: the seven numerical functions of `bo.c` (distance, Matern kernel, Cholesky factorization and solve, marginal likelihood, hyperparameter search, prediction, expected improvement) rewritten by hand in x86-64 assembly.

- `bo_core.s`: the core, 557 lines of assembly (631 with comments), replacing 111 lines of C.
- `bo_front.c`: the unchanged front end of `bo.c` (CSV reading, encoding, printing), with the core functions declared as external.
- `bo.c`: the all-C original, for comparison.
- `check_exact.py`: the bit-for-bit comparison.

```
gcc -std=c99 -O2 -o bo_asm bo_front.c bo_core.s -lm
./bo_asm -i entry example.csv
```

Linux on x86-64 only. It will not build for ARM processors (including Apple-silicon Macs) or for WebAssembly.

## Result

| Check | Outcome |
|---|---|
| Bit-for-bit output vs the C core | identical in 288 of 288 cases (1,566,297 numbers), three datasets, 2 to 160 measurements, maximize, minimize and batch |
| Closed-loop campaigns | identical trajectories in 140 of 140 (100 on direct arylation, 20 each on Suzuki and aryl amination, 40 suggestions each) |
| Malformed and degenerate inputs | same messages and exit codes in 9 of 9 |
| Memory errors (valgrind) | none in 3 runs |
| Speed, 300 measurements | assembly 1.62 s, C compiled with `gcc -O2` 1.12 s |

The assembly follows the C arithmetic operation by operation, which is why the results match to the last bit. It is also about 45% slower than what the compiler produces from the C, five times longer, and tied to one processor family.
