/*
 * bo.c -- next-experiment Bayesian optimization in one C file.
 *
 * Give it a CSV table of experiments. Rows whose objective cell is filled in
 * are measurements; rows where it is empty are experiments you could run.
 * It fits a Gaussian process to the measurements and prints the candidate
 * with the highest expected improvement.
 *
 *     cc -O2 -o bo bo.c -lm
 *     ./bo reactions.csv                 # objective = last column, maximize
 *     ./bo -y yield -i entry -b 5 reactions.csv
 *
 * Options
 *     -y NAME   objective column (default: last column)
 *     -i NAME   ignore a column (repeatable), e.g. an ID column
 *     -b N      suggest a batch of N experiments (kriging believer)
 *     --min     minimize the objective instead of maximizing it
 *     --dump    print mean, std and EI for every candidate as CSV
 *
 * Model
 *     Features : numeric columns scaled to [0,1]; text columns one-hot encoded.
 *     GP       : zero mean on standardized y, isotropic Matern-5/2 kernel,
 *                homoscedastic noise.
 *     Fit      : exact maximum marginal likelihood. The signal variance has a
 *                closed form, so only (lengthscale, noise/signal ratio) are
 *                searched: coarse grid, then pattern search. Deterministic.
 *     Acquire  : expected improvement over the best measured value. If the
 *                fit finds no structure at all (common with ~10 points), EI
 *                is uninformative, so it suggests the untested neighbour of
 *                the best result instead and says so.
 *
 * Cost is O(n^3) per likelihood evaluation, so this is meant for the usual
 * experimental regime (tens to a few hundred measurements).
 *
 * No dependencies beyond the C standard library. C99. MIT license.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
#define TOL 1e-9            /* likelihood differences below this are ties */
#define DIE(...) do { fprintf(stderr, "bo: " __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) DIE("out of memory"); return p; }
static void *xcalloc(size_t n, size_t s) { void *p = calloc(n ? n : 1, s); if (!p) DIE("out of memory"); return p; }
static void *xrealloc(void *q, size_t n) { void *p = realloc(q, n); if (!p) DIE("out of memory"); return p; }

/* ------------------------------------------------------------------ CSV */

typedef struct { int nrow, ncol; char **cell; char *buf; } Table;   /* row 0 is the header */
#define CELL(t, r, c) ((t).cell[(size_t)(r) * (t).ncol + (c)])

static char *trim(char *s) {
    while (*s == ' ' || *s == '\t') s++;
    char *e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t')) *--e = 0;
    return s;
}

static Table read_csv(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) DIE("cannot open %s", path);
    size_t len = 0, cap = 1 << 16, k;
    char *buf = xmalloc(cap);
    while ((k = fread(buf + len, 1, cap - len - 1, f)) > 0) {
        len += k;
        if (cap - len < 2) buf = xrealloc(buf, cap *= 2);
    }
    fclose(f);
    buf[len] = 0;

    Table t = {0, 0, NULL, buf};
    size_t nf = 0, fcap = 1024;
    t.cell = xmalloc(fcap * sizeof *t.cell);
    int col = 0, line = 1;
    char *p = buf;
    if (len >= 3 && !memcmp(p, "\xEF\xBB\xBF", 3)) p += 3;          /* UTF-8 byte-order mark */
    for (;;) {
        char *start = p, *end;
        if (*p == '"') {                                            /* quoted field, "" = quote */
            start = end = ++p;
            while (*p) {
                if (*p != '"') *end++ = *p++;
                else if (p[1] == '"') { *end++ = '"'; p += 2; }
                else { p++; break; }
            }
            while (*p && *p != ',' && *p != '\n' && *p != '\r') p++;
        } else {
            while (*p && *p != ',' && *p != '\n' && *p != '\r') p++;
            end = p;
        }
        char term = *p;
        *end = 0;
        if (term) p++;
        if (term == '\r' && *p == '\n') p++;
        if (nf == fcap) t.cell = xrealloc(t.cell, (fcap *= 2) * sizeof *t.cell);
        t.cell[nf++] = trim(start);
        col++;
        if (term != ',') {                                          /* end of line */
            if (col == 1 && !*t.cell[nf - 1]) nf--;                 /* blank line */
            else if (!t.ncol) { t.ncol = col; t.nrow = 1; }
            else if (col != t.ncol) DIE("%s line %d: %d fields, expected %d", path, line, col, t.ncol);
            else t.nrow++;
            col = 0;
            line++;
            if (!term) break;
        }
    }
    return t;
}

static int is_number(const char *s, double *v) {
    char *e;
    *v = strtod(s, &e);
    return *s && !*e && isfinite(*v);
}

static int is_missing(const char *s) {
    return !*s || !strcmp(s, "NA") || !strcmp(s, "na") || !strcmp(s, "nan") || !strcmp(s, "NaN") || !strcmp(s, "?");
}

/* ------------------------------------------------------ Gaussian process */

typedef struct {
    int n, cap, d;          /* points in the model, capacity, feature dimension */
    const double **x;       /* x[i] -> feature vector of point i */
    double *y;              /* standardized targets */
    double *D, *L;          /* cap x cap: pairwise distances, Cholesky factor */
    double *alpha, *k;      /* C^-1 y, scratch vector */
    double ell, g, s2;      /* lengthscale, noise/signal ratio, signal variance */
} GP;

static double dist(const double *a, const double *b, int d) {
    double s = 0;
    for (int i = 0; i < d; i++) s += (a[i] - b[i]) * (a[i] - b[i]);
    return sqrt(s);
}

static double matern52(double r, double ell) {
    double a = sqrt(5.0) * r / ell;
    return (1 + a + a * a / 3) * exp(-a);
}

/* Cholesky-factor C = R(ell) + g I = L L' and solve alpha = C^-1 y.
   Returns 0 if C is not numerically positive definite. */
static int gp_factor(GP *m, double ell, double g) {
    int n = m->n, cap = m->cap;
    double *L = m->L, *a = m->alpha;
    for (int i = 0; i < n; i++)
        for (int j = 0; j <= i; j++) {
            double s = i == j ? 1 + g + 1e-10 : matern52(m->D[(size_t)i * cap + j], ell);
            for (int k = 0; k < j; k++) s -= L[(size_t)i * cap + k] * L[(size_t)j * cap + k];
            if (i != j) L[(size_t)i * cap + j] = s / L[(size_t)j * cap + j];
            else if (s > 0) L[(size_t)i * cap + i] = sqrt(s);
            else return 0;
        }
    for (int i = 0; i < n; i++) {                                   /* L z = y */
        double s = m->y[i];
        for (int k = 0; k < i; k++) s -= L[(size_t)i * cap + k] * a[k];
        a[i] = s / L[(size_t)i * cap + i];
    }
    for (int i = n - 1; i >= 0; i--) {                              /* L' alpha = z */
        double s = a[i];
        for (int k = i + 1; k < n; k++) s -= L[(size_t)k * cap + i] * a[k];
        a[i] = s / L[(size_t)i * cap + i];
    }
    m->ell = ell;
    m->g = g;
    return 1;
}

/* Log marginal likelihood with the signal variance profiled out:
   K = s2 (R + g I),  s2 = y' C^-1 y / n. */
static double gp_lml(GP *m, double log_ell, double log_g) {
    if (!gp_factor(m, pow(10, log_ell), pow(10, log_g))) return -INFINITY;
    double q = 0, logdet = 0;
    for (int i = 0; i < m->n; i++) {
        q += m->y[i] * m->alpha[i];
        logdet += 2 * log(m->L[(size_t)i * m->cap + i]);
    }
    if (!(q > 0)) return -INFINITY;
    m->s2 = q / m->n;
    return -0.5 * (m->n * log(2 * PI * m->s2) + logdet + m->n);
}

/* Maximize the likelihood over log10(ell) in [-1.5, 2] and log10(g) in [-6, 1].
   With few points the likelihood can be flat ("no structure found"). Requiring
   an improvement of TOL makes the search then settle on the first grid point:
   short lengthscale, no noise, i.e. the same uncertainty everywhere. */
static double gp_fit(GP *m) {
    const double lo[2] = {-1.5, -6}, hi[2] = {2, 1};
    double best = -INFINITY, b[2] = {0, -2}, step[2] = {0.25, 0.5};
    for (int i = 0; i <= 14; i++)
        for (int j = 0; j <= 14; j++) {
            double v = gp_lml(m, lo[0] + i * step[0], lo[1] + j * step[1]);
            if (v > best + TOL) { best = v; b[0] = lo[0] + i * step[0]; b[1] = lo[1] + j * step[1]; }
        }
    if (best == -INFINITY) DIE("could not fit the model (are all measurements identical?)");
    while (step[0] > 1e-6) {                                        /* pattern search */
        double nb[2] = {b[0], b[1]}, nbest = best;
        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++) {
                double c[2] = {b[0] + dx * step[0], b[1] + dy * step[1]};
                if ((!dx && !dy) || c[0] < lo[0] || c[0] > hi[0] || c[1] < lo[1] || c[1] > hi[1]) continue;
                double v = gp_lml(m, c[0], c[1]);
                if (v > nbest + TOL) { nbest = v; nb[0] = c[0]; nb[1] = c[1]; }
            }
        if (nbest > best) { best = nbest; b[0] = nb[0]; b[1] = nb[1]; }
        else { step[0] /= 2; step[1] /= 2; }
    }
    return gp_lml(m, b[0], b[1]);                                   /* leave the model at the optimum */
}

/* Posterior mean and standard deviation of the noise-free function at x,
   and the distance from x to the nearest point in the model. */
static void gp_predict(GP *m, const double *x, double *mu, double *sd, double *dmin) {
    int n = m->n, cap = m->cap;
    double *k = m->k, mean = 0, vv = 0;
    *dmin = INFINITY;
    for (int i = 0; i < n; i++) {
        double r = dist(x, m->x[i], m->d);
        if (r < *dmin) *dmin = r;
        k[i] = matern52(r, m->ell);
        mean += k[i] * m->alpha[i];
    }
    for (int i = 0; i < n; i++) {                                   /* v = L^-1 k */
        double s = k[i];
        for (int j = 0; j < i; j++) s -= m->L[(size_t)i * cap + j] * k[j];
        k[i] = s / m->L[(size_t)i * cap + i];
        vv += k[i] * k[i];
    }
    double var = m->s2 * (1 - vv);
    *mu = mean;
    *sd = var > 0 ? sqrt(var) : 0;
}

static double expected_improvement(double mu, double sd, double best) {
    double imp = mu - best;
    if (sd < 1e-12) return imp > 0 ? imp : 0;
    double z = imp / sd;
    return imp * 0.5 * erfc(-z / sqrt(2.0)) + sd * exp(-0.5 * z * z) / sqrt(2 * PI);
}

/* ----------------------------------------------------------------- main */

static void usage(void) {
    fprintf(stderr, "usage: bo [-y OBJECTIVE] [-i IGNORED_COLUMN]... [-b BATCH] [--min] [--dump] table.csv\n");
    exit(2);
}

int main(int argc, char **argv) {
    const char *path = NULL, *yname = NULL, *ignore[64];
    int nign = 0, batch = 1, minimize = 0, dump = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-y") && i + 1 < argc) yname = argv[++i];
        else if (!strcmp(argv[i], "-i") && i + 1 < argc && nign < 64) ignore[nign++] = argv[++i];
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--min")) minimize = 1;
        else if (!strcmp(argv[i], "--dump")) dump = 1;
        else if (argv[i][0] == '-' || path) usage();
        else path = argv[i];
    }
    if (!path || batch < 1) usage();

    Table t = read_csv(path);
    int N = t.nrow - 1, C = t.ncol, ycol = C - 1;
    if (N < 1 || C < 2) DIE("%s: need a header, at least one feature column and an objective column", path);
    if (yname) {
        for (ycol = 0; ycol < C && strcmp(CELL(t, 0, ycol), yname); ycol++) ;
        if (ycol == C) DIE("no column named '%s'", yname);
    }

    /* Classify columns and lay out the feature vector. */
    enum { SKIP, NUMERIC, CATEGORICAL };
    int *kind = xcalloc(C, sizeof *kind), *off = xcalloc(C, sizeof *off), *nlev = xcalloc(C, sizeof *nlev);
    double *lo = xcalloc(C, sizeof *lo), *hi = xcalloc(C, sizeof *hi), v;
    char ***lev = xcalloc(C, sizeof *lev);
    int d = 0, nnum = 0, ncat = 0;
    for (int c = 0; c < C; c++) {
        int skip = c == ycol;
        for (int i = 0; i < nign; i++) skip |= !strcmp(CELL(t, 0, c), ignore[i]);
        if (skip) continue;
        kind[c] = NUMERIC;
        for (int r = 1; r <= N && kind[c] == NUMERIC; r++)
            if (!is_number(CELL(t, r, c), &v)) kind[c] = CATEGORICAL;
        off[c] = d;
        if (kind[c] == NUMERIC) {
            lo[c] = INFINITY, hi[c] = -INFINITY;
            for (int r = 1; r <= N; r++) {
                is_number(CELL(t, r, c), &v);
                if (v < lo[c]) lo[c] = v;
                if (v > hi[c]) hi[c] = v;
            }
            d++, nnum++;
        } else {
            lev[c] = xmalloc(N * sizeof **lev);
            for (int r = 1; r <= N; r++) {
                int l = 0;
                while (l < nlev[c] && strcmp(lev[c][l], CELL(t, r, c))) l++;
                if (l == nlev[c]) lev[c][nlev[c]++] = CELL(t, r, c);
            }
            d += nlev[c], ncat++;
        }
    }
    if (!d) DIE("no feature columns");

    /* Encode features; split rows into measurements and candidates. */
    double *X = xcalloc((size_t)N * d, sizeof *X), *yraw = xmalloc(N * sizeof *yraw);
    int *obs = xmalloc(N * sizeof *obs), n = 0;
    char *taken = xcalloc(N, 1);
    for (int r = 0; r < N; r++) {
        double *x = X + (size_t)r * d;
        for (int c = 0; c < C; c++) {
            const char *s = CELL(t, r + 1, c);
            if (kind[c] == NUMERIC) {
                is_number(s, &v);
                x[off[c]] = hi[c] > lo[c] ? (v - lo[c]) / (hi[c] - lo[c]) : 0;
            } else if (kind[c] == CATEGORICAL) {
                int l = 0;
                while (strcmp(lev[c][l], s)) l++;
                x[off[c] + l] = 1;
            }
        }
        const char *s = CELL(t, r + 1, ycol);
        if (is_number(s, &v)) { yraw[n] = minimize ? -v : v; obs[n++] = r; taken[r] = 1; }
        else if (!is_missing(s)) DIE("row %d: objective '%s' is not a number", r + 1, s);
    }
    if (n < 2) DIE("need at least 2 measured rows to fit a model (found %d)", n);
    if (n == N) DIE("every row already has a measurement; add candidate rows with an empty objective");
    if (batch > N - n) batch = N - n;

    /* Standardize y, build the model, fit hyperparameters. */
    double ymean = 0, ystd = 0;
    for (int i = 0; i < n; i++) ymean += yraw[i] / n;
    for (int i = 0; i < n; i++) ystd += (yraw[i] - ymean) * (yraw[i] - ymean) / n;
    ystd = ystd > 0 ? sqrt(ystd) : 1;

    GP m = {n, n + batch - 1, d, NULL, NULL, NULL, NULL, NULL, NULL, 1, 0.01, 1};
    m.x = xmalloc(m.cap * sizeof *m.x);
    m.y = xmalloc(m.cap * sizeof *m.y);
    m.alpha = xmalloc(m.cap * sizeof *m.alpha);
    m.k = xmalloc(m.cap * sizeof *m.k);
    m.D = xmalloc((size_t)m.cap * m.cap * sizeof *m.D);
    m.L = xmalloc((size_t)m.cap * m.cap * sizeof *m.L);
    for (int i = 0; i < n; i++) {
        m.x[i] = X + (size_t)obs[i] * d;
        m.y[i] = (yraw[i] - ymean) / ystd;
        for (int j = 0; j <= i; j++) m.D[(size_t)i * m.cap + j] = dist(m.x[i], m.x[j], d);
    }
    double lml = gp_fit(&m);

    FILE *info = dump ? stderr : stdout;
    fprintf(info, "%d measurements, %d candidates, %d features (%d numeric, %d categorical columns)\n",
            n, N - n, d, nnum, ncat);
    fprintf(info, "GP Matern-5/2: lengthscale %.4g, noise/signal %.3g, log marginal likelihood %.6f\n",
            m.ell, m.g, lml);
    if (dump) printf("row,mean,std,ei\n");
    else printf("Next experiment%s (%s %s):\n", batch > 1 ? "s" : "", minimize ? "minimizing" : "maximizing", CELL(t, 0, ycol));

    /* With few measurements the best fit can be "no structure": the likelihood
       is no higher than for uncorrelated data, and every candidate looks the
       same to the model. Expected improvement then carries no information. */
    int flat = lml <= -0.5 * n * (log(2 * PI) + 1) + 1e-6;

    /* Pick the candidate with the highest expected improvement. If the model
       found no structure, pick the untested neighbour of the best result
       instead. Ties go to the candidate farthest from everything measured.
       For a batch, pretend the predicted mean was measured and repeat
       (kriging believer). */
    for (int b = 0; b < batch; b++) {
        double best = -INFINITY, score = 0, pick_ei = 0, pick_mu = 0, pick_sd = 0, pick_far = 0, mu, sd, far;
        int pick = -1, ibest = 0;
        for (int i = 0; i < m.n; i++) if (m.y[i] > best) best = m.y[ibest = i];
        for (int r = 0; r < N; r++) {
            if (taken[r]) continue;
            gp_predict(&m, X + (size_t)r * d, &mu, &sd, &far);
            double e = expected_improvement(mu, sd, best);
            if (dump && b == 0)
                printf("%d,%.10g,%.10g,%.10g\n", r + 1, (minimize ? -1 : 1) * (mu * ystd + ymean), sd * ystd, e * ystd);
            double sc = flat ? -dist(X + (size_t)r * d, m.x[ibest], d) : e;
            if (pick < 0 || sc > score || (sc == score && far > pick_far)) {
                pick = r; score = sc; pick_ei = e; pick_mu = mu; pick_sd = sd; pick_far = far;
            }
        }
        taken[pick] = 1;
        if (!dump) {
            if (b == 0 && flat)
                printf("  (no structure found in the data yet: suggesting untested neighbours of your best result)\n");
            printf("  row %d:", pick + 1);
            for (int c = 0; c < C; c++) if (c != ycol) printf(" %s=%s", CELL(t, 0, c), CELL(t, pick + 1, c));
            printf("\n    predicted %.4g +/- %.4g, expected improvement %.4g\n",
                   (minimize ? -1 : 1) * (pick_mu * ystd + ymean), pick_sd * ystd, pick_ei * ystd);
        }
        if (b + 1 < batch) {
            int i = m.n++;
            m.x[i] = X + (size_t)pick * d;
            m.y[i] = pick_mu;
            for (int j = 0; j <= i; j++) m.D[(size_t)i * m.cap + j] = dist(m.x[i], m.x[j], d);
            if (!gp_factor(&m, m.ell, m.g)) DIE("batch update failed");
        }
    }

    for (int c = 0; c < C; c++) free(lev[c]);
    free(lev); free(kind); free(off); free(nlev); free(lo); free(hi);
    free(X); free(yraw); free(obs); free(taken);
    free(m.x); free(m.y); free(m.alpha); free(m.k); free(m.D); free(m.L);
    free(t.cell); free(t.buf);
    return 0;
}
