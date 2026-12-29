# bo_core.s -- the numerical core of bo.c, written by hand in x86-64 assembly.
#
# Same seven functions as the C version, same arithmetic in the same order:
#   dist, matern52, gp_factor, gp_lml, gp_fit, gp_predict, expected_improvement
# The command-line front end (CSV reading, column encoding, printing) stays in C
# and calls these through the standard System V calling convention.
#
# Linux, x86-64, GNU assembler, Intel syntax. Scalar SSE2 only.
# From libm it calls exp, log, pow and erfc, exactly as the C version does.
#
# struct GP layout (see bo.c):
#    0 int n        16 double **x     40 double *L       64 double ell
#    4 int cap      24 double *y      48 double *alpha   72 double g
#    8 int d        32 double *D      56 double *k       80 double s2

        .intel_syntax noprefix
        .text

# ------------------------------------------------------------------------------
# double dist(const double *a, const double *b, int d)      Euclidean distance
#   rdi = a, rsi = b, edx = d
# ------------------------------------------------------------------------------
        .globl  dist
        .type   dist, @function
dist:
        xorpd   xmm0, xmm0                      # s = 0
        xor     eax, eax                        # i = 0
.Ldist_loop:
        cmp     eax, edx
        jge     .Ldist_done
        movsd   xmm1, QWORD PTR [rdi+rax*8]
        subsd   xmm1, QWORD PTR [rsi+rax*8]     # a[i] - b[i]
        mulsd   xmm1, xmm1
        addsd   xmm0, xmm1                      # s += (a[i]-b[i])^2
        inc     eax
        jmp     .Ldist_loop
.Ldist_done:
        sqrtsd  xmm0, xmm0
        ret
        .size   dist, .-dist

# ------------------------------------------------------------------------------
# double matern52(double r, double ell)
#   a = sqrt(5) r / ell;  return (1 + a + a*a/3) * exp(-a)
#   xmm0 = r, xmm1 = ell
# ------------------------------------------------------------------------------
        .globl  matern52
        .type   matern52, @function
matern52:
        sub     rsp, 24
        movsd   xmm2, QWORD PTR [rip+c_five]
        sqrtsd  xmm2, xmm2                      # sqrt(5)
        mulsd   xmm2, xmm0                      # sqrt(5) * r
        divsd   xmm2, xmm1                      # a
        movsd   QWORD PTR [rsp], xmm2
        movapd  xmm0, xmm2
        xorpd   xmm0, XMMWORD PTR [rip+c_sign]  # -a
        call    exp@PLT                         # xmm0 = exp(-a)
        movsd   xmm2, QWORD PTR [rsp]           # a
        movsd   xmm1, QWORD PTR [rip+c_one]
        addsd   xmm1, xmm2                      # 1 + a
        movapd  xmm3, xmm2
        mulsd   xmm3, xmm2                      # a*a
        divsd   xmm3, QWORD PTR [rip+c_three]   # a*a/3
        addsd   xmm1, xmm3                      # 1 + a + a*a/3
        mulsd   xmm0, xmm1
        add     rsp, 24
        ret
        .size   matern52, .-matern52

# ------------------------------------------------------------------------------
# int gp_factor(GP *m, double ell, double g)
#   Cholesky-factor C = R(ell) + g I = L L' (row by row), then solve
#   alpha = C^-1 y by forward and back substitution.
#   Returns 0 if C is not positive definite, 1 otherwise.
#   rdi = m, xmm0 = ell, xmm1 = g
#   rbx = m, rbp = n, r12 = i, r13 = j, r14 = cap, r15 = L
#   [rsp] = ell, [rsp+8] = g
# ------------------------------------------------------------------------------
        .globl  gp_factor
        .type   gp_factor, @function
gp_factor:
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, 24
        mov     rbx, rdi
        movsd   QWORD PTR [rsp], xmm0
        movsd   QWORD PTR [rsp+8], xmm1
        movsxd  rbp, DWORD PTR [rbx]
        movsxd  r14, DWORD PTR [rbx+4]
        mov     r15, QWORD PTR [rbx+40]
        xor     r12d, r12d                      # i = 0
.Lfac_i:
        cmp     r12, rbp
        jge     .Lfac_solve
        xor     r13d, r13d                      # j = 0
.Lfac_j:
        cmp     r13, r12
        jg      .Lfac_next_i
        jne     .Lfac_offdiag
        movsd   xmm0, QWORD PTR [rip+c_one]     # diagonal: s = 1 + g + 1e-10
        addsd   xmm0, QWORD PTR [rsp+8]
        addsd   xmm0, QWORD PTR [rip+c_jitter]
        jmp     .Lfac_have_s
.Lfac_offdiag:
        mov     rax, r12                        # s = matern52(D[i*cap+j], ell)
        imul    rax, r14
        add     rax, r13
        mov     rcx, QWORD PTR [rbx+32]
        movsd   xmm0, QWORD PTR [rcx+rax*8]
        movsd   xmm1, QWORD PTR [rsp]
        call    matern52
.Lfac_have_s:
        mov     rax, r12
        imul    rax, r14
        lea     rsi, [r15+rax*8]                # rsi = row i of L
        mov     rax, r13
        imul    rax, r14
        lea     rdi, [r15+rax*8]                # rdi = row j of L
        xor     ecx, ecx                        # k = 0
.Lfac_k:
        cmp     rcx, r13
        jge     .Lfac_k_done
        movsd   xmm1, QWORD PTR [rsi+rcx*8]
        mulsd   xmm1, QWORD PTR [rdi+rcx*8]
        subsd   xmm0, xmm1                      # s -= L[i][k] * L[j][k]
        inc     rcx
        jmp     .Lfac_k
.Lfac_k_done:
        cmp     r13, r12
        je      .Lfac_diag
        divsd   xmm0, QWORD PTR [rdi+r13*8]     # L[i][j] = s / L[j][j]
        movsd   QWORD PTR [rsi+r13*8], xmm0
        inc     r13
        jmp     .Lfac_j
.Lfac_diag:
        xorpd   xmm1, xmm1
        ucomisd xmm0, xmm1
        jbe     .Lfac_fail                      # s <= 0 (or NaN): not positive definite
        sqrtsd  xmm0, xmm0
        movsd   QWORD PTR [rsi+r12*8], xmm0     # L[i][i] = sqrt(s)
        inc     r13
        jmp     .Lfac_j
.Lfac_next_i:
        inc     r12
        jmp     .Lfac_i

.Lfac_solve:
        mov     rdx, QWORD PTR [rbx+48]         # alpha
        mov     rcx, QWORD PTR [rbx+24]         # y
        xor     r12d, r12d                      # forward: L z = y
.Lfac_fwd_i:
        cmp     r12, rbp
        jge     .Lfac_back
        movsd   xmm0, QWORD PTR [rcx+r12*8]
        mov     rax, r12
        imul    rax, r14
        lea     rsi, [r15+rax*8]
        xor     r8d, r8d
.Lfac_fwd_k:
        cmp     r8, r12
        jge     .Lfac_fwd_done
        movsd   xmm1, QWORD PTR [rsi+r8*8]
        mulsd   xmm1, QWORD PTR [rdx+r8*8]
        subsd   xmm0, xmm1
        inc     r8
        jmp     .Lfac_fwd_k
.Lfac_fwd_done:
        divsd   xmm0, QWORD PTR [rsi+r12*8]
        movsd   QWORD PTR [rdx+r12*8], xmm0
        inc     r12
        jmp     .Lfac_fwd_i
.Lfac_back:
        lea     r12, [rbp-1]                    # backward: L' alpha = z
.Lfac_back_i:
        test    r12, r12
        js      .Lfac_ok
        movsd   xmm0, QWORD PTR [rdx+r12*8]
        lea     r8, [r12+1]
.Lfac_back_k:
        cmp     r8, rbp
        jge     .Lfac_back_done
        mov     rax, r8
        imul    rax, r14
        add     rax, r12
        movsd   xmm1, QWORD PTR [r15+rax*8]     # L[k][i]
        mulsd   xmm1, QWORD PTR [rdx+r8*8]
        subsd   xmm0, xmm1
        inc     r8
        jmp     .Lfac_back_k
.Lfac_back_done:
        mov     rax, r12
        imul    rax, r14
        add     rax, r12
        divsd   xmm0, QWORD PTR [r15+rax*8]
        movsd   QWORD PTR [rdx+r12*8], xmm0
        dec     r12
        jmp     .Lfac_back_i
.Lfac_ok:
        movsd   xmm0, QWORD PTR [rsp]
        movsd   QWORD PTR [rbx+64], xmm0        # m->ell
        movsd   xmm0, QWORD PTR [rsp+8]
        movsd   QWORD PTR [rbx+72], xmm0        # m->g
        mov     eax, 1
        jmp     .Lfac_ret
.Lfac_fail:
        xor     eax, eax
.Lfac_ret:
        add     rsp, 24
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        ret
        .size   gp_factor, .-gp_factor

# ------------------------------------------------------------------------------
# double gp_lml(GP *m, double log_ell, double log_g)
#   Log marginal likelihood with the signal variance profiled out:
#   s2 = y' C^-1 y / n;  lml = -0.5 (n log(2 pi s2) + log|C| + n)
#   rdi = m, xmm0 = log10(ell), xmm1 = log10(g)
#   rbx = m, r12 = i, r13 = n;  [rsp] log_g, [rsp+8] ell, [rsp+16] q, [rsp+24] logdet
# ------------------------------------------------------------------------------
        .globl  gp_lml
        .type   gp_lml, @function
gp_lml:
        push    rbx
        push    r12
        push    r13
        sub     rsp, 32
        mov     rbx, rdi
        movsd   QWORD PTR [rsp], xmm1
        movapd  xmm1, xmm0
        movsd   xmm0, QWORD PTR [rip+c_ten]
        call    pow@PLT                         # ell = 10^log_ell
        movsd   QWORD PTR [rsp+8], xmm0
        movsd   xmm0, QWORD PTR [rip+c_ten]
        movsd   xmm1, QWORD PTR [rsp]
        call    pow@PLT                         # g = 10^log_g
        movapd  xmm1, xmm0
        movsd   xmm0, QWORD PTR [rsp+8]
        mov     rdi, rbx
        call    gp_factor
        test    eax, eax
        jz      .Llml_neg_inf
        xorpd   xmm0, xmm0
        movsd   QWORD PTR [rsp+16], xmm0        # q = 0
        movsd   QWORD PTR [rsp+24], xmm0        # logdet = 0
        movsxd  r13, DWORD PTR [rbx]
        xor     r12d, r12d
.Llml_loop:
        cmp     r12, r13
        jge     .Llml_after
        mov     rax, QWORD PTR [rbx+24]
        movsd   xmm0, QWORD PTR [rax+r12*8]
        mov     rax, QWORD PTR [rbx+48]
        mulsd   xmm0, QWORD PTR [rax+r12*8]     # y[i] * alpha[i]
        addsd   xmm0, QWORD PTR [rsp+16]
        movsd   QWORD PTR [rsp+16], xmm0        # q += ...
        movsxd  rax, DWORD PTR [rbx+4]
        imul    rax, r12
        add     rax, r12
        mov     rcx, QWORD PTR [rbx+40]
        movsd   xmm0, QWORD PTR [rcx+rax*8]     # L[i][i]
        call    log@PLT
        addsd   xmm0, xmm0                      # 2 log L[i][i]
        addsd   xmm0, QWORD PTR [rsp+24]
        movsd   QWORD PTR [rsp+24], xmm0        # logdet += ...
        inc     r12
        jmp     .Llml_loop
.Llml_after:
        movsd   xmm0, QWORD PTR [rsp+16]
        xorpd   xmm1, xmm1
        ucomisd xmm0, xmm1
        jbe     .Llml_neg_inf                   # !(q > 0)
        cvtsi2sd xmm1, r13
        divsd   xmm0, xmm1                      # s2 = q / n
        movsd   QWORD PTR [rbx+80], xmm0
        mulsd   xmm0, QWORD PTR [rip+c_two_pi]
        call    log@PLT                         # log(2 pi s2)
        cvtsi2sd xmm1, r13
        mulsd   xmm0, xmm1                      # n log(2 pi s2)
        addsd   xmm0, QWORD PTR [rsp+24]        # + logdet
        addsd   xmm0, xmm1                      # + n
        mulsd   xmm0, QWORD PTR [rip+c_neg_half]
        jmp     .Llml_ret
.Llml_neg_inf:
        movsd   xmm0, QWORD PTR [rip+c_neg_inf]
.Llml_ret:
        add     rsp, 32
        pop     r13
        pop     r12
        pop     rbx
        ret
        .size   gp_lml, .-gp_lml

# ------------------------------------------------------------------------------
# double gp_fit(GP *m)
#   Maximize gp_lml over log10(ell) in [-1.5, 2] and log10(g) in [-6, 1]:
#   15 x 15 grid, then pattern search (8 neighbours, halve the step when stuck).
#   rbx = m, r12d/r13d = loop counters
#   [rsp]    best   [rsp+8]  b0   [rsp+16] b1   [rsp+24] step0  [rsp+32] step1
#   [rsp+40] nbest  [rsp+48] nb0  [rsp+56] nb1  [rsp+64] c0     [rsp+72] c1
# ------------------------------------------------------------------------------
        .globl  gp_fit
        .type   gp_fit, @function
gp_fit:
        push    rbx
        push    r12
        push    r13
        sub     rsp, 80
        mov     rbx, rdi
        mov     rax, QWORD PTR [rip+c_neg_inf]
        mov     QWORD PTR [rsp], rax            # best = -inf
        xor     eax, eax
        mov     QWORD PTR [rsp+8], rax          # b0 = 0
        mov     rax, QWORD PTR [rip+c_neg_two]
        mov     QWORD PTR [rsp+16], rax         # b1 = -2
        mov     rax, QWORD PTR [rip+c_quarter]
        mov     QWORD PTR [rsp+24], rax         # step0 = 0.25
        mov     rax, QWORD PTR [rip+c_half]
        mov     QWORD PTR [rsp+32], rax         # step1 = 0.5
        xor     r12d, r12d                      # i = 0
.Lfit_gi:
        cmp     r12d, 14
        jg      .Lfit_grid_done
        xor     r13d, r13d                      # j = 0
.Lfit_gj:
        cmp     r13d, 14
        jg      .Lfit_gi_next
        cvtsi2sd xmm0, r12d
        mulsd   xmm0, QWORD PTR [rsp+24]
        addsd   xmm0, QWORD PTR [rip+c_lo0]     # lo0 + i*step0
        movsd   QWORD PTR [rsp+64], xmm0
        cvtsi2sd xmm1, r13d
        mulsd   xmm1, QWORD PTR [rsp+32]
        addsd   xmm1, QWORD PTR [rip+c_lo1]     # lo1 + j*step1
        movsd   QWORD PTR [rsp+72], xmm1
        mov     rdi, rbx
        call    gp_lml
        movsd   xmm1, QWORD PTR [rsp]
        addsd   xmm1, QWORD PTR [rip+c_tol]
        ucomisd xmm0, xmm1
        jbe     .Lfit_gj_next                   # keep only if v > best + TOL
        movsd   QWORD PTR [rsp], xmm0
        mov     rax, QWORD PTR [rsp+64]
        mov     QWORD PTR [rsp+8], rax
        mov     rax, QWORD PTR [rsp+72]
        mov     QWORD PTR [rsp+16], rax
.Lfit_gj_next:
        inc     r13d
        jmp     .Lfit_gj
.Lfit_gi_next:
        inc     r12d
        jmp     .Lfit_gi
.Lfit_grid_done:
        movsd   xmm0, QWORD PTR [rsp]
        ucomisd xmm0, QWORD PTR [rip+c_neg_inf]
        jne     .Lfit_search
        jp      .Lfit_search
        call    bo_fit_failed@PLT               # best == -inf: no valid model (does not return)
.Lfit_search:
        movsd   xmm0, QWORD PTR [rsp+24]
        ucomisd xmm0, QWORD PTR [rip+c_min_step]
        jbe     .Lfit_finish                    # while (step0 > 1e-6)
        mov     rax, QWORD PTR [rsp]
        mov     QWORD PTR [rsp+40], rax         # nbest = best
        mov     rax, QWORD PTR [rsp+8]
        mov     QWORD PTR [rsp+48], rax         # nb0 = b0
        mov     rax, QWORD PTR [rsp+16]
        mov     QWORD PTR [rsp+56], rax         # nb1 = b1
        mov     r12d, -1                        # dx
.Lfit_dx:
        cmp     r12d, 1
        jg      .Lfit_dx_done
        mov     r13d, -1                        # dy
.Lfit_dy:
        cmp     r13d, 1
        jg      .Lfit_dx_next
        cvtsi2sd xmm0, r12d
        mulsd   xmm0, QWORD PTR [rsp+24]
        addsd   xmm0, QWORD PTR [rsp+8]         # c0 = b0 + dx*step0
        movsd   QWORD PTR [rsp+64], xmm0
        cvtsi2sd xmm1, r13d
        mulsd   xmm1, QWORD PTR [rsp+32]
        addsd   xmm1, QWORD PTR [rsp+16]        # c1 = b1 + dy*step1
        movsd   QWORD PTR [rsp+72], xmm1
        mov     eax, r12d
        or      eax, r13d
        jz      .Lfit_dy_next                   # skip the centre
        ucomisd xmm0, QWORD PTR [rip+c_lo0]
        jb      .Lfit_dy_next                   # skip points outside the box
        ucomisd xmm0, QWORD PTR [rip+c_hi0]
        ja      .Lfit_dy_next
        ucomisd xmm1, QWORD PTR [rip+c_lo1]
        jb      .Lfit_dy_next
        ucomisd xmm1, QWORD PTR [rip+c_hi1]
        ja      .Lfit_dy_next
        mov     rdi, rbx
        call    gp_lml
        movsd   xmm1, QWORD PTR [rsp+40]
        addsd   xmm1, QWORD PTR [rip+c_tol]
        ucomisd xmm0, xmm1
        jbe     .Lfit_dy_next                   # keep only if v > nbest + TOL
        movsd   QWORD PTR [rsp+40], xmm0
        mov     rax, QWORD PTR [rsp+64]
        mov     QWORD PTR [rsp+48], rax
        mov     rax, QWORD PTR [rsp+72]
        mov     QWORD PTR [rsp+56], rax
.Lfit_dy_next:
        inc     r13d
        jmp     .Lfit_dy
.Lfit_dx_next:
        inc     r12d
        jmp     .Lfit_dx
.Lfit_dx_done:
        movsd   xmm0, QWORD PTR [rsp+40]
        ucomisd xmm0, QWORD PTR [rsp]
        jbe     .Lfit_halve                     # no neighbour was better
        movsd   QWORD PTR [rsp], xmm0           # move to the best neighbour
        mov     rax, QWORD PTR [rsp+48]
        mov     QWORD PTR [rsp+8], rax
        mov     rax, QWORD PTR [rsp+56]
        mov     QWORD PTR [rsp+16], rax
        jmp     .Lfit_search
.Lfit_halve:
        movsd   xmm0, QWORD PTR [rsp+24]
        mulsd   xmm0, QWORD PTR [rip+c_half]
        movsd   QWORD PTR [rsp+24], xmm0
        movsd   xmm0, QWORD PTR [rsp+32]
        mulsd   xmm0, QWORD PTR [rip+c_half]
        movsd   QWORD PTR [rsp+32], xmm0
        jmp     .Lfit_search
.Lfit_finish:
        movsd   xmm0, QWORD PTR [rsp+8]         # leave the model at the optimum
        movsd   xmm1, QWORD PTR [rsp+16]
        mov     rdi, rbx
        call    gp_lml
        add     rsp, 80
        pop     r13
        pop     r12
        pop     rbx
        ret
        .size   gp_fit, .-gp_fit

# ------------------------------------------------------------------------------
# void gp_predict(GP *m, const double *x, double *mu, double *sd, double *dmin)
#   Posterior mean and standard deviation at x, and the distance from x to the
#   nearest point in the model.
#   rdi = m, rsi = x, rdx = mu, rcx = sd, r8 = dmin
#   rbx = m, r12 = x, r13 = mu, r14 = sd, r15 = dmin, rbp = i
#   [rsp] = mean, [rsp+16] = vv
# ------------------------------------------------------------------------------
        .globl  gp_predict
        .type   gp_predict, @function
gp_predict:
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, 24
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, rdx
        mov     r14, rcx
        mov     r15, r8
        mov     rax, QWORD PTR [rip+c_pos_inf]
        mov     QWORD PTR [r15], rax            # *dmin = +inf
        xor     eax, eax
        mov     QWORD PTR [rsp], rax            # mean = 0
        mov     QWORD PTR [rsp+16], rax         # vv = 0
        xor     ebp, ebp
.Lpred_k:                                       # k[i] = kernel(x, x_i); mean += k[i] alpha[i]
        movsxd  rax, DWORD PTR [rbx]
        cmp     rbp, rax
        jge     .Lpred_solve
        mov     rdi, r12
        mov     rax, QWORD PTR [rbx+16]
        mov     rsi, QWORD PTR [rax+rbp*8]
        mov     edx, DWORD PTR [rbx+8]
        call    dist                            # xmm0 = r
        ucomisd xmm0, QWORD PTR [r15]
        jae     .Lpred_not_nearer
        movsd   QWORD PTR [r15], xmm0           # r < *dmin
.Lpred_not_nearer:
        movsd   xmm1, QWORD PTR [rbx+64]
        call    matern52
        mov     rax, QWORD PTR [rbx+56]
        movsd   QWORD PTR [rax+rbp*8], xmm0     # k[i]
        mov     rax, QWORD PTR [rbx+48]
        mulsd   xmm0, QWORD PTR [rax+rbp*8]
        addsd   xmm0, QWORD PTR [rsp]
        movsd   QWORD PTR [rsp], xmm0
        inc     rbp
        jmp     .Lpred_k
.Lpred_solve:                                   # v = L^-1 k (in place); vv = v.v
        mov     rsi, QWORD PTR [rbx+56]         # k
        mov     rdi, QWORD PTR [rbx+40]         # L
        movsxd  r8, DWORD PTR [rbx+4]           # cap
        movsxd  r9, DWORD PTR [rbx]             # n
        xor     ebp, ebp
.Lpred_i:
        cmp     rbp, r9
        jge     .Lpred_out
        movsd   xmm0, QWORD PTR [rsi+rbp*8]
        mov     rax, rbp
        imul    rax, r8
        lea     rdx, [rdi+rax*8]                # row i of L
        xor     ecx, ecx
.Lpred_j:
        cmp     rcx, rbp
        jge     .Lpred_j_done
        movsd   xmm1, QWORD PTR [rdx+rcx*8]
        mulsd   xmm1, QWORD PTR [rsi+rcx*8]
        subsd   xmm0, xmm1
        inc     rcx
        jmp     .Lpred_j
.Lpred_j_done:
        divsd   xmm0, QWORD PTR [rdx+rbp*8]
        movsd   QWORD PTR [rsi+rbp*8], xmm0
        mulsd   xmm0, xmm0
        addsd   xmm0, QWORD PTR [rsp+16]
        movsd   QWORD PTR [rsp+16], xmm0
        inc     rbp
        jmp     .Lpred_i
.Lpred_out:
        movsd   xmm0, QWORD PTR [rip+c_one]
        subsd   xmm0, QWORD PTR [rsp+16]        # 1 - vv
        mulsd   xmm0, QWORD PTR [rbx+80]        # var = s2 (1 - vv)
        mov     rax, QWORD PTR [rsp]
        mov     QWORD PTR [r13], rax            # *mu = mean
        xorpd   xmm1, xmm1
        ucomisd xmm0, xmm1
        jbe     .Lpred_zero
        sqrtsd  xmm0, xmm0
        movsd   QWORD PTR [r14], xmm0           # *sd = sqrt(var)
        jmp     .Lpred_ret
.Lpred_zero:
        movsd   QWORD PTR [r14], xmm1           # *sd = 0
.Lpred_ret:
        add     rsp, 24
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        ret
        .size   gp_predict, .-gp_predict

# ------------------------------------------------------------------------------
# double expected_improvement(double mu, double sd, double best)
#   imp = mu - best;  z = imp / sd
#   EI = imp * 0.5 * erfc(-z / sqrt(2)) + sd * exp(-z*z/2) / sqrt(2 pi)
#   xmm0 = mu, xmm1 = sd, xmm2 = best
#   [rsp] imp, [rsp+8] sd, [rsp+16] z, [rsp+24] first term
# ------------------------------------------------------------------------------
        .globl  expected_improvement
        .type   expected_improvement, @function
expected_improvement:
        sub     rsp, 40
        subsd   xmm0, xmm2                      # imp
        movsd   QWORD PTR [rsp], xmm0
        movsd   QWORD PTR [rsp+8], xmm1
        ucomisd xmm1, QWORD PTR [rip+c_tiny]
        jae     .Lei_normal
        xorpd   xmm1, xmm1                      # sd < 1e-12: return max(imp, 0)
        ucomisd xmm0, xmm1
        ja      .Lei_ret
        xorpd   xmm0, xmm0
        jmp     .Lei_ret
.Lei_normal:
        divsd   xmm0, xmm1                      # z
        movsd   QWORD PTR [rsp+16], xmm0
        xorpd   xmm0, XMMWORD PTR [rip+c_sign]  # -z
        movsd   xmm1, QWORD PTR [rip+c_two]
        sqrtsd  xmm1, xmm1
        divsd   xmm0, xmm1                      # -z / sqrt(2)
        call    erfc@PLT
        movsd   xmm1, QWORD PTR [rsp]
        mulsd   xmm1, QWORD PTR [rip+c_half]    # imp * 0.5
        mulsd   xmm1, xmm0                      # ... * erfc(...)
        movsd   QWORD PTR [rsp+24], xmm1
        movsd   xmm0, QWORD PTR [rip+c_neg_half]
        mulsd   xmm0, QWORD PTR [rsp+16]
        mulsd   xmm0, QWORD PTR [rsp+16]        # -0.5 * z * z
        call    exp@PLT
        mulsd   xmm0, QWORD PTR [rsp+8]         # sd * exp(...)
        movsd   xmm1, QWORD PTR [rip+c_two_pi]
        sqrtsd  xmm1, xmm1
        divsd   xmm0, xmm1                      # ... / sqrt(2 pi)
        addsd   xmm0, QWORD PTR [rsp+24]
.Lei_ret:
        add     rsp, 40
        ret
        .size   expected_improvement, .-expected_improvement

# ------------------------------------------------------------------------------
        .section .rodata
        .align  16
c_sign:     .quad 0x8000000000000000, 0         # sign bit, for negation
c_one:      .double 1.0
c_two:      .double 2.0
c_three:    .double 3.0
c_five:     .double 5.0
c_ten:      .double 10.0
c_half:     .double 0.5
c_neg_half: .double -0.5
c_quarter:  .double 0.25
c_neg_two:  .double -2.0
c_jitter:   .double 1e-10
c_tol:      .double 1e-9
c_tiny:     .double 1e-12
c_min_step: .double 1e-6
c_two_pi:   .double 6.28318530717958647692
c_lo0:      .double -1.5
c_hi0:      .double 2.0
c_lo1:      .double -6.0
c_hi1:      .double 1.0
c_pos_inf:  .quad 0x7FF0000000000000
c_neg_inf:  .quad 0xFFF0000000000000

        .section .note.GNU-stack,"",@progbits
