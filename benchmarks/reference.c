#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 4096 };
static double g[N], x[N], r[N], d[N], hd[N];

static double dot(const double *a, const double *b) {
    double sum = 0;
    for (int i = 0; i < N; ++i) sum += a[i] * b[i];
    return sum;
}

static void step(void) {
    for (int i = 0; i < N; ++i) {
        x[i] = 0;
        r[i] = g[i];
        d[i] = -g[i];
    }
    double rr = dot(r, r);
    for (int k = 0; k < N; ++k) {
        hd[0] = 4*d[0] - d[1];
        for (int i = 1; i < N-1; ++i) hd[i] = 4*d[i] - d[i-1] - d[i+1];
        hd[N-1] = 4*d[N-1] - d[N-2];
        double curvature = dot(d, hd), dd = 0, sd = 0, ss = 0;
        for (int i = 0; i < N; ++i) {
            dd += d[i]*d[i];
            sd += x[i]*d[i];
            ss += x[i]*x[i];
        }
        double gap = fmax(10000 - ss, 0), alpha = rr/curvature;
        if (curvature <= 0 || alpha*(2*sd + alpha*dd) >= gap) {
            double root = sqrt(sd*sd + dd*gap);
            double tau = sd > 0 ? gap/(root + sd) : (root - sd)/dd;
            for (int i = 0; i < N; ++i) x[i] += tau*d[i];
            return;
        }
        double next = 0;
        for (int i = 0; i < N; ++i) {
            x[i] += alpha*d[i];
            r[i] += alpha*hd[i];
            next += r[i]*r[i];
        }
        if (sqrt(next) <= 1e-10) return;
        double beta = next/rr;
        for (int i = 0; i < N; ++i) d[i] = beta*d[i] - r[i];
        rr = next;
    }
    abort();
}

static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return t.tv_sec + t.tv_nsec*1e-9;
}

int main(void) {
    for (int i = 0; i < N; ++i) g[i] = -1;
    for (int run = 0; run < 11; ++run) {
        double start = now();
        for (int j = 0; j < 32; ++j) {
            step();
            __asm__ volatile("" ::: "memory");
        }
        double elapsed = now() - start;
        if (run >= 2) printf("%.9f\n", elapsed*1e9/32);
    }
    for (int i = 0; i < N; ++i) printf("%.17e\n", x[i]);
}
