/* Hot loop of the preamble search: dechirp, FFT, normalise, and add up WINDOWS symbols. */
#include <complex.h>
#include <fftw3.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t plan_lock = PTHREAD_MUTEX_INITIALIZER; /* FFTW planning is not thread safe */

static float kth(float *v, int n, int k) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        float p = v[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (v[i] < p) i++;
            while (v[j] > p) j--;
            if (i <= j) { float t = v[i]; v[i++] = v[j]; v[j--] = t; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    return v[k];
}

/* norm: w*n noise-normalised powers; level: w*(n/seg) noise floors, seg = chips/2.
   Writes (first row, bin) pairs to out and returns how many, at most max, or -1. */
int preamble_search(const float complex *x, const float complex *ref, int w, int n, int chips,
                    int windows, float threshold, float clip, float *norm, float *level,
                    int *out, int max) {
    int seg = chips / 2, segs = n / seg, skip = seg > 64 ? seg / 64 : 1, found = 0;
    fftwf_complex *buf = fftwf_alloc_complex(n);
    float *ring = calloc((size_t)windows * n, sizeof(float)), *sum = calloc(n, sizeof(float));
    float tmp[64], *all = malloc(segs * sizeof(float));
    if (!buf || !ring || !sum || !all) return -1;
    pthread_mutex_lock(&plan_lock);
    fftwf_plan plan = fftwf_plan_dft_1d(n, buf, buf, FFTW_FORWARD, FFTW_ESTIMATE);
    pthread_mutex_unlock(&plan_lock);
    for (int r = 0; r < w; r++) {
        const float complex *in = x + (size_t)r * n;
        for (int i = 0; i < n; i++) buf[i] = in[i] * ref[i];
        fftwf_execute(plan);
        float *q = norm + (size_t)r * n, *lev = level + (size_t)r * segs;
        for (int i = 0; i < n; i++)
            q[i] = crealf(buf[i]) * crealf(buf[i]) + cimagf(buf[i]) * cimagf(buf[i]);
        for (int s = 0; s < segs; s++) {
            int m = 0;
            for (int i = 0; i < seg && m < 64; i += skip) tmp[m++] = q[s * seg + i];
            all[s] = lev[s] = kth(tmp, m, m / 2) / 0.693147f + 1e-30f;
        }
        float global = kth(all, segs, segs / 2);
        for (int s = 0; s < segs; s++) {
            /* local floor, so carriers and other signals do not look like peaks */
            if (lev[s] < global) lev[s] = global;
            float g = 1 / lev[s], *p = q + s * seg;
            for (int i = 0; i < seg; i++) p[i] *= g;
        }
        float *old = ring + (size_t)(r % windows) * n;
        for (int part = 0; part < 2; part++) { /* fold bins one bandwidth apart, with wrap */
            int a = part ? n - chips : 0, b = part ? n : n - chips;
            const float *up = part ? q + chips - n : q + chips;
            for (int i = a; i < b; i++) {
                float f = q[i] + up[i];
                f = f < clip ? f : clip;
                sum[i] += f - old[i];
                old[i] = f;
            }
        }
        if (r < windows - 1) continue;
        for (int i = 0; i < n; i++)
            if (sum[i] > threshold && found < max) {
                out[2 * found] = r - windows + 1;
                out[2 * found++ + 1] = i;
            }
    }
    pthread_mutex_lock(&plan_lock);
    fftwf_destroy_plan(plan);
    pthread_mutex_unlock(&plan_lock);
    fftwf_free(buf); free(ring); free(sum); free(all);
    return found;
}
