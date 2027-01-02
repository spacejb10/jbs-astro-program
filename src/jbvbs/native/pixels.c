/* The inner loops that numpy is slow at. Every function has a numpy twin in the application, which is used when this library
   is missing and which the tests compare it with. No function keeps any state, so threads may call them side by side.
   Build: python tools/native.py */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

typedef int64_t i64;

API int jb_version(void) { return 2; }

/* ---- imaging/warp.py: rows top..bottom of the image on the reference grid, bilinear ---- */
API void jb_warp(const float *in, i64 h, i64 w, const double *m, const double *off, i64 top, i64 bottom, i64 out_w,
                 float fill, float *out)
{
    for (i64 r = top; r < bottom; r++) {
        const double y_row = off[0] + m[0] * (double)r, x_row = off[1] + m[2] * (double)r;
        for (i64 c = 0; c < out_w; c++, out++) {
            const double y = y_row + m[1] * (double)c, x = x_row + m[3] * (double)c;
            if (!(y >= 0 && y <= (double)(h - 1) && x >= 0 && x <= (double)(w - 1))) {
                *out = fill;
                continue;
            }
            const i64 y0 = (i64)y, x0 = (i64)x;
            /* On the last row or column the second pixel has no weight, but its NaN would still count. */
            const i64 y1 = y0 + 1 < h ? y0 + 1 : (h > 1 ? h - 2 : 0), x1 = x0 + 1 < w ? x0 + 1 : (w > 1 ? w - 2 : 0);
            const double fy = y - (double)y0, fx = x - (double)x0, gy = 1.0 - fy, gx = 1.0 - fx;
            const float *a = in + y0 * w, *b = in + y1 * w;
            *out = (float)((double)a[x0] * gy * gx + (double)a[x1] * gy * fx + (double)b[x0] * fy * gx +
                           (double)b[x1] * fy * fx);
        }
    }
}

/* ---- imaging/master.py: RunningStats.add, with keep_mask when the sums of the first pass are given ---- */
API void jb_add(i64 n, const float *x, uint16_t *count, float *mean, float *m2, const uint16_t *count1,
                const float *mean1, const float *m21, float noise2, float clip, float allowance, int min_to_clip)
{
    for (i64 i = 0; i < n; i++) {
        const float v = x[i];
        if (!isfinite(v))
            continue;
        if (count1 && count1[i] >= min_to_clip) {
            const float k = (float)count1[i], mu = mean1[i], d = v - mu;
            const float others = (k * mu - v) / (k - 1.0f);
            float variance = m21[i] - d * d * k / (k - 1.0f);
            variance = (variance > 0.0f ? variance : 0.0f) / (k - 2.0f);
            const float share = allowance * others, lowest = noise2 + share * share;
            const float limit = clip * sqrtf((variance > lowest ? variance : lowest) * (1.0f + 1.0f / (k - 1.0f)));
            if (fabsf(v - others) > limit)
                continue;
        }
        count[i] = (uint16_t)(count[i] + 1);
        const float delta = v - mean[i];
        mean[i] += delta / (float)count[i];
        m2[i] += delta * (v - mean[i]);
    }
}

/* ---- photometry/measure.py: clipped_sky and bounded_centroid for some stars ---- */
static double nth(double *a, i64 n, i64 k)
{
    i64 lo = 0, hi = n - 1;
    while (lo < hi) {
        const i64 mid = lo + (hi - lo) / 2;
        double t;
#define SWAP(p, q) (t = a[p], a[p] = a[q], a[q] = t)
        if (a[mid] < a[lo]) SWAP(mid, lo);
        if (a[hi] < a[lo]) SWAP(hi, lo);
        if (a[hi] < a[mid]) SWAP(hi, mid);
        const double pivot = a[mid];
        i64 i = lo, j = hi;
        while (i <= j) {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j) {
                SWAP(i, j);
                i++, j--;
            }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return a[k];
}

static double median(double *a, i64 n)
{
    const double high = nth(a, n, n / 2);
    if (n % 2)
        return high;
    double low = a[0]; /* everything before the middle is smaller now, so the largest of it is the other middle */
    for (i64 i = 1; i < n / 2; i++)
        if (a[i] > low) low = a[i];
    return (low + high) / 2;
}

static void clipped(const double *z, double *work, i64 total, double kappa, double *mean_out, double *sigma_out, i64 *n_out)
{
    double mean = 0, sigma = 0;
    i64 n = total;
    if (total > 0) {
        for (i64 i = 0; i < total; i++) work[i] = z[i];
        mean = median(work, total);
        for (i64 i = 0; i < total; i++) work[i] = fabs(z[i] - mean);
        sigma = 1.4826 * median(work, total);
        if (!(sigma > 0)) {
            double s = 0, q = 0;
            for (i64 i = 0; i < total; i++) s += z[i];
            s /= (double)total;
            for (i64 i = 0; i < total; i++) q += (z[i] - s) * (z[i] - s);
            sigma = sqrt(q / (double)(total > 1 ? total - 1 : 1));
        }
        for (int round = 0; round < 6; round++) {
            const double limit = kappa * (sigma > 1e-9 ? sigma : 1e-9), base = mean;
            /* Both sums in one go, measured from the last mean, where rounding does no harm. */
            double s = 0, q = 0;
            i64 count = 0;
            for (i64 i = 0; i < total; i++) {
                const double d = z[i] - base;
                const int keep = fabs(d) <= limit;
                const double k = keep ? d : 0.0;
                count += keep;
                s += k;
                q += k * k;
            }
            const double shift = s / (double)(count > 0 ? count : 1), rest = q - s * shift;
            mean = base + shift;
            sigma = sqrt((rest > 0 ? rest : 0.0) / (double)(count > 1 ? count - 1 : 1));
            if (count == n) break;
            n = count;
        }
    }
    *n_out = n;
    *mean_out = n < 10 ? NAN : mean;
    *sigma_out = n < 10 ? NAN : sigma;
}

/* ring: the n_ring offsets of the sky ring. half: the window is every offset within ``window`` of the centre.
   Returns 0, or 1 without memory. */
API int jb_sky_and_centre(const float *data, i64 h, i64 w, i64 stars, const double *x, const double *y, const i64 *ring_dx,
                          const i64 *ring_dy, i64 n_ring, double kappa, double sigma, double radius, double window,
                          const double *max_shift, double min_snr, double *sky, double *sky_sigma, i64 *n_sky,
                          double *cx_out, double *cy_out, uint8_t *ok_out)
{
    const i64 half = (i64)ceil(window), side = 2 * half + 1;
    double *z = malloc(sizeof(double) * (size_t)(2 * n_ring + 1));
    double *ex = malloc(sizeof(double) * (size_t)(2 * side));
    if (!z || !ex) {
        free(z), free(ex);
        return 1;
    }
    double *ey = ex + side;
    for (i64 s = 0; s < stars; s++) {
        const i64 ix = (i64)nearbyint(x[s]), iy = (i64)nearbyint(y[s]);
        i64 total = 0;
        for (i64 i = 0; i < n_ring; i++) {
            const i64 px = ix + ring_dx[i], py = iy + ring_dy[i];
            if (px < 0 || px >= w || py < 0 || py >= h) continue;
            const float v = data[py * w + px];
            if (isfinite(v)) z[total++] = (double)v;
        }
        clipped(z, z + n_ring, total, kappa, sky + s, sky_sigma + s, n_sky + s);

        double cx = x[s], cy = y[s], step = INFINITY, signal = 0, noise = 0;
        for (int round = 0; round < 15; round++) {
            for (i64 i = 0; i < side; i++) { /* a Gaussian is a product of one along x and one along y */
                const double a = (double)(ix + i - half) - cx, b = (double)(iy + i - half) - cy;
                ex[i] = exp(-a * a / (2 * sigma * sigma));
                ey[i] = exp(-b * b / (2 * sigma * sigma));
            }
            double sum = 0, sum_x = 0, sum_y = 0, square = 0;
            for (i64 j = 0; j < side; j++) {
                const i64 py = iy + j - half;
                const double dy = (double)py - cy;
                if (fabs(dy) > radius) continue;
                for (i64 i = 0; i < side; i++) {
                    const i64 px = ix + i - half;
                    const double dx = (double)px - cx;
                    if (dx * dx + dy * dy > radius * radius) continue;
                    if ((double)((i - half) * (i - half) + (j - half) * (j - half)) > window * window) continue;
                    const double weight = ex[i] * ey[j];
                    const double v = px < 0 || px >= w || py < 0 || py >= h ? NAN : (double)data[py * w + px] - sky[s];
                    const double part = weight * v;
                    sum += part, sum_x += part * dx, sum_y += part * dy, square += weight * weight;
                }
            }
            signal = sum, noise = sky_sigma[s] * sqrt(square);
            const double sx = 2 * sum_x / sum, sy = 2 * sum_y / sum;
            step = hypot(sx, sy);
            if (!(isfinite(step) && step > 1e-3 && hypot(cx - x[s], cy - y[s]) <= max_shift[s])) break;
            cx += sx, cy += sy;
        }
        const int ok = signal > min_snr * noise && step < 0.02 && hypot(cx - x[s], cy - y[s]) <= max_shift[s];
        cx_out[s] = ok ? cx : x[s];
        cy_out[s] = ok ? cy : y[s];
        ok_out[s] = (uint8_t)ok;
    }
    free(z), free(ex);
    return 0;
}

/* ---- photometry/measure.py: is any pixel within ``radius`` of the star's pixel marked? ---- */
API void jb_any_near(const uint8_t *mask, i64 h, i64 w, i64 stars, const double *x, const double *y, double radius,
                     uint8_t *out)
{
    const i64 half = (i64)ceil(radius);
    for (i64 s = 0; s < stars; s++) {
        const i64 ix = (i64)nearbyint(x[s]), iy = (i64)nearbyint(y[s]);
        uint8_t hit = 0;
        for (i64 dy = -half; dy <= half && !hit; dy++) {
            const i64 py = iy + dy;
            if (py < 0 || py >= h) continue;
            for (i64 dx = -half; dx <= half; dx++) {
                const i64 px = ix + dx;
                if (px < 0 || px >= w || sqrt((double)(dx * dx + dy * dy)) > radius) continue;
                hit |= mask[py * w + px];
            }
        }
        out[s] = hit;
    }
}

/* One row of int16 sums: out[i] += in[i]. Whole numbers, so every version gives the same. */
static void add_row(int16_t *restrict out, const int16_t *restrict in, i64 n) {
    for (i64 i = 0; i < n; i++) out[i] = (int16_t)(out[i] + in[i]);
}
static int beyond(const int16_t *v, i64 n, int16_t limit) {
    int16_t low = 0, high = 0;
    for (i64 i = 0; i < n; i++) {
        low = v[i] < low ? v[i] : low;
        high = v[i] > high ? v[i] : high;
    }
    return high >= limit || low <= -limit;
}

/* Adds up images shifted by dx, dy (out[y, x] is the sum of in[y + dy, x + dx], where that exists) and lists, row by row,
   the places that reach limit or -limit. A row stays in the fast memory of the processor while it is added up.
   Returns how many there are. Only the first `room` of them are written. */
API i64 jb_shifted_sum(const int16_t *const *in, i64 images, i64 h, i64 w, const i64 *dx, const i64 *dy, int16_t limit,
                       int16_t *row, i64 room, int32_t *ys, int32_t *xs, int16_t *values) {
    i64 found = 0;
    for (i64 y = 0; y < h; y++) {
        memset(row, 0, (size_t)w * sizeof(int16_t));
        for (i64 k = 0; k < images; k++) {
            i64 from = y + dy[k], a = dx[k] < 0 ? -dx[k] : 0, b = dx[k] > 0 ? w - dx[k] : w;
            if (from < 0 || from >= h || a >= b) continue;
            add_row(row + a, in[k] + from * w + a + dx[k], b - a);
        }
        if (!beyond(row, w, limit)) continue;
        for (i64 x = 0; x < w; x++) {
            if (row[x] < limit && row[x] > -limit) continue;
            if (found < room) {
                ys[found] = (int32_t)y;
                xs[found] = (int32_t)x;
                values[found] = row[x];
            }
            found++;
        }
    }
    return found;
}

/* The value of each image at its own place x, y, between the pixels. Beyond the edge everything is 0. */
API void jb_along(const int16_t *const *in, i64 images, i64 h, i64 w, const double *x, const double *y, double *out) {
    for (i64 k = 0; k < images; k++) {
        const double x0 = floor(x[k]), y0 = floor(y[k]), fx = x[k] - x0, fy = y[k] - y0;
        double p[2][2] = {{0, 0}, {0, 0}};
        if (x0 >= -1 && y0 >= -1 && x0 < (double)w && y0 < (double)h)
            for (i64 j = 0; j < 2; j++)
                for (i64 i = 0; i < 2; i++) {
                    const i64 a = (i64)y0 + j, b = (i64)x0 + i;
                    if (a >= 0 && a < h && b >= 0 && b < w) p[j][i] = in[k][a * w + b];
                }
        out[k] = (p[0][0] * (1 - fx) + p[0][1] * fx) * (1 - fy) + (p[1][0] * (1 - fx) + p[1][1] * fx) * fy;
    }
}
