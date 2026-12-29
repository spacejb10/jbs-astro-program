/* SEP (folder sep/) for many stars in one call, without Python's lock. Each function repeats what SEP's Python module does. */

#include <string.h>

#include "sep/sep.h"

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

static sep_image picture(const float *data, const float *noise, const uint8_t *mask, int64_t h, int64_t w, double gain)
{
    sep_image im;
    memset(&im, 0, sizeof im);
    im.data = data, im.dtype = SEP_TFLOAT, im.w = w, im.h = h, im.gain = gain;
    im.noise = noise, im.ndtype = SEP_TFLOAT, im.noise_type = noise ? SEP_NOISE_STDDEV : SEP_NOISE_NONE;
    im.mask = mask, im.mdtype = SEP_TBYTE;
    return im;
}

/* The catalogue is SEP's own; copy it with jb_catalog and give it back with jb_free. ``why`` holds 512 characters. */
API int jb_extract(const float *data, const float *noise, const uint8_t *mask, int64_t h, int64_t w, float threshold,
                   int min_area, int64_t pixel_stack, int sub_objects, sep_catalog **found, char *why)
{
    static const float kernel[9] = {1, 2, 1, 2, 4, 2, 1, 2, 1};
    const sep_image im = picture(data, noise, mask, h, w, 0.0);
    sep_set_extract_pixstack((size_t)pixel_stack);
    sep_set_sub_object_limit(sub_objects);
    *found = NULL;
    const int status = sep_extract(&im, threshold, SEP_THRESH_REL, min_area, kernel, 3, 3, SEP_FILTER_MATCHED, 32, 0.005, 1,
                                   1.0, found);
    if (status) {
        char detail[512] = "";
        sep_get_errmsg(status, why);
        sep_get_errdetail(detail);
        const size_t used = strlen(why);
        if (used < 250) strncat(why, detail, 511 - used);
    }
    return status;
}

API int jb_count(const sep_catalog *c) { return c->nobj; }

API void jb_catalog(const sep_catalog *c, double *x, double *y, float *a, float *b, float *theta, float *flux, float *peak,
                    int64_t *npix, short *flag)
{
    const size_t n = (size_t)c->nobj;
    memcpy(x, c->x, n * sizeof *x), memcpy(y, c->y, n * sizeof *y);
    memcpy(a, c->a, n * sizeof *a), memcpy(b, c->b, n * sizeof *b), memcpy(theta, c->theta, n * sizeof *theta);
    memcpy(flux, c->flux, n * sizeof *flux), memcpy(peak, c->peak, n * sizeof *peak);
    memcpy(npix, c->npix, n * sizeof *npix), memcpy(flag, c->flag, n * sizeof *flag);
}

API void jb_free(sep_catalog *c) { sep_catalog_free(c); }

API int jb_flux_radius(const float *data, const uint8_t *mask, int64_t h, int64_t w, int64_t n, const double *x, const double *y,
                       const double *r_max, double share, int subpix, double *radius, short *flag)
{
    const sep_image im = picture(data, NULL, mask, h, w, 0.0);
    int status = 0;
    for (int64_t i = 0; i < n && !status; i++)
        status = sep_flux_radius(&im, x[i], y[i], r_max[i], 0, subpix, 0, NULL, &share, 1, radius + i, flag + i);
    return status;
}

API int jb_winpos(const float *data, const uint8_t *mask, int64_t h, int64_t w, int64_t n, const double *x, const double *y,
                  const double *sigma, double *x_out, double *y_out, short *flag)
{
    const sep_image im = picture(data, NULL, mask, h, w, 0.0);
    int status = 0, rounds;
    for (int64_t i = 0; i < n && !status; i++)
        status = sep_windowed(&im, x[i], y[i], sigma[i] < 1.0 / 2.35 ? 1.0 / 2.35 : sigma[i], 11, 0, x_out + i, y_out + i,
                              &rounds, flag + i);
    return status;
}

API int jb_sum_circle(const float *data, const float *noise, const uint8_t *mask, int64_t h, int64_t w, double gain, int64_t n,
                      const double *x, const double *y, double radius, int subpix, double *flux, double *error, short *flag)
{
    const sep_image im = picture(data, noise, mask, h, w, gain);
    int status = 0;
    double area;
    for (int64_t i = 0; i < n && !status; i++)
        status = sep_sum_circle(&im, x[i], y[i], radius, 0, subpix, 0, flux + i, error + i, &area, flag + i);
    return status;
}
