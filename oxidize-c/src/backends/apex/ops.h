#ifndef OC_APEX_OPS_H
#define OC_APEX_OPS_H
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

/* Only the text trunk of the Apex Flash 1 mixed Q2 checkpoint. */
enum {
    WIDTH = 4096,
    VOCAB = 154880,
    LAYERS = 45,
    HEADS = 64,
    KEY = 128,
    LINEAR = 8192,
    STREAMS = 4,
    RANK = 512,
    REDUCED = 1536,
    EXPERTS = 288,
    ACTIVE = 8,
    FF = 12288,
    MIDDLE = 2048,
    WINDOW = 2048,
    POOL = 4,
    MAX_CTX = 32768
};
typedef struct {
    const uint8_t *data;
    size_t stride;
    int type, cols, rows, groups;
    void *gpu;
    const uint8_t **parts;
} Matrix;
typedef struct Device Device;
#ifdef __cplusplus
extern "C" {
#endif
Device *apex_device_new(Matrix **weights, int count, int ctx);
void apex_device_free(Device *d);
bool apex_project(Device *d, const Matrix *w, const float *x, float *out);
bool apex_recur(Device *d, int layer, int pos, const float *q, const float *k, const float *v,
                const float *decay, const float *beta, float *out);
bool apex_attend(Device *d, int layer, int pos, const float *query, const float *latent,
                 const int *selected, int n, float *result);
bool apex_experts(Device *d, int layer, const Matrix *gate, const Matrix *up, const Matrix *down,
                  const float *x, const int *ids, const float *weights, float *accum,
                  uint64_t *hits, uint64_t *misses);
#ifdef __cplusplus
}
#endif
#endif
