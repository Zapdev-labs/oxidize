/* Single-GPU Apex Flash backend. Matrices keep their original encoding.
 * Each SM warp computes one projection row. Expert slots contain all three
 * projections for the same expert, and survive independent requests. */
#include "ops.h"
#include "unpack.h"
#include "../../compute/quant_tables.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <new>
#include <cstring>

static __device__ __constant__ uint64_t iq_grid[256];
static __device__ __constant__ uint8_t iq_sign[128];

struct Slot {
    int key;
    uint64_t age;
};
struct Device {
    Matrix **matrices;
    int count, ctx, slots;
    uint64_t clock;
    size_t bytes;
    Slot *directory;
    uint8_t *pool, *staging;
    float *scratch, *state, *kv;
};

static bool check(cudaError_t code, int line)
{
    if (code == cudaSuccess) return true;
    std::fprintf(stderr, "apex: CUDA at line %d: %s\n", line, cudaGetErrorString(code));
    return false;
}
#define OK(expr) check((expr), __LINE__)
#define TRY(expr)                                                                                  \
    do {                                                                                           \
        if (!OK(expr)) return false;                                                               \
    } while (0)
#define UP(dst, src, n) TRY(cudaMemcpy(dst, src, (n) * sizeof(float), cudaMemcpyHostToDevice))
#define DOWN(dst, src, n) TRY(cudaMemcpy(dst, src, (n) * sizeof(float), cudaMemcpyDeviceToHost))

void apex_device_free(Device *d)
{
    if (!d) return;
    for (int i = 0; i < d->count; i++)
        cudaFree(d->matrices[i]->gpu);
    cudaFree(d->scratch);
    cudaFree(d->pool);
    if (d->staging) cudaFreeHost(d->staging);
    cudaFree(d->state);
    cudaFree(d->kv);
    delete[] d->directory;
    delete d;
}

static bool initialize(Device *d, Matrix **weights, int count, int ctx)
{
    d->matrices = weights;
    d->ctx = ctx;
    TRY(cudaSetDevice(0));
    TRY(cudaMemcpyToSymbol(iq_grid, IQ2XXS_GRID, sizeof iq_grid));
    TRY(cudaMemcpyToSymbol(iq_sign, KSIGNS_IQ2XS, sizeof iq_sign));
    TRY(cudaMalloc(&d->scratch, 512 * 1024 * sizeof(float)));
    TRY(cudaMalloc(&d->state, 34 * LINEAR * KEY * sizeof(float)));
    TRY(cudaMalloc(&d->kv, (size_t)11 * ctx * RANK * sizeof(float)));
    for (int i = 0; i < count; i++) {
        Matrix *v = weights[i];
        size_t bytes = v->stride * v->rows * v->groups;
        TRY(cudaMalloc(&v->gpu, bytes));
        d->count++;
        TRY(cudaMemcpy(v->gpu, v->data, bytes, cudaMemcpyHostToDevice));
    }
    size_t avail, total;
    TRY(cudaMemGetInfo(&avail, &total));
    const size_t reserve = 1024ull << 20;
    bool bf16 = weights[0]->type == 30; // output projection
    d->bytes = bf16 ? 6u * WIDTH * MIDDLE : (2 * 66 + 84) * ((size_t)WIDTH * MIDDLE / 256);
    if (avail < reserve + ACTIVE * d->bytes) return false;
    d->slots = (int)std::min((avail - reserve) / d->bytes, (size_t)(LAYERS - 3) * EXPERTS);
    d->directory = new (std::nothrow) Slot[d->slots]();
    if (!d->directory) return false;
    TRY(cudaMalloc(&d->pool, d->slots * d->bytes));
    TRY(cudaMallocHost(&d->staging, ACTIVE * d->bytes));
    std::fprintf(stderr, "apex: CUDA expert cache %d slots, %.2f GiB of %.2f GiB\n", d->slots,
                 d->slots * d->bytes / 1073741824., total / 1073741824.);
    return true;
}

Device *apex_device_new(Matrix **weights, int count, int ctx)
{
    Device *d = new (std::nothrow) Device{};
    if (d && !initialize(d, weights, count, ctx)) {
        apex_device_free(d);
        return nullptr;
    }
    return d;
}

static __device__ float reduce_warp(float v)
{
    for (int r = 16; r; r >>= 1)
        v += __shfl_down_sync(0xffffffff, v, r);
    return v;
}

struct Rows {
    const uint8_t *ptr[ACTIVE];
};

template <int TYPE>
static __global__ void matvec(Rows rows, int cols, int n, int pitch, int grouped,
                              const float *input, float *output)
{
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (r >= n) return;
    int e = blockIdx.y;
    const uint8_t *p = rows.ptr[e] + (size_t)r * pitch;
    const float *x = input + (grouped > 0 ? r / grouped : grouped == 0 ? e : 0) * cols;
    float dot = 0;
    for (int k = lane; k < cols; k += 32)
        dot = fmaf(apex_coefficient(p, TYPE, k, iq_grid, iq_sign), x[k], dot);
    dot = reduce_warp(dot);
    if (!lane) output[e * n + r] = dot;
}

static bool launch(Rows rows, const Matrix *v, int batch, int groups, const float *x, float *y)
{
    int n = v->rows * groups;
    dim3 grid((n + 3) / 4, batch);
#define DISPATCH(id)                                                                               \
    case id:                                                                                       \
        matvec<id><<<grid, 128>>>(rows, v->cols, n, (int)v->stride,                                \
                                  groups > 1 ? v->rows : (batch > 1 && v->cols == WIDTH ? -1 : 0), \
                                  x, y);                                                           \
        break
    switch (v->type) {
        DISPATCH(0);
        DISPATCH(8);
        DISPATCH(10);
        DISPATCH(12);
        DISPATCH(16);
        DISPATCH(30);
    default:
        return false;
    }
#undef DISPATCH
    return OK(cudaGetLastError());
}

bool apex_project(Device *d, const Matrix *v, const float *x, float *out)
{
    Rows r = {{(const uint8_t *)v->gpu}};
    float *y = d->scratch + HEADS * RANK;
    UP(d->scratch, x, v->cols * v->groups);
    if (!launch(r, v, 1, v->groups, d->scratch, y)) return false;
    DOWN(out, y, v->rows * v->groups);
    return true;
}

static __global__ void delta(float *s, bool reset, const float *q, const float *k, float *v,
                             const float *decay, const float *beta)
{
    int h = blockIdx.x, j = threadIdx.x, base = h * KEY;
    float read = 0, output = 0;
    float *col = s + base * KEY + j;
    for (int r = 0; r < KEY; r++) {
        float x = reset ? 0 : col[r * KEY] * decay[base + r];
        col[r * KEY] = x;
        read = fmaf(x, k[base + r], read);
    }
    float update = (v[base + j] - read) * beta[h];
    for (int r = 0; r < KEY; r++) {
        float x = fmaf(k[base + r], update, col[r * KEY]);
        col[r * KEY] = x;
        output = fmaf(q[base + r], x, output);
    }
    v[base + j] = output;
}

bool apex_recur(Device *d, int layer, int pos, const float *q, const float *k, const float *v,
                const float *decay, const float *beta, float *out)
{
    float *p = d->scratch;
    UP(p, q, LINEAR);
    UP(p + LINEAR, k, LINEAR);
    UP(p + 2 * LINEAR, v, LINEAR);
    UP(p + 3 * LINEAR, decay, LINEAR);
    UP(p + 4 * LINEAR, beta, HEADS);
    delta<<<HEADS, KEY>>>(d->state + (layer - layer / 4) * LINEAR * KEY, pos == 0, p, p + LINEAR,
                          p + 2 * LINEAR, p + 3 * LINEAR, p + 4 * LINEAR);
    TRY(cudaGetLastError());
    DOWN(out, p + 2 * LINEAR, LINEAR);
    return true;
}

static __global__ void scores(const float *q, const float *kv, const int *ids, int n, float *result)
{
    int j = (blockIdx.x * blockDim.x + threadIdx.x) / 32, h = blockIdx.y;
    if (j >= n) return;
    float sum = 0;
    for (int k = threadIdx.x % 32; k < RANK; k += 32)
        sum = fmaf(q[h * RANK + k], kv[ids[j] * RANK + k], sum);
    sum = reduce_warp(sum);
    if (!(threadIdx.x % 32)) result[h * n + j] = sum * (1.f / 16);
}

static __global__ void attend(const float *s, const float *kv, const int *ids, int n, float *result)
{
    int h = blockIdx.x, j = threadIdx.x;
    __shared__ float weights[WINDOW + POOL], reductions[RANK];
    float peak = -INFINITY;
    for (int i = j; i < n; i += RANK)
        peak = fmaxf(peak, s[h * n + i]);
    reductions[j] = peak;
    __syncthreads();
    for (int r = RANK / 2; r; r /= 2) {
        if (j < r) reductions[j] = fmaxf(reductions[j], reductions[j + r]);
        __syncthreads();
    }
    peak = reductions[0];
    __syncthreads();
    float sum = 0;
    for (int i = j; i < n; i += RANK) {
        weights[i] = expf(s[h * n + i] - peak);
        sum += weights[i];
    }
    reductions[j] = sum;
    __syncthreads();
    for (int r = RANK / 2; r; r /= 2) {
        if (j < r) reductions[j] += reductions[j + r];
        __syncthreads();
    }
    float val = 0;
    for (int i = 0; i < n; i++)
        val = fmaf(weights[i], kv[ids[i] * RANK + j], val);
    result[h * RANK + j] = val / reductions[0];
}

bool apex_attend(Device *d, int layer, int pos, const float *query, const float *latent,
                 const int *selected, int n, float *result)
{
    float *kv = d->kv + (size_t)(layer / 4) * d->ctx * RANK, *p = d->scratch;
    float *y = p + HEADS * RANK, *s = y + HEADS * RANK;
    int *ids = (int *)(s + HEADS * n);
    UP(kv + pos * RANK, latent, RANK);
    UP(p, query, HEADS * RANK);
    TRY(cudaMemcpy(ids, selected, n * sizeof(int), cudaMemcpyHostToDevice));
    scores<<<dim3((n + 3) / 4, HEADS), 128>>>(p, kv, ids, n, s);
    TRY(cudaGetLastError());
    attend<<<HEADS, RANK>>>(s, kv, ids, n, y);
    TRY(cudaGetLastError());
    DOWN(result, y, HEADS * RANK);
    return true;
}

static __global__ void gated(float *gate, const float *up)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    float g = fminf(gate[i], 10.f);
    gate[i] = (g / (1 + expf(-g))) * fmaxf(-10.f, fminf(up[i], 10.f));
}

struct Mix {
    float weight[ACTIVE];
};
static __global__ void sum_branches(float *accum, const float *branches, Mix mix)
{
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    float x = accum[j];
    for (int i = 0; i < ACTIVE; i++)
        x = fmaf(mix.weight[i], branches[i * WIDTH + j], x);
    accum[j] = x;
}

bool apex_experts(Device *d, int layer, const Matrix *gate, const Matrix *up, const Matrix *down,
                  const float *x, const int *ids, const float *weights, float *accum,
                  uint64_t *hits, uint64_t *misses)
{
    const Matrix *mat[] = {gate, up, down};
    Rows rows[3] = {};
    Mix mix = {};
    if (gate->stride * gate->rows + up->stride * up->rows + down->stride * down->rows != d->bytes)
        return false;
    int fill[ACTIVE], missing = 0;
    Slot *targets[ACTIVE];
    for (int j = 0; j < ACTIVE; j++) {
        int key = layer * EXPERTS + ids[j], slot = 0;
        for (int k = 0; k < d->slots; k++) {
            if (d->directory[k].key == key) {
                slot = k;
                break;
            }
            if (d->directory[k].age < d->directory[slot].age) slot = k;
        }
        bool cached = d->directory[slot].key == key;
        if (cached)
            ++*hits;
        else {
            ++*misses;
            d->directory[slot].key = -1;
            fill[missing++] = j;
            targets[j] = &d->directory[slot];
        }
        uint8_t *dst = d->pool + slot * d->bytes;
        for (int k = 0; k < 3; k++) {
            const Matrix *v = mat[k];
            size_t len = v->stride * v->rows;
            rows[k].ptr[j] = dst;
            dst += len;
        }
        d->directory[slot].age = ++d->clock;
        mix.weight[j] = weights[j];
    }
/* Fault independent expert ranges in parallel. Each miss then costs
 * one transfer from pinned memory instead of three pageable transfers.
 * The blocking result copy at the end fences reuse of this staging area. */
#pragma omp parallel for schedule(dynamic, 1) if (missing > 0)
    for (int k = 0; k < 3 * missing; k++) {
        int j = fill[k / 3], part = k % 3;
        const Matrix *v = mat[part];
        size_t len = v->stride * v->rows;
        const uint8_t *src = v->parts ? v->parts[ids[j]] : v->data + ids[j] * len;
        size_t offset = part * (gate->stride * gate->rows);
        std::memcpy(d->staging + (k / 3) * d->bytes + offset, src, len);
    }
    for (int k = 0; k < missing; k++) {
        int j = fill[k];
        TRY(cudaMemcpyAsync(const_cast<uint8_t *>(rows[0].ptr[j]), d->staging + k * d->bytes,
                            d->bytes, cudaMemcpyHostToDevice));
    }
    float *p = d->scratch, *g = p + WIDTH * ACTIVE, *u = g + MIDDLE * ACTIVE;
    float *branches = u + MIDDLE * ACTIVE, *out = branches + WIDTH * ACTIVE;
    UP(p, x, WIDTH);
    if (!launch(rows[0], gate, ACTIVE, 1, p, g) || !launch(rows[1], up, ACTIVE, 1, p, u))
        return false;
    gated<<<MIDDLE * ACTIVE / 256, 256>>>(g, u);
    TRY(cudaGetLastError());
    if (!launch(rows[2], down, ACTIVE, 1, g, branches)) return false;
    UP(out, accum, WIDTH);
    sum_branches<<<WIDTH / 256, 256>>>(out, branches, mix);
    TRY(cudaGetLastError());
    DOWN(accum, out, WIDTH);
    for (int k = 0; k < missing; k++)
        targets[fill[k]]->key = layer * EXPERTS + ids[fill[k]];
    return true;
}
