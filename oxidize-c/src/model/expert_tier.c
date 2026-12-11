/*
 * expert_tier.c — device / exclusive RAM / storage cache for routed experts.
 * See expert_tier.h for the policy.
 */
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif

#include "oxidize/expert_tier.h"
#include "oxidize/log.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define SLOT_ALIGN 64u
#define NO_SLOT    UINT32_MAX

enum { LOC_NONE = 0, LOC_DEV = 1, LOC_RAM = 2 };

typedef struct Loc {
    uint8_t  kind, dev;
    uint32_t slot;
} Loc;

/* Slots plus an LRU ring; index n_slots is the ring sentinel, so
 * next[n_slots] is the least recently used slot. Free slots are off the
 * ring. */
typedef struct Pool {
    uint8_t  *mem;      /* host bytes, NULL on a non-host device */
    void     *handle;   /* what the allocator returned           */
    uint32_t  n_slots, n_free;
    int32_t  *owner;
    uint32_t *prev, *next, *free_stack;
} Pool;

typedef struct Layer {
    uint32_t       id, n_experts, n_parts, epoch;
    int            fd;
    OcTierPartLoc *parts;
    size_t         part_off[OC_TIER_MAX_PARTS], part_bytes[OC_TIER_MAX_PARTS];
    size_t         slot_bytes;
    uint32_t      *hits, *pin;
    Loc           *loc;
    uint64_t       lookups;
    Pool           dev[OC_TIER_MAX_DEVICES], ram;
} Layer;

typedef struct Job {
    struct Job *next;
    bool        advise, counted;
    int         fd;
    uint8_t    *dst;
    uint64_t    off, len;
    atomic_int *err;
} Job;

struct OcExpertTier {
    OcExpertTierConfig cfg;
    OcTierDeviceOps    ops;
    bool               custom_dev, host_dev, finalized;
    Layer             *layers;
    uint32_t           n_layers, cap_layers;
    uint32_t           dev_slots[OC_TIER_MAX_DEVICES], ram_slots;
    bool               all_in_memory;
    uint8_t           *staging, *swap_tmp;
    bool              *staging_busy;
    size_t             max_slot;
    OcExpertTierStats  stats;
    pthread_mutex_t    mu;

    pthread_t         *threads;
    uint32_t           n_threads;
    pthread_mutex_t    qmu;
    pthread_cond_t     qcv, done_cv;
    Job               *head, *tail;
    uint32_t           pending;
    bool               stop;
    atomic_int         io_err;
};

/* ─── config ────────────────────────────────────────────────────────────── */

void oc_expert_tier_config_init(OcExpertTierConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->io_threads = 16;
    cfg->read_chunk_bytes = 8ull << 20;
    cfg->staging_slots = 16;
    cfg->promote_margin = 3;
    cfg->admit_margin = 1;
    cfg->victim_scan = 6;
    cfg->age_period = 4096;
    cfg->drop_page_cache = true;
}

uint64_t oc_expert_tier_default_ram(uint64_t headroom, uint64_t floor_bytes,
                                    uint64_t fallback)
{
    static const char *const paths[] = {
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    };
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); ++i) {
        FILE *f = fopen(paths[i], "r");
        if (!f) continue;
        char buf[64];
        char *got = fgets(buf, sizeof(buf), f);
        fclose(f);
        if (!got || buf[0] < '0' || buf[0] > '9') continue;
        unsigned long long v = strtoull(buf, NULL, 10);
        if (v == 0 || v >= (1ull << 50)) continue;   /* "no limit" sentinels */
        uint64_t left = v > headroom ? v - headroom : 0;
        return left > floor_bytes ? left : floor_bytes;
    }
    return fallback;
}

void oc_expert_tier_plan(uint64_t per_slot, uint32_t n_experts,
                         const uint64_t *device_bytes, uint32_t n_devices,
                         uint64_t ram_bytes, uint32_t *device_slots,
                         uint32_t *ram_slots, bool *all_in_memory)
{
    uint32_t left = n_experts;
    for (uint32_t d = 0; d < n_devices; ++d) {
        uint64_t s = per_slot && device_bytes ? device_bytes[d] / per_slot : 0;
        if (s > left) s = left;
        if (device_slots) device_slots[d] = (uint32_t)s;
        left -= (uint32_t)s;
    }
    uint64_t r = per_slot ? ram_bytes / per_slot : 0;
    if (r > left) r = left;
    if (ram_slots) *ram_slots = (uint32_t)r;
    if (all_in_memory) *all_in_memory = n_experts > 0 && r == left;
}

/* ─── I/O workers ───────────────────────────────────────────────────────── */

static void job_run(OcExpertTier *t, Job *j)
{
    if (j->advise) {
#if defined(__linux__)
        (void)posix_fadvise(j->fd, (off_t)j->off, (off_t)j->len, POSIX_FADV_DONTNEED);
#endif
        (void)t;
        return;
    }
    uint64_t done = 0;
    while (done < j->len) {
        ssize_t rc = pread(j->fd, j->dst + done, (size_t)(j->len - done),
                           (off_t)(j->off + done));
        if (rc < 0 && errno == EINTR) continue;
        if (rc <= 0) { atomic_store(j->err, 1); return; }   /* error or EOF */
        done += (uint64_t)rc;
    }
}

static void *worker(void *arg)
{
    OcExpertTier *t = arg;
    for (;;) {
        pthread_mutex_lock(&t->qmu);
        while (!t->head && !t->stop) pthread_cond_wait(&t->qcv, &t->qmu);
        Job *j = t->head;
        if (!j) { pthread_mutex_unlock(&t->qmu); return NULL; }
        t->head = j->next;
        if (!t->head) t->tail = NULL;
        pthread_mutex_unlock(&t->qmu);

        job_run(t, j);
        if (j->counted) {
            pthread_mutex_lock(&t->qmu);
            if (--t->pending == 0) pthread_cond_broadcast(&t->done_cv);
            pthread_mutex_unlock(&t->qmu);
        }
        free(j);
    }
}

static void submit(OcExpertTier *t, const Job *tmpl)
{
    Job *j = t->n_threads ? malloc(sizeof(*j)) : NULL;
    if (!j) {   /* no workers (or no memory): run on the caller */
        Job local = *tmpl;
        job_run(t, &local);
        return;
    }
    *j = *tmpl;
    j->next = NULL;
    pthread_mutex_lock(&t->qmu);
    if (j->counted) t->pending++;
    if (t->tail) t->tail->next = j; else t->head = j;
    t->tail = j;
    pthread_cond_signal(&t->qcv);
    pthread_mutex_unlock(&t->qmu);
}

static void wait_reads(OcExpertTier *t)
{
    pthread_mutex_lock(&t->qmu);
    while (t->pending) pthread_cond_wait(&t->done_cv, &t->qmu);
    pthread_mutex_unlock(&t->qmu);
}

/* Queue the chunked reads of one expert into a flat slot. */
static void submit_expert(OcExpertTier *t, const Layer *L, uint32_t e, uint8_t *dst)
{
    const uint64_t chunk = t->cfg.read_chunk_bytes;
    const OcTierPartLoc *p = L->parts + (size_t)e * L->n_parts;
    for (uint32_t i = 0; i < L->n_parts; ++i)
        for (uint64_t o = 0; o < p[i].nbytes; o += chunk) {
            uint64_t n = p[i].nbytes - o < chunk ? p[i].nbytes - o : chunk;
            Job j = {.counted = true, .fd = L->fd, .dst = dst + L->part_off[i] + o,
                     .off = p[i].offset + o, .len = n, .err = &t->io_err};
            submit(t, &j);
        }
}

static void submit_drop(OcExpertTier *t, const Layer *L, uint32_t e)
{
    if (!t->cfg.drop_page_cache) return;
    const OcTierPartLoc *p = L->parts + (size_t)e * L->n_parts;
    uint64_t lo = UINT64_MAX, hi = 0;
    for (uint32_t i = 0; i < L->n_parts; ++i) {
        if (p[i].offset < lo) lo = p[i].offset;
        if (p[i].offset + p[i].nbytes > hi) hi = p[i].offset + p[i].nbytes;
    }
    if (hi <= lo) return;
    Job j = {.advise = true, .fd = L->fd, .off = lo, .len = hi - lo};
    submit(t, &j);
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ─── pools ─────────────────────────────────────────────────────────────── */

static void pool_unlink(Pool *p, uint32_t s)
{
    p->next[p->prev[s]] = p->next[s];
    p->prev[p->next[s]] = p->prev[s];
}

static void pool_push_mru(Pool *p, uint32_t s)
{
    uint32_t sent = p->n_slots, last = p->prev[sent];
    p->next[last] = s; p->prev[s] = last;
    p->next[s] = sent; p->prev[sent] = s;
}

static void pool_touch(Pool *p, uint32_t s) { pool_unlink(p, s); pool_push_mru(p, s); }

static uint32_t pool_take_free(Pool *p)
{
    return p->n_free ? p->free_stack[--p->n_free] : NO_SLOT;
}

static void pool_give_free(Pool *p, uint32_t s)
{
    p->owner[s] = -1;
    p->free_stack[p->n_free++] = s;
}

static OcError pool_index(Pool *p, uint32_t n_slots)
{
    p->n_slots = n_slots;
    if (!n_slots) return OC_OK;
    p->owner = malloc(n_slots * sizeof(*p->owner));
    p->prev = malloc(((size_t)n_slots + 1) * sizeof(*p->prev));
    p->next = malloc(((size_t)n_slots + 1) * sizeof(*p->next));
    p->free_stack = malloc(n_slots * sizeof(*p->free_stack));
    if (!p->owner || !p->prev || !p->next || !p->free_stack) return OC_ERR_OOM;
    p->prev[n_slots] = p->next[n_slots] = n_slots;
    for (uint32_t i = 0; i < n_slots; ++i) {
        p->owner[i] = -1;
        p->free_stack[i] = n_slots - 1 - i;   /* slot 0 is handed out first */
    }
    p->n_free = n_slots;
    return OC_OK;
}

static void pool_index_free(Pool *p)
{
    free(p->owner); free(p->prev); free(p->next); free(p->free_stack);
    p->owner = NULL; p->prev = p->next = p->free_stack = NULL;
}

static void *host_alloc(size_t bytes)
{
    void *p = NULL;
    size_t rounded = (bytes + SLOT_ALIGN - 1) & ~(size_t)(SLOT_ALIGN - 1);
    return posix_memalign(&p, SLOT_ALIGN, rounded ? rounded : SLOT_ALIGN) ? NULL : p;
}

/* Least-hit of the first victim_scan LRU slots not used by this call. */
static uint32_t lfu_victim(const OcExpertTier *t, const Layer *L, const Pool *p)
{
    uint32_t best = NO_SLOT, best_hits = UINT32_MAX, seen = 0;
    for (uint32_t s = p->n_slots ? p->next[p->n_slots] : 0;
         p->n_slots && s != p->n_slots && seen < t->cfg.victim_scan; s = p->next[s]) {
        uint32_t e = (uint32_t)p->owner[s];
        if (L->pin[e] == L->epoch) continue;
        if (L->hits[e] < best_hits) { best_hits = L->hits[e]; best = s; }
        seen++;
    }
    return best;
}

static OcError dev_upload(OcExpertTier *t, Layer *L, uint32_t d, uint32_t slot,
                          const uint8_t *src)
{
    Pool *p = &L->dev[d];
    size_t off = (size_t)slot * L->slot_bytes;
    if (p->mem) { memcpy(p->mem + off, src, L->slot_bytes); return OC_OK; }
    return t->ops.upload ? t->ops.upload(t->ops.ctx, d, p->handle, off, src, L->slot_bytes)
                         : OC_ERR_BACKEND;
}

static OcError dev_download(OcExpertTier *t, Layer *L, uint32_t d, uint32_t slot,
                            uint8_t *dst)
{
    Pool *p = &L->dev[d];
    size_t off = (size_t)slot * L->slot_bytes;
    if (p->mem) { memcpy(dst, p->mem + off, L->slot_bytes); return OC_OK; }
    return t->ops.download ? t->ops.download(t->ops.ctx, d, p->handle, off, dst, L->slot_bytes)
                           : OC_ERR_BACKEND;
}

static void place(Layer *L, Pool *p, uint8_t kind, uint32_t d, uint32_t slot, uint32_t e)
{
    p->owner[slot] = (int32_t)e;
    pool_push_mru(p, slot);
    L->loc[e] = (Loc){.kind = kind, .dev = (uint8_t)d, .slot = slot};
}

/* A device with a free slot, starting the search at the expert's home
 * device so load spreads evenly. */
static uint32_t dev_with_free(const OcExpertTier *t, const Layer *L, uint32_t e)
{
    uint32_t n = t->cfg.n_devices;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t d = (e + i) % n;
        if (L->dev[d].n_free) return d;
    }
    return OC_TIER_NO_DEVICE;
}

static uint32_t dev_home(const OcExpertTier *t, const Layer *L, uint32_t e)
{
    uint32_t n = t->cfg.n_devices;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t d = (e + i) % n;
        if (L->dev[d].n_slots) return d;
    }
    return OC_TIER_NO_DEVICE;
}

static void try_promote(OcExpertTier *t, Layer *L, uint32_t e, uint32_t rslot)
{
    const uint8_t *src = L->ram.mem + (size_t)rslot * L->slot_bytes;
    uint32_t d = dev_with_free(t, L, e);
    if (d != OC_TIER_NO_DEVICE) {
        Pool *p = &L->dev[d];
        uint32_t s = pool_take_free(p);
        if (dev_upload(t, L, d, s, src) != OC_OK) { pool_give_free(p, s); return; }
        pool_unlink(&L->ram, rslot);
        pool_give_free(&L->ram, rslot);
        place(L, p, LOC_DEV, d, s, e);
        t->stats.promotions++;
        return;
    }
    d = dev_home(t, L, e);
    if (d == OC_TIER_NO_DEVICE) return;
    Pool *p = &L->dev[d];
    uint32_t s = lfu_victim(t, L, p);
    if (s == NO_SLOT) return;
    uint32_t v = (uint32_t)p->owner[s];
    if ((uint64_t)L->hits[e] < (uint64_t)L->hits[v] + t->cfg.promote_margin) return;

    /* One-for-one swap: the victim takes the RAM slot the expert leaves. */
    if (dev_download(t, L, d, s, t->swap_tmp) != OC_OK) return;
    if (dev_upload(t, L, d, s, src) != OC_OK) {
        (void)dev_upload(t, L, d, s, t->swap_tmp);
        return;
    }
    memcpy(L->ram.mem + (size_t)rslot * L->slot_bytes, t->swap_tmp, L->slot_bytes);
    pool_unlink(p, s);
    place(L, p, LOC_DEV, d, s, e);
    pool_unlink(&L->ram, rslot);
    place(L, &L->ram, LOC_RAM, 0, rslot, v);
    t->stats.promotions++;
}

static void try_admit(OcExpertTier *t, Layer *L, uint32_t e, const uint8_t *src)
{
    uint32_t d = dev_with_free(t, L, e);
    if (d != OC_TIER_NO_DEVICE) {
        Pool *p = &L->dev[d];
        uint32_t s = pool_take_free(p);
        if (dev_upload(t, L, d, s, src) != OC_OK) { pool_give_free(p, s); return; }
        place(L, p, LOC_DEV, d, s, e);
        t->stats.admissions++;
        return;
    }
    Pool *p = &L->ram;
    uint8_t kind = LOC_RAM;
    d = 0;
    if (!p->n_slots) {   /* no RAM tier: the device pool is the only cache */
        d = dev_home(t, L, e);
        if (d == OC_TIER_NO_DEVICE) return;
        p = &L->dev[d];
        kind = LOC_DEV;
    }
    uint32_t s = pool_take_free(p);
    if (s == NO_SLOT) {
        s = lfu_victim(t, L, p);
        if (s == NO_SLOT) { t->stats.rejected++; return; }
        uint32_t v = (uint32_t)p->owner[s];
        if ((uint64_t)L->hits[e] < (uint64_t)L->hits[v] + t->cfg.admit_margin) {
            t->stats.rejected++;
            return;
        }
        pool_unlink(p, s);
        L->loc[v] = (Loc){0};
    }
    if (kind == LOC_RAM) memcpy(p->mem + (size_t)s * L->slot_bytes, src, L->slot_bytes);
    else if (dev_upload(t, L, d, s, src) != OC_OK) { pool_give_free(p, s); return; }
    place(L, p, kind, d, s, e);
    t->stats.admissions++;
}

/* ─── lifecycle ─────────────────────────────────────────────────────────── */

OcError oc_expert_tier_new(const OcExpertTierConfig *cfg, OcExpertTier **out)
{
    if (!out) return OC_ERR_INVALID_ARG;
    *out = NULL;
    if (cfg && cfg->n_devices > OC_TIER_MAX_DEVICES) return OC_ERR_INVALID_ARG;
    OcExpertTier *t = calloc(1, sizeof(*t));
    if (!t) return OC_ERR_OOM;
    if (cfg) t->cfg = *cfg; else oc_expert_tier_config_init(&t->cfg);
    if (!t->cfg.io_threads) t->cfg.io_threads = 16;
    if (!t->cfg.read_chunk_bytes) t->cfg.read_chunk_bytes = 8ull << 20;
    if (!t->cfg.staging_slots) t->cfg.staging_slots = 16;
    if (!t->cfg.victim_scan) t->cfg.victim_scan = 6;
    t->host_dev = true;
    if (t->cfg.ops && t->cfg.ops->alloc) {
        t->ops = *t->cfg.ops;
        t->custom_dev = true;
        t->host_dev = t->ops.host_addressable;
    }
    t->cfg.ops = NULL;
    atomic_init(&t->io_err, 0);
    pthread_mutex_init(&t->mu, NULL);
    pthread_mutex_init(&t->qmu, NULL);
    pthread_cond_init(&t->qcv, NULL);
    pthread_cond_init(&t->done_cv, NULL);

    t->threads = calloc(t->cfg.io_threads, sizeof(*t->threads));
    if (t->threads)
        for (uint32_t i = 0; i < t->cfg.io_threads; ++i) {
            if (pthread_create(&t->threads[t->n_threads], NULL, worker, t)) break;
            t->n_threads++;
        }
    *out = t;
    return OC_OK;
}

static void layer_free(OcExpertTier *t, Layer *L)
{
    for (uint32_t d = 0; d < OC_TIER_MAX_DEVICES; ++d) {
        Pool *p = &L->dev[d];
        if (p->handle) {
            if (t->custom_dev) { if (t->ops.release) t->ops.release(t->ops.ctx, d, p->handle); }
            else free(p->handle);
        }
        pool_index_free(p);
    }
    if (L->ram.mem) {
        if (t->cfg.lock_ram) (void)munlock(L->ram.mem, (size_t)L->ram.n_slots * L->slot_bytes);
        free(L->ram.mem);
    }
    pool_index_free(&L->ram);
    free(L->parts); free(L->hits); free(L->pin); free(L->loc);
    if (L->fd >= 0) close(L->fd);
}

void oc_expert_tier_free(OcExpertTier *t)
{
    if (!t) return;
    pthread_mutex_lock(&t->qmu);
    t->stop = true;
    pthread_cond_broadcast(&t->qcv);
    pthread_mutex_unlock(&t->qmu);
    for (uint32_t i = 0; i < t->n_threads; ++i) pthread_join(t->threads[i], NULL);
    free(t->threads);
    for (uint32_t i = 0; i < t->n_layers; ++i) layer_free(t, &t->layers[i]);
    free(t->layers);
    free(t->staging); free(t->swap_tmp); free(t->staging_busy);
    pthread_cond_destroy(&t->qcv);
    pthread_cond_destroy(&t->done_cv);
    pthread_mutex_destroy(&t->qmu);
    pthread_mutex_destroy(&t->mu);
    free(t);
}

static Layer *find_layer(const OcExpertTier *t, uint32_t id)
{
    for (uint32_t i = 0; i < t->n_layers; ++i)
        if (t->layers[i].id == id) return &t->layers[i];
    return NULL;
}

OcError oc_expert_tier_add_layer(OcExpertTier *t, uint32_t layer, const char *path,
                                 uint32_t n_experts, uint32_t n_parts,
                                 const OcTierPartLoc *parts)
{
    if (!t || !path || !parts || !n_experts || !n_parts || n_parts > OC_TIER_MAX_PARTS ||
        t->finalized || find_layer(t, layer))
        return OC_ERR_INVALID_ARG;
    for (uint32_t e = 1; e < n_experts; ++e)
        for (uint32_t p = 0; p < n_parts; ++p)
            if (parts[(size_t)e * n_parts + p].nbytes != parts[p].nbytes)
                return OC_ERR_FORMAT;
    if (t->n_layers == t->cap_layers) {
        uint32_t cap = t->cap_layers ? t->cap_layers * 2 : 64;
        Layer *nl = realloc(t->layers, cap * sizeof(*nl));
        if (!nl) return OC_ERR_OOM;
        t->layers = nl;
        t->cap_layers = cap;
    }
    Layer *L = &t->layers[t->n_layers];
    memset(L, 0, sizeof(*L));
    L->fd = open(path, O_RDONLY);
    if (L->fd < 0) return OC_ERR_IO;
    L->id = layer; L->n_experts = n_experts; L->n_parts = n_parts;
    size_t count = (size_t)n_experts * n_parts, off = 0;
    L->parts = malloc(count * sizeof(*L->parts));
    L->hits = calloc(n_experts, sizeof(*L->hits));
    L->pin = calloc(n_experts, sizeof(*L->pin));
    L->loc = calloc(n_experts, sizeof(*L->loc));
    t->n_layers++;   /* owned from here: oc_expert_tier_free releases it */
    if (!L->parts || !L->hits || !L->pin || !L->loc) return OC_ERR_OOM;
    memcpy(L->parts, parts, count * sizeof(*L->parts));
    for (uint32_t p = 0; p < n_parts; ++p) {
        L->part_off[p] = off;
        L->part_bytes[p] = (size_t)parts[p].nbytes;
        off = (off + L->part_bytes[p] + SLOT_ALIGN - 1) & ~(size_t)(SLOT_ALIGN - 1);
    }
    L->slot_bytes = off ? off : SLOT_ALIGN;
    return OC_OK;
}

OcError oc_expert_tier_finalize(OcExpertTier *t)
{
    if (!t || t->finalized || !t->n_layers) return OC_ERR_INVALID_ARG;
    uint64_t per_slot = 0;
    uint32_t n_experts = t->layers[0].n_experts;
    for (uint32_t i = 0; i < t->n_layers; ++i) {
        per_slot += t->layers[i].slot_bytes;
        if (t->layers[i].slot_bytes > t->max_slot) t->max_slot = t->layers[i].slot_bytes;
        if (t->layers[i].n_experts != n_experts) return OC_ERR_MODEL;
    }
    oc_expert_tier_plan(per_slot, n_experts, t->cfg.device_bytes, t->cfg.n_devices,
                        t->cfg.ram_bytes, t->dev_slots, &t->ram_slots, &t->all_in_memory);

    t->staging = host_alloc((size_t)t->cfg.staging_slots * t->max_slot);
    t->swap_tmp = host_alloc(t->max_slot);
    t->staging_busy = calloc(t->cfg.staging_slots, sizeof(*t->staging_busy));
    if (!t->staging || !t->swap_tmp || !t->staging_busy) return OC_ERR_OOM;

    for (uint32_t i = 0; i < t->n_layers; ++i) {
        Layer *L = &t->layers[i];
        for (uint32_t d = 0; d < t->cfg.n_devices; ++d) {
            Pool *p = &L->dev[d];
            OcError e = pool_index(p, t->dev_slots[d]);
            if (e != OC_OK) return e;
            if (!p->n_slots) continue;
            size_t bytes = (size_t)p->n_slots * L->slot_bytes;
            p->handle = t->custom_dev ? t->ops.alloc(t->ops.ctx, d, bytes) : host_alloc(bytes);
            if (!p->handle) return t->custom_dev ? OC_ERR_BACKEND : OC_ERR_OOM;
            p->mem = t->host_dev ? p->handle : NULL;
        }
        OcError e = pool_index(&L->ram, t->ram_slots);
        if (e != OC_OK) return e;
        if (t->ram_slots) {
            size_t bytes = (size_t)t->ram_slots * L->slot_bytes;
            L->ram.mem = host_alloc(bytes);
            if (!L->ram.mem) return OC_ERR_OOM;
            if (t->cfg.lock_ram) (void)mlock(L->ram.mem, bytes);
        }
    }
    t->finalized = true;
    oc_log(OC_LOG_INFO,
           "expert tier: %u layers x %u experts, %.2f GiB per slot row, RAM %u slots/layer, "
           "zero_disk=%d", t->n_layers, n_experts,
           (double)per_slot / (double)(1ull << 30), t->ram_slots, (int)t->all_in_memory);
    return OC_OK;
}

OcError oc_expert_tier_preload(OcExpertTier *t)
{
    if (!t || !t->finalized) return OC_ERR_INVALID_ARG;
    OcError result = OC_OK;
    pthread_mutex_lock(&t->mu);
    atomic_store(&t->io_err, 0);
    double t0 = now_s();
    for (uint32_t i = 0; i < t->n_layers && result == OC_OK; ++i) {
        Layer *L = &t->layers[i];
        uint32_t e = 0;
        while (e < L->n_experts && L->loc[e].kind != LOC_NONE) e++;
        for (uint32_t d = 0; d < t->cfg.n_devices && result == OC_OK; ++d) {
            Pool *p = &L->dev[d];
            if (p->mem) {
                for (; p->n_free && e < L->n_experts; ++e) {
                    if (L->loc[e].kind != LOC_NONE) continue;
                    uint32_t s = pool_take_free(p);
                    submit_expert(t, L, e, p->mem + (size_t)s * L->slot_bytes);
                    place(L, p, LOC_DEV, d, s, e);
                }
                continue;
            }
            /* Not host-addressable: read through staging in waves. */
            while (p->n_free && e < L->n_experts && result == OC_OK) {
                uint32_t wave[64], n = 0;
                uint32_t cap = t->cfg.staging_slots < 64 ? t->cfg.staging_slots : 64;
                for (; n < cap && n < p->n_free && e < L->n_experts; ++e) {
                    if (L->loc[e].kind != LOC_NONE) continue;
                    submit_expert(t, L, e, t->staging + (size_t)n * t->max_slot);
                    wave[n++] = e;
                }
                wait_reads(t);
                if (atomic_load(&t->io_err)) { result = OC_ERR_IO; break; }
                for (uint32_t k = 0; k < n && result == OC_OK; ++k) {
                    uint32_t s = pool_take_free(p);
                    result = dev_upload(t, L, d, s, t->staging + (size_t)k * t->max_slot);
                    if (result == OC_OK) place(L, p, LOC_DEV, d, s, wave[k]);
                    else pool_give_free(p, s);
                }
                if (!n) break;
            }
        }
        for (; L->ram.n_free && e < L->n_experts && result == OC_OK; ++e) {
            if (L->loc[e].kind != LOC_NONE) continue;
            uint32_t s = pool_take_free(&L->ram);
            submit_expert(t, L, e, L->ram.mem + (size_t)s * L->slot_bytes);
            place(L, &L->ram, LOC_RAM, 0, s, e);
        }
        wait_reads(t);
        if (atomic_load(&t->io_err)) result = OC_ERR_IO;
#if defined(__linux__)
        if (t->cfg.drop_page_cache) (void)posix_fadvise(L->fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    }
    t->stats.read_seconds += now_s() - t0;
    pthread_mutex_unlock(&t->mu);
    return result;
}

/* ─── lookups ───────────────────────────────────────────────────────────── */

OcError oc_expert_tier_part(const OcExpertTier *t, uint32_t layer, uint32_t part,
                            size_t *offset, size_t *nbytes)
{
    const Layer *L = t ? find_layer(t, layer) : NULL;
    if (!L || part >= L->n_parts) return OC_ERR_INVALID_ARG;
    if (offset) *offset = L->part_off[part];
    if (nbytes) *nbytes = L->part_bytes[part];
    return OC_OK;
}

uint32_t oc_expert_tier_wave(const OcExpertTier *t) { return t ? t->cfg.staging_slots : 0; }

static void staging_release(OcExpertTier *t, OcTierRef *refs, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        if (refs[i].hit == OC_TIER_HIT_DISK && refs[i].staging_ != NO_SLOT) {
            t->staging_busy[refs[i].staging_] = false;
            refs[i].staging_ = NO_SLOT;
        }
}

OcError oc_expert_tier_acquire(OcExpertTier *t, uint32_t layer,
                               const uint32_t *experts, uint32_t n,
                               bool update_cache, OcTierRef *refs)
{
    Layer *L = t ? find_layer(t, layer) : NULL;
    if (!L || !t->finalized || !experts || !refs || !n || n > t->cfg.staging_slots)
        return OC_ERR_INVALID_ARG;
    pthread_mutex_lock(&t->mu);
    if (++L->epoch == 0) {   /* wrapped: stale pins must not match */
        memset(L->pin, 0, L->n_experts * sizeof(*L->pin));
        L->epoch = 1;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (experts[i] >= L->n_experts || L->pin[experts[i]] == L->epoch) {
            pthread_mutex_unlock(&t->mu);
            return OC_ERR_INVALID_ARG;
        }
        L->pin[experts[i]] = L->epoch;
    }

    atomic_store(&t->io_err, 0);
    uint32_t n_disk = 0, next_staging = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t e = experts[i];
        OcTierRef *r = &refs[i];
        *r = (OcTierRef){.expert = e, .device = OC_TIER_NO_DEVICE, .slot_ = NO_SLOT,
                         .staging_ = NO_SLOT, .update_ = update_cache};
        if (update_cache) {
            if (L->hits[e] != UINT32_MAX) L->hits[e]++;
            if (t->cfg.age_period && ++L->lookups % t->cfg.age_period == 0)
                for (uint32_t k = 0; k < L->n_experts; ++k) L->hits[k] >>= 1;
        }
        Loc loc = L->loc[e];
        if (loc.kind == LOC_DEV) {
            Pool *p = &L->dev[loc.dev];
            if (update_cache) pool_touch(p, loc.slot);
            r->hit = OC_TIER_HIT_DEVICE;
            r->device = loc.dev;
            r->slot_ = loc.slot;
            r->device_pool = p->handle;
            r->device_offset = (size_t)loc.slot * L->slot_bytes;
            r->host = p->mem ? p->mem + r->device_offset : NULL;
            t->stats.device_hits++;
        } else if (loc.kind == LOC_RAM) {
            if (update_cache) pool_touch(&L->ram, loc.slot);
            r->hit = OC_TIER_HIT_RAM;
            r->slot_ = loc.slot;
            r->host = L->ram.mem + (size_t)loc.slot * L->slot_bytes;
            t->stats.ram_hits++;
        } else {
            while (next_staging < t->cfg.staging_slots && t->staging_busy[next_staging])
                next_staging++;
            if (next_staging == t->cfg.staging_slots) {   /* an unreleased acquire */
                wait_reads(t);
                staging_release(t, refs, i);
                pthread_mutex_unlock(&t->mu);
                return OC_ERR_INTERNAL;
            }
            t->staging_busy[next_staging] = true;
            r->hit = OC_TIER_HIT_DISK;
            r->staging_ = next_staging;
            r->host = t->staging + (size_t)next_staging * t->max_slot;
            submit_expert(t, L, e, t->staging + (size_t)next_staging * t->max_slot);
            t->stats.disk_reads++;
            t->stats.disk_bytes += L->slot_bytes;
            n_disk++;
        }
    }
    OcError result = OC_OK;
    if (n_disk) {
        double t0 = now_s();
        wait_reads(t);
        t->stats.read_seconds += now_s() - t0;
        if (atomic_load(&t->io_err)) {
            staging_release(t, refs, n);
            result = OC_ERR_IO;
        } else {
            for (uint32_t i = 0; i < n; ++i)
                if (refs[i].hit == OC_TIER_HIT_DISK) submit_drop(t, L, refs[i].expert);
        }
    }
    pthread_mutex_unlock(&t->mu);
    return result;
}

void oc_expert_tier_release(OcExpertTier *t, uint32_t layer, OcTierRef *refs, uint32_t n)
{
    Layer *L = t ? find_layer(t, layer) : NULL;
    if (!L || !refs) return;
    pthread_mutex_lock(&t->mu);
    for (uint32_t i = 0; i < n; ++i) {
        OcTierRef *r = &refs[i];
        if (!r->update_ || r->expert >= L->n_experts) continue;
        if (r->hit == OC_TIER_HIT_RAM) {
            /* An earlier swap in this loop cannot have moved it: experts of
             * this call are pinned. */
            if (L->loc[r->expert].kind == LOC_RAM) try_promote(t, L, r->expert, r->slot_);
        } else if (r->hit == OC_TIER_HIT_DISK && r->staging_ != NO_SLOT) {
            try_admit(t, L, r->expert, t->staging + (size_t)r->staging_ * t->max_slot);
        }
        r->host = NULL;
    }
    staging_release(t, refs, n);
    pthread_mutex_unlock(&t->mu);
}

void oc_expert_tier_stats(const OcExpertTier *t, OcExpertTierStats *out)
{
    if (!out) return;
    if (!t) { memset(out, 0, sizeof(*out)); return; }
    *out = t->stats;
}

uint32_t oc_expert_tier_device_slots(const OcExpertTier *t, uint32_t device)
{
    return t && device < OC_TIER_MAX_DEVICES ? t->dev_slots[device] : 0;
}

uint32_t oc_expert_tier_ram_slots(const OcExpertTier *t) { return t ? t->ram_slots : 0; }

bool oc_expert_tier_all_in_memory(const OcExpertTier *t) { return t && t->all_in_memory; }
