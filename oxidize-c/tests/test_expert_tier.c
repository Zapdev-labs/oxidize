#define _POSIX_C_SOURCE 200809L  /* mkstemp */
#include <criterion/criterion.h>

#include "oxidize/expert_tier.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define N_LAYERS  2u
#define N_EXPERTS 12u
#define N_PARTS   3u

static const size_t part_bytes[N_PARTS] = {100, 37, 64};
/* 64-byte aligned parts: offsets 0, 128, 192 and a 256-byte slot. */
#define SLOT_BYTES 256u
#define ROW_BYTES  (SLOT_BYTES * N_LAYERS)

typedef struct Fixture {
    char          path[N_LAYERS][64];
    uint8_t      *blob[N_LAYERS];
    size_t        blob_len;
    OcTierPartLoc locs[N_LAYERS][N_EXPERTS * N_PARTS];
} Fixture;

static void fixture_make(Fixture *f)
{
    /* Parts are interleaved across experts with a gap, as tensors in a
     * safetensors file need not be contiguous per expert. */
    size_t per = 0;
    for (unsigned p = 0; p < N_PARTS; ++p) per += part_bytes[p] + 5;
    f->blob_len = 16 + per * N_EXPERTS;
    uint32_t state = 0x2545f491u;
    for (unsigned l = 0; l < N_LAYERS; ++l) {
        f->blob[l] = malloc(f->blob_len);
        cr_assert_not_null(f->blob[l]);
        for (size_t i = 0; i < f->blob_len; ++i) {
            state = state * 1664525u + 1013904223u;
            f->blob[l][i] = (uint8_t)(state >> 24);
        }
        size_t off = 16;
        for (unsigned p = 0; p < N_PARTS; ++p)
            for (unsigned e = 0; e < N_EXPERTS; ++e) {
                f->locs[l][e * N_PARTS + p] = (OcTierPartLoc){off, part_bytes[p]};
                off += part_bytes[p] + 5;
            }
        strcpy(f->path[l], "/tmp/oc_tier_XXXXXX");
        int fd = mkstemp(f->path[l]);
        cr_assert(fd >= 0);
        cr_assert_eq(write(fd, f->blob[l], f->blob_len), (ssize_t)f->blob_len);
        close(fd);
    }
}

static void fixture_free(Fixture *f)
{
    for (unsigned l = 0; l < N_LAYERS; ++l) { unlink(f->path[l]); free(f->blob[l]); }
}

static OcExpertTier *store_make(Fixture *f, OcExpertTierConfig *cfg)
{
    OcExpertTier *t = NULL;
    cr_assert_eq(oc_expert_tier_new(cfg, &t), OC_OK);
    for (unsigned l = 0; l < N_LAYERS; ++l)
        cr_assert_eq(oc_expert_tier_add_layer(t, l + 1, f->path[l], N_EXPERTS, N_PARTS,
                                              f->locs[l]), OC_OK);
    cr_assert_eq(oc_expert_tier_finalize(t), OC_OK);
    return t;
}

static void check_slot(OcExpertTier *t, const Fixture *f, unsigned layer_idx,
                       uint32_t expert, const uint8_t *slot)
{
    cr_assert_not_null(slot);
    for (unsigned p = 0; p < N_PARTS; ++p) {
        size_t off = 0, n = 0;
        cr_assert_eq(oc_expert_tier_part(t, layer_idx + 1, p, &off, &n), OC_OK);
        cr_assert_eq(n, part_bytes[p]);
        const OcTierPartLoc *loc = &f->locs[layer_idx][expert * N_PARTS + p];
        cr_assert_eq(memcmp(slot + off, f->blob[layer_idx] + loc->offset, n), 0,
                     "layer %u expert %u part %u", layer_idx + 1, expert, p);
    }
}

/* Acquire, check contents and tiers, release. `want` may be NULL. */
static void touch(OcExpertTier *t, const Fixture *f, unsigned layer_idx,
                  const uint32_t *experts, uint32_t n, const OcTierHit *want)
{
    OcTierRef refs[16];
    cr_assert_eq(oc_expert_tier_acquire(t, layer_idx + 1, experts, n, true, refs), OC_OK);
    for (uint32_t i = 0; i < n; ++i) {
        cr_assert_eq(refs[i].expert, experts[i]);
        if (want) cr_assert_eq(refs[i].hit, want[i], "expert %u tier", experts[i]);
        check_slot(t, f, layer_idx, experts[i], refs[i].host);
    }
    oc_expert_tier_release(t, layer_idx + 1, refs, n);
}

Test(expert_tier, plan_splits_budgets)
{
    uint64_t dev[3] = {10 * 100, 300 * 100, 0};
    uint32_t slots[3], ram;
    bool all;
    oc_expert_tier_plan(100, 256, dev, 3, 50 * 100, slots, &ram, &all);
    cr_assert_eq(slots[0], 10);
    cr_assert_eq(slots[1], 246);   /* capped: never more slots than experts */
    cr_assert_eq(slots[2], 0);
    cr_assert_eq(ram, 0);
    cr_assert(all);

    dev[1] = 100 * 100;
    oc_expert_tier_plan(100, 256, dev, 2, 50 * 100, slots, &ram, &all);
    cr_assert_eq(slots[1], 100);
    cr_assert_eq(ram, 50);
    cr_assert(!all);

    oc_expert_tier_plan(0, 256, dev, 2, 1000, slots, &ram, &all);
    cr_assert_eq(slots[0] + slots[1] + ram, 0);
}

Test(expert_tier, default_ram_bounds)
{
    uint64_t v = oc_expert_tier_default_ram(UINT64_MAX, 123, 77);
    cr_assert(v == 123 || v == 77);
}

Test(expert_tier, stream_admit_and_lfu_guard)
{
    Fixture f;
    fixture_make(&f);
    OcExpertTierConfig cfg;
    oc_expert_tier_config_init(&cfg);
    cfg.io_threads = 4;
    cfg.read_chunk_bytes = 16;   /* several chunks per part */
    cfg.ram_bytes = 4 * ROW_BYTES;
    cfg.age_period = 0;
    OcExpertTier *t = store_make(&f, &cfg);
    cr_assert_eq(oc_expert_tier_ram_slots(t), 4);
    cr_assert(!oc_expert_tier_all_in_memory(t));

    const uint32_t first[4] = {0, 1, 2, 3};
    const OcTierHit disk4[4] = {OC_TIER_HIT_DISK, OC_TIER_HIT_DISK, OC_TIER_HIT_DISK,
                                OC_TIER_HIT_DISK};
    const OcTierHit ram4[4] = {OC_TIER_HIT_RAM, OC_TIER_HIT_RAM, OC_TIER_HIT_RAM,
                               OC_TIER_HIT_RAM};
    touch(t, &f, 0, first, 4, disk4);
    touch(t, &f, 0, first, 4, ram4);

    OcExpertTierStats st;
    oc_expert_tier_stats(t, &st);
    cr_assert_eq(st.disk_reads, 4);
    cr_assert_eq(st.ram_hits, 4);
    cr_assert_eq(st.admissions, 4);
    cr_assert_eq(st.disk_bytes, 4 * SLOT_BYTES);

    /* Cold experts stream through without displacing twice-hit residents. */
    const uint32_t cold[2] = {4, 5};
    touch(t, &f, 0, cold, 2, disk4);
    touch(t, &f, 0, first, 4, ram4);
    oc_expert_tier_stats(t, &st);
    cr_assert_eq(st.rejected, 2);

    /* Residents are at 3 hits; expert 4 gets in once it leads by the margin. */
    const uint32_t four[1] = {4};
    touch(t, &f, 0, four, 1, disk4);   /* 2 hits */
    touch(t, &f, 0, four, 1, disk4);   /* 3 hits */
    oc_expert_tier_stats(t, &st);
    cr_assert_eq(st.admissions, 4);
    touch(t, &f, 0, four, 1, disk4);   /* 4 hits: admitted over expert 0 */
    oc_expert_tier_stats(t, &st);
    cr_assert_eq(st.admissions, 5);
    touch(t, &f, 0, four, 1, ram4);
    const uint32_t zero[1] = {0};
    touch(t, &f, 0, zero, 1, disk4);

    /* The other layer has its own cache. */
    touch(t, &f, 1, first, 4, disk4);

    oc_expert_tier_free(t);
    fixture_free(&f);
}

Test(expert_tier, promote_is_exclusive_swap)
{
    Fixture f;
    fixture_make(&f);
    OcExpertTierConfig cfg;
    oc_expert_tier_config_init(&cfg);
    cfg.io_threads = 2;
    cfg.n_devices = 1;
    cfg.device_bytes[0] = 2 * ROW_BYTES;
    cfg.ram_bytes = 4 * ROW_BYTES;
    cfg.age_period = 0;
    OcExpertTier *t = store_make(&f, &cfg);
    cr_assert_eq(oc_expert_tier_device_slots(t, 0), 2);
    cr_assert_eq(oc_expert_tier_ram_slots(t), 4);

    const uint32_t six[6] = {0, 1, 2, 3, 4, 5};
    const OcTierHit mixed[6] = {OC_TIER_HIT_DEVICE, OC_TIER_HIT_DEVICE, OC_TIER_HIT_RAM,
                                OC_TIER_HIT_RAM, OC_TIER_HIT_RAM, OC_TIER_HIT_RAM};
    touch(t, &f, 0, six, 6, NULL);     /* cold: devices fill first, then RAM */
    touch(t, &f, 0, six, 6, mixed);    /* residents of one call never evict each other */

    OcExpertTierStats st;
    const uint32_t two[1] = {2};
    const OcTierHit ram[1] = {OC_TIER_HIT_RAM}, dev[1] = {OC_TIER_HIT_DEVICE};
    touch(t, &f, 0, two, 1, ram);      /* 3 hits against 2: below the margin */
    touch(t, &f, 0, two, 1, ram);      /* 4 */
    oc_expert_tier_stats(t, &st);
    cr_assert_eq(st.promotions, 0);
    touch(t, &f, 0, two, 1, ram);      /* 5 >= 2 + 3: swaps with expert 0 */
    oc_expert_tier_stats(t, &st);
    cr_assert_eq(st.promotions, 1);
    touch(t, &f, 0, two, 1, dev);

    const uint32_t zero[1] = {0}, one[1] = {1};
    touch(t, &f, 0, zero, 1, ram);     /* the victim moved to RAM, intact */
    touch(t, &f, 0, one, 1, dev);
    oc_expert_tier_stats(t, &st);
    cr_assert_eq(st.disk_reads, 6);

    oc_expert_tier_free(t);
    fixture_free(&f);
}

Test(expert_tier, preload_is_zero_disk)
{
    Fixture f;
    fixture_make(&f);
    OcExpertTierConfig cfg;
    oc_expert_tier_config_init(&cfg);
    cfg.io_threads = 3;
    cfg.n_devices = 2;
    cfg.device_bytes[0] = 3 * ROW_BYTES;
    cfg.device_bytes[1] = 3 * ROW_BYTES;
    cfg.ram_bytes = 100 * ROW_BYTES;
    cfg.lock_ram = true;
    OcExpertTier *t = store_make(&f, &cfg);
    cr_assert_eq(oc_expert_tier_device_slots(t, 0), 3);
    cr_assert_eq(oc_expert_tier_device_slots(t, 1), 3);
    cr_assert_eq(oc_expert_tier_ram_slots(t), 6);
    cr_assert(oc_expert_tier_all_in_memory(t));
    cr_assert_eq(oc_expert_tier_preload(t), OC_OK);

    uint32_t all[N_EXPERTS];
    for (uint32_t e = 0; e < N_EXPERTS; ++e) all[e] = N_EXPERTS - 1 - e;
    for (unsigned l = 0; l < N_LAYERS; ++l) touch(t, &f, l, all, N_EXPERTS, NULL);
    OcExpertTierStats st;
    oc_expert_tier_stats(t, &st);
    cr_assert_eq(st.disk_reads, 0);
    cr_assert_eq(st.device_hits, 2 * 6);
    cr_assert_eq(st.ram_hits, 2 * 6);

    oc_expert_tier_free(t);
    fixture_free(&f);
}

Test(expert_tier, prefill_lookup_leaves_cache_alone)
{
    Fixture f;
    fixture_make(&f);
    OcExpertTierConfig cfg;
    oc_expert_tier_config_init(&cfg);
    cfg.io_threads = 2;
    cfg.staging_slots = 4;
    cfg.ram_bytes = 4 * ROW_BYTES;
    OcExpertTier *t = store_make(&f, &cfg);
    cr_assert_eq(oc_expert_tier_wave(t), 4);

    OcTierRef refs[4];
    for (uint32_t base = 0; base < N_EXPERTS; base += 4) {
        const uint32_t wave[4] = {base, base + 1, base + 2, base + 3};
        cr_assert_eq(oc_expert_tier_acquire(t, 1, wave, 4, false, refs), OC_OK);
        for (unsigned i = 0; i < 4; ++i) check_slot(t, &f, 0, wave[i], refs[i].host);
        oc_expert_tier_release(t, 1, refs, 4);
    }
    OcExpertTierStats st;
    oc_expert_tier_stats(t, &st);
    cr_assert_eq(st.disk_reads, N_EXPERTS);
    cr_assert_eq(st.admissions + st.rejected, 0);

    oc_expert_tier_free(t);
    fixture_free(&f);
}

/* A device whose memory the host cannot address directly. */
typedef struct FakeDev { unsigned uploads, downloads, allocs, frees; } FakeDev;
static void *fake_alloc(void *ctx, uint32_t d, size_t n)
{
    (void)d; ((FakeDev *)ctx)->allocs++; return malloc(n);
}
static void fake_release(void *ctx, uint32_t d, void *p)
{
    (void)d; ((FakeDev *)ctx)->frees++; free(p);
}
static OcError fake_upload(void *ctx, uint32_t d, void *pool, size_t off,
                           const uint8_t *host, size_t n)
{
    (void)d; ((FakeDev *)ctx)->uploads++; memcpy((uint8_t *)pool + off, host, n); return OC_OK;
}
static OcError fake_download(void *ctx, uint32_t d, void *pool, size_t off,
                             uint8_t *host, size_t n)
{
    (void)d; ((FakeDev *)ctx)->downloads++; memcpy(host, (uint8_t *)pool + off, n); return OC_OK;
}

Test(expert_tier, opaque_device_pools)
{
    Fixture f;
    fixture_make(&f);
    FakeDev fake = {0};
    OcTierDeviceOps ops = {.ctx = &fake, .host_addressable = false, .alloc = fake_alloc,
                           .release = fake_release, .upload = fake_upload,
                           .download = fake_download};
    OcExpertTierConfig cfg;
    oc_expert_tier_config_init(&cfg);
    cfg.io_threads = 2;
    cfg.staging_slots = 2;
    cfg.n_devices = 1;
    cfg.device_bytes[0] = 5 * ROW_BYTES;
    cfg.ram_bytes = 2 * ROW_BYTES;
    cfg.age_period = 0;
    cfg.ops = &ops;
    OcExpertTier *t = store_make(&f, &cfg);
    cr_assert_eq(fake.allocs, N_LAYERS);
    cr_assert_eq(oc_expert_tier_preload(t), OC_OK);   /* 5 device + 2 RAM per layer */
    cr_assert_eq(fake.uploads, 5 * N_LAYERS);

    OcTierRef refs[2];
    const uint32_t pair[2] = {1, 5};
    cr_assert_eq(oc_expert_tier_acquire(t, 1, pair, 2, true, refs), OC_OK);
    cr_assert_eq(refs[0].hit, OC_TIER_HIT_DEVICE);
    cr_assert_null(refs[0].host);
    cr_assert_eq(refs[0].device, 0);
    check_slot(t, &f, 0, 1, (const uint8_t *)refs[0].device_pool + refs[0].device_offset);
    cr_assert_eq(refs[1].hit, OC_TIER_HIT_RAM);
    check_slot(t, &f, 0, 5, refs[1].host);
    oc_expert_tier_release(t, 1, refs, 2);

    /* Promote expert 5 past the margin: one download and one upload. */
    const uint32_t five[1] = {5};
    for (int i = 0; i < 3; ++i) {
        cr_assert_eq(oc_expert_tier_acquire(t, 1, five, 1, true, refs), OC_OK);
        oc_expert_tier_release(t, 1, refs, 1);
    }
    OcExpertTierStats st;
    oc_expert_tier_stats(t, &st);
    cr_assert_eq(st.promotions, 1);
    cr_assert_eq(fake.downloads, 1);
    cr_assert_eq(oc_expert_tier_acquire(t, 1, five, 1, true, refs), OC_OK);
    cr_assert_eq(refs[0].hit, OC_TIER_HIT_DEVICE);
    check_slot(t, &f, 0, 5, (const uint8_t *)refs[0].device_pool + refs[0].device_offset);
    oc_expert_tier_release(t, 1, refs, 1);

    oc_expert_tier_free(t);
    cr_assert_eq(fake.frees, N_LAYERS);
    fixture_free(&f);
}

Test(expert_tier, rejects_bad_input)
{
    Fixture f;
    fixture_make(&f);
    OcExpertTierConfig cfg;
    oc_expert_tier_config_init(&cfg);
    cfg.io_threads = 1;
    cfg.staging_slots = 2;
    OcExpertTier *t = NULL;
    cr_assert_neq(oc_expert_tier_new(&cfg, NULL), OC_OK);
    cr_assert_eq(oc_expert_tier_new(&cfg, &t), OC_OK);
    cr_assert_neq(oc_expert_tier_finalize(t), OC_OK, "no layers");
    cr_assert_eq(oc_expert_tier_add_layer(t, 1, "/nonexistent/oc_tier", N_EXPERTS, N_PARTS,
                                          f.locs[0]), OC_ERR_IO);
    cr_assert_neq(oc_expert_tier_add_layer(t, 1, f.path[0], N_EXPERTS, OC_TIER_MAX_PARTS + 1,
                                           f.locs[0]), OC_OK);
    OcTierPartLoc ragged[N_EXPERTS * N_PARTS];
    memcpy(ragged, f.locs[0], sizeof(ragged));
    ragged[N_PARTS + 1].nbytes++;
    cr_assert_eq(oc_expert_tier_add_layer(t, 1, f.path[0], N_EXPERTS, N_PARTS, ragged),
                 OC_ERR_FORMAT);
    cr_assert_eq(oc_expert_tier_add_layer(t, 1, f.path[0], N_EXPERTS, N_PARTS, f.locs[0]), OC_OK);
    cr_assert_neq(oc_expert_tier_add_layer(t, 1, f.path[0], N_EXPERTS, N_PARTS, f.locs[0]),
                  OC_OK, "duplicate layer");

    OcTierRef refs[4];
    const uint32_t ok[2] = {0, 1}, dup[2] = {3, 3}, range[1] = {N_EXPERTS}, many[3] = {0, 1, 2};
    cr_assert_neq(oc_expert_tier_acquire(t, 1, ok, 2, true, refs), OC_OK, "not finalized");
    cr_assert_eq(oc_expert_tier_finalize(t), OC_OK);
    cr_assert_neq(oc_expert_tier_finalize(t), OC_OK, "twice");
    cr_assert_neq(oc_expert_tier_acquire(t, 9, ok, 2, true, refs), OC_OK, "unknown layer");
    cr_assert_neq(oc_expert_tier_acquire(t, 1, dup, 2, true, refs), OC_OK);
    cr_assert_neq(oc_expert_tier_acquire(t, 1, range, 1, true, refs), OC_OK);
    cr_assert_neq(oc_expert_tier_acquire(t, 1, many, 3, true, refs), OC_OK, "over the wave");
    cr_assert_eq(oc_expert_tier_acquire(t, 1, ok, 2, true, refs), OC_OK);
    oc_expert_tier_release(t, 1, refs, 2);
    oc_expert_tier_free(t);
    oc_expert_tier_free(NULL);

    /* A part that runs past the end of the file is an I/O error. */
    cr_assert_eq(oc_expert_tier_new(&cfg, &t), OC_OK);
    OcTierPartLoc past[N_EXPERTS * N_PARTS];
    memcpy(past, f.locs[0], sizeof(past));
    past[0].offset = f.blob_len - 10;
    cr_assert_eq(oc_expert_tier_add_layer(t, 1, f.path[0], N_EXPERTS, N_PARTS, past), OC_OK);
    cr_assert_eq(oc_expert_tier_finalize(t), OC_OK);
    const uint32_t zero[1] = {0};
    cr_assert_eq(oc_expert_tier_acquire(t, 1, zero, 1, true, refs), OC_ERR_IO);
    cr_assert_eq(oc_expert_tier_acquire(t, 1, ok + 1, 1, true, refs), OC_OK);
    oc_expert_tier_release(t, 1, refs, 1);
    oc_expert_tier_free(t);
    fixture_free(&f);
}
