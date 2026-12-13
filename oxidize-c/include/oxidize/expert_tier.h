/*
 * expert_tier.h — tiered routed-expert cache for very large sparse MoE.
 *
 * A model whose routed experts exceed device memory and host RAM keeps
 * them on disk and caches the hot ones:
 *
 *   tier 1  device pools   one per accelerator (host memory on CPU builds)
 *   tier 2  RAM pool       exclusive victim cache: an expert lives in
 *                          tier 1 or tier 2, never both
 *   tier 3  storage        chunked pread on worker threads straight into
 *                          the destination buffer, page cache dropped
 *                          behind the read
 *
 * Each expert is one flat slot: its tensors ("parts") packed back to back
 * at 64-byte alignment, so a tier move is one copy.
 *
 * Policy. Every lookup bumps a per-expert hit count. A RAM hit is promoted
 * to a device by swapping with the least-hit of the first few LRU device
 * slots, and only when it leads that victim by promote_margin hits. A disk
 * miss is admitted to RAM under the same guard with admit_margin, so a
 * cold expert streams through a staging slot without displacing a hot one
 * (block verification touches several times top-k experts per layer and
 * would otherwise thrash a plain LRU). Experts of the current call are
 * never victims. Hit counts halve every age_period lookups per layer.
 *
 * When the device and RAM budgets together cover every expert the store
 * is zero-disk after oc_expert_tier_preload().
 *
 * One call at a time per store: acquire, compute, release.
 */
#ifndef OXIDIZE_EXPERT_TIER_H
#define OXIDIZE_EXPERT_TIER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "oxidize/error.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OC_TIER_MAX_PARTS    8u
#define OC_TIER_MAX_DEVICES  8u
#define OC_TIER_NO_DEVICE    UINT32_MAX

/* Device memory hooks. NULL ops (or NULL alloc) keeps tier 1 in host
 * memory. A device whose pools are not host-addressable hands out refs
 * with host == NULL for tier-1 hits. */
typedef struct OcTierDeviceOps {
    void   *ctx;
    bool    host_addressable;
    void *(*alloc)(void *ctx, uint32_t device, size_t bytes);
    void  (*release)(void *ctx, uint32_t device, void *pool);
    OcError (*upload)(void *ctx, uint32_t device, void *pool, size_t offset,
                      const uint8_t *host, size_t bytes);
    OcError (*download)(void *ctx, uint32_t device, void *pool, size_t offset,
                        uint8_t *host, size_t bytes);
} OcTierDeviceOps;

typedef struct OcExpertTierConfig {
    uint32_t n_devices;                          /* 0 = no tier 1            */
    uint64_t device_bytes[OC_TIER_MAX_DEVICES];  /* expert budget per device */
    uint64_t ram_bytes;                          /* tier-2 budget            */
    uint32_t io_threads;                         /* 0 = 16                   */
    uint64_t read_chunk_bytes;                   /* 0 = 8 MiB                */
    uint32_t staging_slots;                      /* 0 = 16; most experts per acquire */
    uint32_t promote_margin;                     /* RAM -> device lead, default 3 */
    uint32_t admit_margin;                       /* disk -> RAM lead, default 1  */
    uint32_t victim_scan;                        /* LRU slots examined, default 6 */
    uint32_t age_period;                         /* lookups per layer between halvings, 0 = never */
    bool     drop_page_cache;                    /* POSIX_FADV_DONTNEED behind reads */
    bool     lock_ram;                           /* mlock tier 2 (best effort)   */
    const OcTierDeviceOps *ops;
} OcExpertTierConfig;

typedef struct OcTierPartLoc {
    uint64_t offset;   /* absolute file offset */
    uint64_t nbytes;
} OcTierPartLoc;

typedef enum {
    OC_TIER_HIT_DEVICE = 0,
    OC_TIER_HIT_RAM    = 1,
    OC_TIER_HIT_DISK   = 2,
} OcTierHit;

typedef struct OcTierRef {
    uint32_t       expert;
    OcTierHit      hit;
    uint32_t       device;         /* tier-1 device, else OC_TIER_NO_DEVICE   */
    const uint8_t *host;           /* flat slot; NULL on a non-host device    */
    void          *device_pool;    /* tier-1 hits: pool handle and offset     */
    size_t         device_offset;
    /* internal */
    uint32_t       slot_;
    uint32_t       staging_;
    bool           update_;
} OcTierRef;

typedef struct OcExpertTierStats {
    uint64_t device_hits, ram_hits, disk_reads, disk_bytes;
    uint64_t promotions, admissions, rejected;
    double   read_seconds;
} OcExpertTierStats;

typedef struct OcExpertTier OcExpertTier;

void oc_expert_tier_config_init(OcExpertTierConfig *cfg);

/* Default tier-2 budget: the cgroup memory limit minus `headroom` bytes, at
 * least `floor_bytes`; `fallback` when the process has no cgroup limit. */
uint64_t oc_expert_tier_default_ram(uint64_t headroom, uint64_t floor_bytes,
                                    uint64_t fallback);

/* Slots per layer for each tier. `bytes_per_slot_all_layers` is the cost of
 * caching one more expert in every layer. Devices fill in order and the
 * total never exceeds n_experts; RAM takes what is left. */
void oc_expert_tier_plan(uint64_t bytes_per_slot_all_layers, uint32_t n_experts,
                         const uint64_t *device_bytes, uint32_t n_devices,
                         uint64_t ram_bytes, uint32_t *device_slots,
                         uint32_t *ram_slots, bool *all_in_memory);

OcError oc_expert_tier_new(const OcExpertTierConfig *cfg, OcExpertTier **out);
void    oc_expert_tier_free(OcExpertTier *t);

/* Register one MoE layer. parts holds n_experts * n_parts locations,
 * expert-major; part p must be the same size for every expert. The file
 * stays open until oc_expert_tier_free. */
OcError oc_expert_tier_add_layer(OcExpertTier *t, uint32_t layer, const char *path,
                                 uint32_t n_experts, uint32_t n_parts,
                                 const OcTierPartLoc *parts);

/* Size the pools from the registered layers. Call once, after the last
 * add_layer. */
OcError oc_expert_tier_finalize(OcExpertTier *t);

/* Fill tier 1 then tier 2 with experts 0.. of every layer. */
OcError oc_expert_tier_preload(OcExpertTier *t);

/* Offset and size of part p inside a flat slot of `layer`. */
OcError oc_expert_tier_part(const OcExpertTier *t, uint32_t layer, uint32_t part,
                            size_t *offset, size_t *nbytes);

/* Most experts one acquire accepts. */
uint32_t oc_expert_tier_wave(const OcExpertTier *t);

/* Make n distinct experts of `layer` readable. With update_cache false the
 * lookup leaves hit counts, LRU order and residency untouched (prefill over
 * every expert). Every acquire is paired with one release of the same
 * refs; the pointers are valid in between. */
OcError oc_expert_tier_acquire(OcExpertTier *t, uint32_t layer,
                               const uint32_t *experts, uint32_t n,
                               bool update_cache, OcTierRef *refs);
void    oc_expert_tier_release(OcExpertTier *t, uint32_t layer,
                               OcTierRef *refs, uint32_t n);

void     oc_expert_tier_stats(const OcExpertTier *t, OcExpertTierStats *out);
uint32_t oc_expert_tier_device_slots(const OcExpertTier *t, uint32_t device);
uint32_t oc_expert_tier_ram_slots(const OcExpertTier *t);
bool     oc_expert_tier_all_in_memory(const OcExpertTier *t);

#ifdef __cplusplus
}
#endif

#endif /* OXIDIZE_EXPERT_TIER_H */
