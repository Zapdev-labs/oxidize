#ifndef OC_APEX_GLM_H
#define OC_APEX_GLM_H

#include "oxidize/gguf.h"
#include "hf.h"

typedef struct OcGlm OcGlm;
typedef struct {
    double prefill_sec, decode_sec;
    uint64_t hits, misses;
    size_t generated;
    bool stopped;
} OcGlmStats;

typedef bool (*OcGlmEmit)(uint32_t id, void *user);
OcError oc_glm_open(const OcGgufMmappedFile *map, ApexHf *hf, uint32_t ctx, bool inspect,
                    OcGlm **out);
void oc_glm_close(OcGlm *model);
OcError oc_glm_generate(OcGlm *model, const uint32_t *ids, size_t count, uint32_t limit,
                        float temperature, OcGlmEmit emit, void *user, OcGlmStats *stats);
int oc_glm_main(int argc, char **argv);
#endif
