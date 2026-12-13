#ifndef OC_APEX_HF_H
#define OC_APEX_HF_H
#include "ops.h"
#include "oxidize/tokenizer.h"

typedef struct ApexHf ApexHf;
OcError apex_hf_open(const char *dir, bool inspect, ApexHf **out);
void apex_hf_close(ApexHf *hf);
bool apex_hf_bind(ApexHf *hf, Matrix *v, int layer, const char *role, int type, int cols, int rows,
                  int groups);
OcError apex_tokenizer(const char *dir, OcTokenizer *tok);
#endif
