#ifndef OC_APEX_ROUTING_H
#define OC_APEX_ROUTING_H
#include "ops.h"
#include <float.h>
#include <math.h>

static inline float apex_sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

/* Treat the connection matrix as source-major. Normalize columns after
 * the initial row softmax and after every subsequent row normalization. */
static inline void apex_balance(float c[4][4])
{
    for (int i = 0; i < 4; i++) {
        float peak = c[i][0], sum = 0;
        for (int j = 1; j < 4; j++)
            peak = fmaxf(peak, c[i][j]);
        for (int j = 0; j < 4; j++)
            sum += (c[i][j] = expf(c[i][j] - peak));
        for (int j = 0; j < 4; j++)
            c[i][j] = c[i][j] / sum + 1e-6f;
    }
    for (int step = 0; step < 39; step++) {
        for (int i = 0; i < 4; i++) {
            float sum = 1e-6f;
            if (step % 2) {
                for (int j = 0; j < 4; j++)
                    sum += c[i][j];
                for (int j = 0; j < 4; j++)
                    c[i][j] /= sum;
            } else {
                for (int j = 0; j < 4; j++)
                    sum += c[j][i];
                for (int j = 0; j < 4; j++)
                    c[j][i] /= sum;
            }
        }
    }
}

/* Each completed four-token pool competes for one of 512 places.
 * The incomplete tail is always visible, outside the selection budget. */
static inline int apex_select_keys(const float *score, int *selected, int count)
{
    int groups = count / POOL, n = 0;
    if (groups <= WINDOW / POOL) {
        for (int j = 0; j < count; j++)
            selected[n++] = j;
        return n;
    }
    int heap[WINDOW / POOL];
    for (int j = 0; j < groups; j++) {
        if (j < WINDOW / POOL) {
            int p = j;
            while (p && score[heap[(p - 1) / 2]] > score[j]) {
                heap[p] = heap[(p - 1) / 2];
                p = (p - 1) / 2;
            }
            heap[p] = j;
        } else if (score[j] > score[heap[0]]) {
            int p = 0;
            while (2 * p + 1 < WINDOW / POOL) {
                int c = 2 * p + 1;
                if (c + 1 < WINDOW / POOL && score[heap[c + 1]] < score[heap[c]]) c++;
                if (score[heap[c]] >= score[j]) break;
                heap[p] = heap[c];
                p = c;
            }
            heap[p] = j;
        }
    }
    for (int j = 0; j < WINDOW / POOL; j++)
        for (int r = 0; r < POOL; r++)
            selected[n++] = heap[j] * POOL + r;
    for (int j = groups * POOL; j < count; j++)
        selected[n++] = j;
    return n;
}

static inline void apex_route(const float *logits, const float *bias, int *ids, float *weights)
{
    float best[ACTIVE];
    for (int j = 0; j < ACTIVE; j++)
        best[j] = -FLT_MAX;
    for (int e = 0; e < EXPERTS; e++) {
        float p = apex_sigmoid(logits[e]), score = p + bias[e];
        if (score <= best[ACTIVE - 1]) continue;
        int j = ACTIVE - 1;
        while (j && score > best[j - 1]) {
            best[j] = best[j - 1];
            ids[j] = ids[j - 1];
            weights[j] = weights[j - 1];
            j--;
        }
        best[j] = score;
        ids[j] = e;
        weights[j] = p;
    }
    float sum = 1e-20f;
    for (int j = 0; j < ACTIVE; j++)
        sum += weights[j];
    for (int j = 0; j < ACTIVE; j++)
        weights[j] *= 2.5f / sum;
}

#endif
