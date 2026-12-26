#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace muse_tree {

constexpr unsigned width = 16;  // selector vocabulary per draft position
constexpr unsigned depth = 16;  // includes the anchor

/* The draft is non-autoregressive. A candidate's transition score depends
 * on the preceding token ID, not on how we got there. Compute it once. */
struct Lattice {
    int32_t token[depth - 1][width];
    float score[depth - 1][width][width];
};

struct Path {
    uint8_t row[depth];
};

struct Layout {
    int64_t pos[depth];
    Path path[depth];
};

/* Expand the highest joint probability next. Parents precede their children,
 * so a selected path can be compacted in place in increasing depth order. */
struct Tree {
    Layout layout = {};
    uint8_t parent[depth];
    unsigned size;

    void build(const Lattice &draft, int64_t base, unsigned steps, uint32_t *tokens)
    {
        struct Frontier {
            float prob[width];
            unsigned best;

            void select() {
                best = 0;
                for (unsigned i = 1; i < width; ++i)
                    if (prob[i] > prob[best]) best = i;
            }
        } edges[depth];
        float weight[depth];
        unsigned rank[depth];
        layout.pos[0] = base;
        rank[0] = 0;
        weight[0] = 1;
        for (size = 1; size < steps; ++size) {
            const unsigned last = size - 1;
            const unsigned level = (unsigned)(layout.pos[last] - base);
            Frontier &edge = edges[last];
            const float *scores = draft.score[level][rank[last]];
            float peak = scores[0];
            for (unsigned j = 1; j < width; ++j)
                if (scores[j] > peak) peak = scores[j];
            float sum = 0;
            for (unsigned j = 0; j < width; ++j) {
                /* Smooth the proposal distribution only. Overconfident
                 * draft scores otherwise starve early alternate branches. */
                edge.prob[j] = expf((scores[j] - peak) * (1.0f / 1.35f));
                sum += edge.prob[j];
            }
            const float scale = weight[last] / sum;
            for (float &p : edge.prob) p *= scale;
            edge.select();
            unsigned from = 0;
            float best = 0;
            for (unsigned j = 0; j < size; ++j) {
                const float p = edges[j].prob[edges[j].best];
                if (p > best) { best = p; from = j; }
            }
            if (best == 0) break;
            const unsigned choice = edges[from].best;
            edges[from].prob[choice] = 0;
            edges[from].select();
            weight[size] = best;
            rank[size] = choice;
            parent[size] = (uint8_t)from;
            layout.pos[size] = layout.pos[from] + 1;
            const unsigned d = (unsigned)(layout.pos[size] - base);
            layout.path[size] = layout.path[from];
            layout.path[size].row[d] = (uint8_t)size;
            tokens[size] = draft.token[d - 1][choice];
        }
    }

    /* Return target choices only. The last choice is the correction or bonus
     * and becomes the anchor next round; its KV has not yet been computed. */
    unsigned follow(const uint32_t *tokens, uint32_t *predictions, Path *path) const
    {
        unsigned row = 0, count = 0;
        for (;;) {
            const uint32_t next = predictions[row];
            predictions[count++] = next;
            unsigned child = row + 1;
            while (child < size && (parent[child] != row || tokens[child] != next)) ++child;
            if (child == size) {
                *path = layout.path[row];
                return count;
            }
            row = child;
        }
    }
};

} // namespace muse_tree
