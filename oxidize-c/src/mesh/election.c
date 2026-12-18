/*
 * election.c — leader election protocol for distributed inference clusters.
 *
 * Raft-style leader election: nodes start as FOLLOWER, transition to
 * CANDIDATE when the election timeout expires, request votes, and become
 * LEADER once they win a majority. Leaders maintain authority via periodic
 * heartbeats.
 */
#include "oxidize/election.h"

#include <stdlib.h>
#include <string.h>

/* ─── Config helpers ────────────────────────────────────────────────── */

OcError oc_election_config_init(OcElectionConfig *cfg)
{
    if (!cfg) return OC_ERR_INVALID_ARG;
    cfg->election_timeout_ms   = OC_ELECTION_DEFAULT_TIMEOUT_MS;
    cfg->heartbeat_interval_ms = OC_ELECTION_DEFAULT_HEARTBEAT_MS;
    cfg->node_priority         = OC_ELECTION_DEFAULT_NODE_PRIORITY;
    return OC_OK;
}

/* ─── Lifecycle ─────────────────────────────────────────────────────── */

OcError oc_election_init(const OcElectionConfig *config, uint64_t self_id,
                         OcElectionState **out)
{
    if (!out) return OC_ERR_INVALID_ARG;
    *out = NULL;

    OcElectionConfig cfg;
    if (config) {
        cfg = *config;
    } else {
        oc_election_config_init(&cfg);
    }
    if (cfg.election_timeout_ms == 0) return OC_ERR_INVALID_ARG;
    if (cfg.heartbeat_interval_ms == 0) return OC_ERR_INVALID_ARG;

    OcElectionState *s = malloc(sizeof(*s));
    if (!s) return OC_ERR_OOM;
    memset(s, 0, sizeof(*s));
    s->config              = cfg;
    s->role                = OC_ELECTION_FOLLOWER;
    s->self_id             = self_id;
    s->current_term        = 0;
    s->voted_for           = 0;
    s->leader_id           = 0;
    s->n_votes_received    = 0;
    s->last_heartbeat_ms   = 0;
    s->election_timeout_ms = cfg.election_timeout_ms;

    *out = s;
    return OC_OK;
}

void oc_election_free(OcElectionState *state)
{
    if (!state) return;
    memset(state, 0, sizeof(*state));
    free(state);
}

/* ─── Periodic tick ─────────────────────────────────────────────────── */

OcError oc_election_tick(OcElectionState *state, uint64_t current_ms)
{
    if (!state) return OC_ERR_INVALID_ARG;

    /* Leaders do not time out — they send heartbeats via separate transport. */
    if (state->role == OC_ELECTION_LEADER) {
        return OC_OK;
    }

    /* Check election timeout. Guard against the initial state where
     * last_heartbeat_ms == 0: treat the first tick as a heartbeat so a
     * node doesn't immediately start an election at t=0 before it has had
     * a chance to hear from a leader. */
    if (state->last_heartbeat_ms == 0) {
        state->last_heartbeat_ms = current_ms;
        return OC_OK;
    }

    uint64_t elapsed = (current_ms >= state->last_heartbeat_ms)
                       ? (current_ms - state->last_heartbeat_ms)
                       : 0u;
    if (elapsed < state->election_timeout_ms) {
        return OC_OK;
    }

    /* Timeout expired: become candidate and start a new election. */
    state->role             = OC_ELECTION_CANDIDATE;
    state->current_term    += 1;
    state->voted_for        = state->self_id;
    state->leader_id        = 0;
    state->n_votes_received = 1; /* vote for self */
    state->last_heartbeat_ms = current_ms;
    return OC_OK;
}

/* ─── Vote RPC ──────────────────────────────────────────────────────── */

OcError oc_election_request_vote(OcElectionState *state,
                                 uint64_t candidate_id,
                                 int32_t candidate_priority, uint64_t term,
                                 bool *granted)
{
    if (!state || !granted) return OC_ERR_INVALID_ARG;
    if (candidate_id == 0) return OC_ERR_INVALID_ARG;
    *granted = false;

    /* Adopt a higher term. */
    if (term > state->current_term) {
        state->current_term = term;
        state->voted_for     = 0;
        state->role          = OC_ELECTION_FOLLOWER;
        state->leader_id     = 0;
    }

    /* Reject stale terms. */
    if (term < state->current_term) {
        return OC_OK;
    }

    /* Grant if we haven't voted yet this term, or already voted for this
     * candidate. */
    bool can_vote = (state->voted_for == 0) || (state->voted_for == candidate_id);
    if (!can_vote) {
        return OC_OK;
    }

    /* Deterministic tie-break: a candidate with higher priority wins.
     * On equal priority, the candidate with the larger id wins. A candidate
     * never beats itself. */
    if (candidate_id == state->self_id) {
        /* Can't vote for self via RPC — self-vote happens at candidacy. */
        return OC_OK;
    }

    int32_t self_pri = state->config.node_priority;
    bool wins = (candidate_priority > self_pri)
              || (candidate_priority == self_pri && candidate_id > state->self_id);
    if (!wins) {
        return OC_OK;
    }

    state->voted_for = candidate_id;
    state->last_heartbeat_ms = 0; /* refresh so caller can stamp current_ms */
    *granted = true;
    return OC_OK;
}

/* ─── Receive vote ──────────────────────────────────────────────────── */

OcError oc_election_receive_vote(OcElectionState *state,
                                uint64_t voter_id, uint64_t term,
                                bool granted)
{
    if (!state) return OC_ERR_INVALID_ARG;

    /* Ignore responses from older terms. */
    if (term < state->current_term) {
        return OC_OK;
    }

    /* Adopt a newer term (e.g. another candidate won). */
    if (term > state->current_term) {
        state->current_term = term;
        state->role          = OC_ELECTION_FOLLOWER;
        state->voted_for     = 0;
        state->leader_id     = 0;
        state->n_votes_received = 0;
        return OC_OK;
    }

    /* Only count votes while we are a candidate at this term. */
    if (state->role != OC_ELECTION_CANDIDATE) {
        return OC_OK;
    }

    if (!granted) {
        return OC_OK;
    }
    /* The self-vote is counted at candidacy; 0 is "no node". */
    if (voter_id == 0 || voter_id == state->self_id) {
        return OC_OK;
    }

    /* Count each voter once per term. */
    if (state->voters_term != state->current_term) {
        state->voters_term = state->current_term;
        state->n_voters    = 0;
    }
    for (uint32_t i = 0; i < state->n_voters; i++) {
        if (state->voters[i] == voter_id) {
            return OC_OK;
        }
    }
    if (state->n_voters >= OC_ELECTION_MAX_VOTERS) {
        return OC_OK;
    }
    state->voters[state->n_voters++] = voter_id;
    state->n_votes_received += 1;
    return OC_OK;
}

/* ─── Heartbeat ─────────────────────────────────────────────────────── */

OcError oc_election_heartbeat(OcElectionState *state,
                              uint64_t leader_id, uint64_t term)
{
    if (!state) return OC_ERR_INVALID_ARG;
    if (leader_id == 0) return OC_ERR_INVALID_ARG;

    /* Stale heartbeat from an old leader — ignore. */
    if (term < state->current_term) {
        return OC_OK;
    }

    /* Adopt the term and step down to follower. */
    if (term > state->current_term) {
        state->current_term = term;
    }
    state->role           = OC_ELECTION_FOLLOWER;
    state->leader_id      = leader_id;
    state->voted_for     = 0; /* reset for the new term */
    /* This call takes no timestamp: 0 makes the next tick restart the
     * election timer at its current_ms. */
    state->last_heartbeat_ms = 0;
    state->n_votes_received = 0;
    return OC_OK;
}

/* ─── Role transitions ──────────────────────────────────────────────── */

OcError oc_election_become_leader(OcElectionState *state)
{
    if (!state) return OC_ERR_INVALID_ARG;
    state->role             = OC_ELECTION_LEADER;
    state->leader_id        = state->self_id;
    state->n_votes_received = 0;
    /* Refresh so the new leader doesn't immediately time out. The caller
     * should stamp current_ms via the next tick. */
    state->last_heartbeat_ms = 0;
    return OC_OK;
}

/* ─── Queries ───────────────────────────────────────────────────────── */

OcElectionRole oc_election_get_role(const OcElectionState *state)
{
    if (!state) return OC_ELECTION_FOLLOWER;
    return state->role;
}

uint64_t oc_election_get_leader(const OcElectionState *state)
{
    if (!state) return 0;
    return state->leader_id;
}

uint64_t oc_election_get_term(const OcElectionState *state)
{
    if (!state) return 0;
    return state->current_term;
}
