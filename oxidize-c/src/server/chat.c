/*
 * chat.c — chat template formatting.
 *
 * Renders OpenAI-style messages into model-specific prompt strings.
 */
#define _POSIX_C_SOURCE 200809L
#include "oxidize/chat.h"

#include "oxidize/tokenizer.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Append a fixed-length slice. On truncation nothing more is written and the
 * buffer stays NUL-terminated where it was. */
static bool append_mem(char *out, size_t *pos, size_t cap, const char *s,
                       size_t len)
{
    if (*pos + len + 1 > cap) return false; /* truncation */
    if (len > 0) memcpy(out + *pos, s, len);
    *pos += len;
    out[*pos] = '\0';
    return true;
}

static bool append_str(char *out, size_t *pos, size_t cap, const char *s)
{
    return append_mem(out, pos, cap, s, strlen(s));
}

static bool append_fmt(char *out, size_t *pos, size_t cap, const char *fmt, ...)
{
    if (*pos + 1 > cap) return false;
    va_list args;
    va_start(args, fmt);
    int n = vsnprintf(out + *pos, cap - *pos, fmt, args);
    va_end(args);
    if (n < 0 || (size_t)n >= cap - *pos) return false;
    *pos += (size_t)n;
    return true;
}

OcChatTemplate oc_chat_detect(const char *arch_str)
{
    if (!arch_str) return OC_CHAT_CHATML;
    if (strcmp(arch_str, "k2-horizon") == 0 ||
        strcmp(arch_str, "k2_horizon") == 0)
        return OC_CHAT_K2;
    if (strcmp(arch_str, "muse-glimmer") == 0 ||
        strcmp(arch_str, "muse_glimmer") == 0)
        return OC_CHAT_MUSE;
    if (strncmp(arch_str, "gemma", 5) == 0) return OC_CHAT_GEMMA;
    if (strncmp(arch_str, "llama", 5) == 0) {
        return OC_CHAT_LLAMA3;
    }
    /* Qwen, Mistral, others → ChatML. */
    return OC_CHAT_CHATML;
}

static int ascii_ieq(char a, char b)
{
    if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
    if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
    return a == b;
}

static int ascii_istrstr(const char *hay, const char *needle)
{
    if (!hay || !needle || !*needle) return 0;
    for (const char *h = hay; *h; h++) {
        const char *a = h, *b = needle;
        while (*a && *b && ascii_ieq(*a, *b)) { a++; b++; }
        if (*b == '\0') return 1;
    }
    return 0;
}

/* ─── Muse-Glimmer (Auren) ────────────────────────────────────────────────
 *
 * Mirrors /tmp/mg_template.jinja for the text-only subset this interface can
 * express (no tools, no response_format, no media, default reasoning effort
 * xhigh). The template renders a BOS first; callers encode with
 * OC_TOK_ADD_BOS instead, so the rendered prompt is BOS-free.
 *
 *   <|start|>system<|message|>{identity}
 *
 *   {knowledge cutoff, current date, instructions, reasoning strength,
 *   valid recipients}<|eot|>
 *   <|start|>{role}<|message|>{content}<|eot|>          (system/developer/user)
 *   <|start|>assistant to=user<|message|>{content}<|eot|>   (assistant)
 *   <|start|>tool<|message|><tool_output name="tool">
 *   {content}
 *   </tool_output><|eot|>                              (tool)
 *   <|start|>assistant                                  (generation prompt)
 */

static const char MUSE_IDENTITY[] =
    "You are an open source large language model trained by Meta "
    "Superintelligence Labs";
static const char MUSE_CUTOFF[] = "Knowledge cutoff: 2026-02-28.";
static const char MUSE_REASONING[] = "Reasoning strength: 512.";

enum { MUSE_TURN_OK = 0, MUSE_TURN_SKIP = 1, MUSE_TURN_TRUNC = 2 };

static bool muse_is_instruction_role(const char *role)
{
    return role && (strcmp(role, "system") == 0 ||
                    strcmp(role, "developer") == 0);
}

/* Append text as the template's esc() (and, for the system instructions,
 * its reasoning-effort renames) would: "<|" and the media placeholders are
 * neutralised so caller text cannot tokenize as structure. Runs are copied
 * whole; only the replaced spans are rewritten. */
static bool muse_append_text(char *out, size_t *pos, size_t cap,
                             const char *s, bool rename_reasoning)
{
    static const char *const k_from[] = {
        "Reasoning effort", "Reasoning Effort",
        "reasoning effort", "REASONING EFFORT",
    };
    static const char *const k_to[] = {
        "Reasoning strength", "Reasoning Strength",
        "reasoning strength", "REASONING STRENGTH",
    };
    size_t start = 0;
    size_t i = 0;
    while (s[i]) {
        size_t skip = 0;
        const char *repl = NULL;
        if (s[i] == '<') {
            if (strncmp(s + i, "<|", 2) == 0) { skip = 2; repl = "< |"; }
            else if (strncmp(s + i, "<image>", 7) == 0) { skip = 7; repl = "< image>"; }
            else if (strncmp(s + i, "<video>", 7) == 0) { skip = 7; repl = "< video>"; }
        }
        if (repl == NULL && rename_reasoning) {
            for (size_t k = 0; k < sizeof(k_from) / sizeof(k_from[0]); k++) {
                size_t len = strlen(k_from[k]);
                if (strncmp(s + i, k_from[k], len) == 0) {
                    skip = len;
                    repl = k_to[k];
                    break;
                }
            }
        }
        if (repl == NULL) { i++; continue; }
        if (!append_mem(out, pos, cap, s + start, i - start)) return false;
        if (!append_str(out, pos, cap, repl)) return false;
        i += skip;
        start = i;
    }
    return append_mem(out, pos, cap, s + start, i - start);
}

/* Local calendar date, as the template's strftime_now('%Y-%m-%d') default. */
static void muse_current_date(char out[11])
{
    out[0] = '\0';
    time_t now = time(NULL);
    struct tm tm;
    if (now == (time_t)-1 || localtime_r(&now, &tm) == NULL) return;
    if (strftime(out, 11, "%Y-%m-%d", &tm) == 0) out[0] = '\0';
}

/* One Muse turn. The end token is always <|eot|>: <|eom|> only appears on
 * tool-call turns, which the role/content interface cannot express. */
static int muse_append_turn(char *out, size_t *pos, size_t cap,
                            const char *role, const char *content)
{
    if (muse_is_instruction_role(role) || strcmp(role, "user") == 0) {
        if (!append_fmt(out, pos, cap, "<|start|>%s<|message|>", role))
            return MUSE_TURN_TRUNC;
        if (!muse_append_text(out, pos, cap, content, false))
            return MUSE_TURN_TRUNC;
        if (!append_str(out, pos, cap, "<|eot|>")) return MUSE_TURN_TRUNC;
        return MUSE_TURN_OK;
    }
    if (strcmp(role, "assistant") == 0) {
        /* No reasoning_content/tool_calls in this interface: the answer is
         * a final turn addressed to the user. */
        if (!append_str(out, pos, cap,
                        "<|start|>assistant to=user<|message|>") ||
            !muse_append_text(out, pos, cap, content, false) ||
            !append_str(out, pos, cap, "<|eot|>"))
            return MUSE_TURN_TRUNC;
        return MUSE_TURN_OK;
    }
    if (strcmp(role, "tool") == 0) {
        /* The interface carries no tool name, so the output is tagged
         * generically rather than dropped. */
        if (!append_str(out, pos, cap,
                        "<|start|>tool<|message|>"
                        "<tool_output name=\"tool\">\n") ||
            !muse_append_text(out, pos, cap, content, false) ||
            !append_str(out, pos, cap, "\n</tool_output><|eot|>"))
            return MUSE_TURN_TRUNC;
        return MUSE_TURN_OK;
    }
    return MUSE_TURN_SKIP; /* dropped, as by the Jinja template */
}

static bool muse_append_preamble(char *out, size_t *pos, size_t cap,
                                 const char *instructions)
{
    if (!append_str(out, pos, cap, "<|start|>system<|message|>") ||
        !append_str(out, pos, cap, MUSE_IDENTITY) ||
        !append_str(out, pos, cap, "\n\n") ||
        !append_str(out, pos, cap, MUSE_CUTOFF))
        return false;

    char date[11];
    muse_current_date(date);
    if (date[0] != '\0' &&
        (!append_str(out, pos, cap, "\n\nCurrent date: ") ||
         !append_str(out, pos, cap, date)))
        return false;
    if (date[0] != '\0' && !append_str(out, pos, cap, ".")) return false;

    bool has_reasoning = false;
    if (instructions && instructions[0] != '\0') {
        if (!append_str(out, pos, cap, "\n\n")) return false;
        size_t instr_start = *pos;
        if (!muse_append_text(out, pos, cap, instructions, true)) return false;
        /* The template tests the renamed instructions for an explicit
         * "reasoning strength:" and only adds the default when absent. */
        has_reasoning = ascii_istrstr(out + instr_start, "reasoning strength:");
    }
    if (!has_reasoning &&
        (!append_str(out, pos, cap, "\n\n") ||
         !append_str(out, pos, cap, MUSE_REASONING)))
        return false;

    if (!append_str(out, pos, cap,
                    "\n\nUse the appropriate recipient for each message:\n\n"
                    "- \"self\": private reasoning and tool planning.\n"
                    "- \"commentary\": user-visible intermediate updates while "
                    "the assistant will continue working, including messages "
                    "sent to the user before or between tool calls.\n"
                    "- \"user\": messages that end the assistant turn, such as "
                    "a completed response or clarification question that waits "
                    "for the user's reply; do not use for pre-tool updates or "
                    "partial responses.\n"
                    "\n# Valid recipients: \"self\", \"commentary\", \"user\".") ||
        !append_str(out, pos, cap, "<|eot|>"))
        return false;
    return true;
}

static size_t muse_render_messages(const char * const *roles,
                                   const char * const *contents,
                                   size_t n_msgs, char *out, size_t out_cap)
{
    size_t pos = 0;
    size_t first = 0;
    const char *instructions = NULL;
    /* A leading system/developer message is the preamble's instructions,
     * not a turn (later ones render normally). */
    if (n_msgs > 0 && roles[0] != NULL && contents[0] != NULL &&
        muse_is_instruction_role(roles[0])) {
        instructions = contents[0];
        first = 1;
    }
    if (!muse_append_preamble(out, &pos, out_cap, instructions)) return 0;
    for (size_t i = first; i < n_msgs; i++) {
        if (roles[i] == NULL || contents[i] == NULL) return 0;
        int st = muse_append_turn(out, &pos, out_cap, roles[i], contents[i]);
        if (st == MUSE_TURN_TRUNC) return 0;
    }
    /* Generation prompt: opens the assistant turn, recipient included by
     * the model's first generated tokens. */
    if (!append_str(out, &pos, out_cap, "<|start|>assistant")) return 0;
    return pos;
}

OcChatTemplate oc_chat_detect_named(const char *arch_str, const char *name)
{
    return oc_chat_detect_full(arch_str, name, NULL);
}

OcChatTemplate oc_chat_detect_full(const char *arch_str, const char *name,
                                    const char *chat_template)
{
    if (chat_template && *chat_template) {
        /* Muse's template is identified by its own markers before any
         * other format's (it mentions none of them, but the check is
         * cheap and keeps detection order-independent). */
        if (strstr(chat_template, "<|start|>") != NULL &&
            strstr(chat_template, "<|message|>") != NULL)
            return OC_CHAT_MUSE;
        const int k2 = strstr(chat_template, "<|ifm|im_start|>") != NULL;
        const int llama2 = strstr(chat_template, "[INST]") != NULL;
        const int llama3 = strstr(chat_template, "<|start_header_id|>") != NULL;
        const int gemma = strstr(chat_template, "<start_of_turn>") != NULL;
        const int chatml = strstr(chat_template, "<|im_start|>") != NULL;
        /* K2's tool template can mention other markers. Trust the arch when
         * it is K2, and the marker alone only when no other format matches. */
        if (k2 && (oc_chat_detect(arch_str) == OC_CHAT_K2 ||
                   (!llama2 && !llama3 && !gemma && !chatml)))
            return OC_CHAT_K2;
        if (llama2) return OC_CHAT_LLAMA2;
        if (llama3) return OC_CHAT_LLAMA3;
        if (gemma) return OC_CHAT_GEMMA;
        if (chatml) return OC_CHAT_CHATML;
    }
    OcChatTemplate t = oc_chat_detect(arch_str);
    if (t != OC_CHAT_LLAMA3) return t;
    if (ascii_istrstr(name, "llama3") || ascii_istrstr(name, "llama-3"))
        return OC_CHAT_LLAMA3;
    if (ascii_istrstr(name, "llama-2") || ascii_istrstr(name, "llama2"))
        return OC_CHAT_LLAMA2;
    return t;
}

size_t oc_chat_render_message(OcChatTemplate template,
                              const char *role, const char *content,
                              char *out, size_t out_cap,
                              bool is_first, bool is_last)
{
    (void)is_first;
    if (!out || out_cap == 0 || !role || !content) return 0;
    size_t pos = 0;
    bool ok = true;
    out[0] = '\0';

    switch (template) {
    case OC_CHAT_CHATML:
        /* <|im_start|>role\ncontent<|im_end|>\n */
        ok = append_fmt(out, &pos, out_cap, "<|im_start|>%s\n%s<|im_end|>\n",
                        role, content) != 0;
        if (ok && is_last)
            ok = append_str(out, &pos, out_cap, "<|im_start|>assistant\n") != 0;
        break;

    case OC_CHAT_LLAMA3:
        /* <|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|> */
        ok = append_fmt(out, &pos, out_cap,
                        "<|start_header_id|>%s<|end_header_id|>\n\n%s<|eot_id|>",
                        role, content) != 0;
        if (ok && is_last)
            ok = append_str(out, &pos, out_cap,
                            "<|start_header_id|>assistant<|end_header_id|>\n\n") != 0;
        break;

    case OC_CHAT_LLAMA2:
        /* [INST] content [/INST] */
        if (strcmp(role, "user") == 0) {
            ok = append_fmt(out, &pos, out_cap, "[INST] %s [/INST]", content) != 0;
        } else if (strcmp(role, "system") == 0) {
            ok = append_fmt(out, &pos, out_cap, "<<SYS>>\n%s\n<</SYS>>\n\n", content) != 0;
        } else {
            ok = append_str(out, &pos, out_cap, content) != 0 || content[0] == '\0';
        }
        if (ok && is_last) ok = append_str(out, &pos, out_cap, " ") != 0;
        break;

    case OC_CHAT_GEMMA:
        /* <start_of_turn>role\ncontent<end_of_turn>\n */
        ok = append_fmt(out, &pos, out_cap, "<start_of_turn>%s\n%s<end_of_turn>\n",
                        role, content) != 0;
        if (ok && is_last)
            ok = append_str(out, &pos, out_cap, "<start_of_turn>model\n") != 0;
        break;

    case OC_CHAT_K2: {
        /* Same rendering as the tokenizer's K2 template (no newline between
         * turns; an assistant turn always carries a think block, split out
         * of the content when it embeds one). The generation prompt opens a
         * high-effort think block, as the GGUF template's default does. */
        OcChatMessage msg = { role, content };
        char *text = NULL;
        bool empty = false;
        ok = oc_tokenizer_apply_chat_template(&msg, 1, OC_TEMPLATE_K2,
                                              is_last, &text) == OC_OK &&
             text != NULL;
        if (ok && text[0] == '\0') empty = true;
        else if (ok) ok = append_str(out, &pos, out_cap, text) != 0;
        free(text);
        if (ok && empty) return OC_CHAT_RENDER_SKIP;
        break;
    }

    case OC_CHAT_MUSE: {
        /* One turn only: the system preamble (identity, date, reasoning
         * strength, valid recipients) and the generation prompt depend on
         * the whole conversation, so oc_chat_render_messages owns them.
         * The server renders message by message and appends the prompt
         * itself; the CLI renders the array. */
        int st = muse_append_turn(out, &pos, out_cap, role, content);
        if (st == MUSE_TURN_SKIP) return OC_CHAT_RENDER_SKIP;
        if (st == MUSE_TURN_TRUNC) ok = false;
        break;
    }

    case OC_CHAT_PLAIN:
        ok = append_str(out, &pos, out_cap, content) != 0 || content[0] == '\0';
        if (ok) ok = append_str(out, &pos, out_cap, "\n") != 0;
        break;

    default:
        ok = append_str(out, &pos, out_cap, content) != 0 || content[0] == '\0';
        break;
    }

    return ok ? pos : 0;
}

size_t oc_chat_render_messages(OcChatTemplate template,
                               const char * const *roles,
                               const char * const *contents,
                               size_t n_msgs,
                               char *out, size_t out_cap)
{
    if (!out || out_cap == 0) return 0;
    out[0] = '\0';
    if (n_msgs > 0 && (!roles || !contents)) return 0;
    /* Muse needs the whole conversation: the system preamble is derived
     * from it (instructions, dropped roles) and the generation prompt
     * follows the last turn. */
    if (template == OC_CHAT_MUSE)
        return muse_render_messages(roles, contents, n_msgs, out, out_cap);

    size_t total = 0;

    for (size_t i = 0; i < n_msgs; i++) {
        char msg[8192];
        size_t n = oc_chat_render_message(template, roles[i], contents[i],
                                          msg, sizeof(msg),
                                          i == 0, i + 1 == n_msgs);
        if (n == OC_CHAT_RENDER_SKIP) continue;
        if (n == 0) return 0;
        if (total + n + 1 > out_cap) return 0;
        memcpy(out + total, msg, n);
        total += n;
        out[total] = '\0';
    }

    /* Muse's generation prompt opens the assistant turn; the per-message
     * form cannot add it because it is a property of the conversation
     * end, not of the last message. */
    if (template == OC_CHAT_MUSE && n_msgs > 0) {
        static const char gen[] = "<|start|>assistant";
        if (total + sizeof(gen) > out_cap) return 0;
        memcpy(out + total, gen, sizeof(gen) - 1);
        total += sizeof(gen) - 1;
        out[total] = '\0';
    }

    return total;
}
