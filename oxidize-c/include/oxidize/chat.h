/*
 * chat.h — chat template formatting for OpenAI-compatible server.
 *
 * Renders OpenAI-style message arrays (role + content) into model-specific
 * prompt strings. Supports ChatML (Qwen/Mistral), Llama-3, Llama-2, Gemma,
 * K2-Horizon, and Muse Glimmer formats. Auto-detected from architecture or
 * specified via CLI.
 */
#ifndef OXIDIZE_CHAT_H
#define OXIDIZE_CHAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    OC_CHAT_TEMPLATE_AUTO = 0,   /* detect from model arch               */
    OC_CHAT_CHATML,              /* Qwen/Mistral: <|im_start|>role\n...   */
    OC_CHAT_LLAMA3,              /* Llama-3: <|start_header_id|>role...    */
    OC_CHAT_LLAMA2,              /* Llama-2: [INST] ... [/INST]           */
    OC_CHAT_GEMMA,               /* Gemma: <start_of_turn>role\n...        */
    OC_CHAT_PLAIN,               /* Plain text concatenation              */
    OC_CHAT_K2,                  /* K2-Horizon: <|ifm|im_start|>role\n...  */
    OC_CHAT_MUSE,                /* Muse Glimmer: <|start|>role<|message|> */
} OcChatTemplate;

/* Render a single message into the template buffer.
 *
 *   template  : chat template type
 *   role      : "system", "user", "assistant"
 *   content   : message text
 *   out       : output buffer (caller-allocated)
 *   out_cap   : capacity of out
 *   is_first  : true if this is the first message
 *   is_last   : true if this is the last message (adds generation prompt)
 *
 * Returns the number of bytes written (excluding NUL). Returns 0 on error
 * or truncation. Returns OC_CHAT_RENDER_SKIP when the template drops the
 * message (K2 roles other than system/user/assistant/tool) and there is
 * nothing to append; that is not an error.
 *
 * OC_CHAT_MUSE renders one turn (`<|start|>role<|message|>content<|eot|>`,
 * escaped so caller text cannot tokenize as structure) and never the
 * generation prompt: its system preamble depends on the whole
 * conversation, so callers that need one use oc_chat_render_messages. It
 * skips roles the Muse template drops (`OC_CHAT_RENDER_SKIP`). */
#define OC_CHAT_RENDER_SKIP ((size_t)-1)
size_t oc_chat_render_message(OcChatTemplate template,
                              const char *role, const char *content,
                              char *out, size_t out_cap,
                              bool is_first, bool is_last);

/* Render an array of messages into a single prompt string.
 *
 *   template : chat template type
 *   roles    : array of role strings (e.g. "system", "user", "assistant")
 *   contents : array of content strings
 *   n_msgs   : number of messages
 *   out      : output buffer
 *   out_cap  : capacity
 *
 * Returns bytes written (excluding NUL). OC_CHAT_MUSE also renders the
 * system preamble first (identity, knowledge cutoff, current date,
 * instructions from a leading system/developer message, reasoning
 * strength, valid recipients) and appends the generation prompt
 * (`<|start|>assistant`) after the last message; it is BOS-free, so encode
 * with OC_TOK_ADD_BOS. */
size_t oc_chat_render_messages(OcChatTemplate template,
                               const char * const *roles,
                               const char * const *contents,
                               size_t n_msgs,
                               char *out, size_t out_cap);

/* Auto-detect chat template from architecture string. */
OcChatTemplate oc_chat_detect(const char *arch_str);

/* Prefer tokenizer.chat_template contents when present, then filename, then arch. */
OcChatTemplate oc_chat_detect_named(const char *arch_str, const char *name);
OcChatTemplate oc_chat_detect_full(const char *arch_str, const char *name,
                                    const char *chat_template);

#ifdef __cplusplus
}
#endif

#endif /* OXIDIZE_CHAT_H */
