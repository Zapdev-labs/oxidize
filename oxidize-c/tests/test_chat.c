/*
 * test_chat.c — chat template formatting tests.
 */
#include <criterion/criterion.h>

#include "oxidize/chat.h"

#include <stdint.h>
#include <string.h>

Test(chat, chatml_user_message)
{
    char out[1024];
    size_t n = oc_chat_render_message(OC_CHAT_CHATML, "user", "Hello",
                                      out, sizeof(out), true, false);
    cr_assert_gt(n, 0);
    cr_assert_str_eq(out, "<|im_start|>user\nHello<|im_end|>\n");
}

Test(chat, chatml_last_message_adds_assistant_prompt)
{
    char out[1024];
    size_t n = oc_chat_render_message(OC_CHAT_CHATML, "user", "Hi",
                                      out, sizeof(out), true, true);
    cr_assert_gt(n, 0);
    cr_assert(strstr(out, "<|im_start|>assistant\n") != NULL,
              "last message should add assistant prompt");
}

Test(chat, llama3_format)
{
    char out[1024];
    size_t n = oc_chat_render_message(OC_CHAT_LLAMA3, "user", "Hello",
                                      out, sizeof(out), true, false);
    cr_assert_gt(n, 0);
    cr_assert(strstr(out, "<|start_header_id|>user<|end_header_id|>") != NULL);
    cr_assert(strstr(out, "Hello") != NULL);
    cr_assert(strstr(out, "<|eot_id|>") != NULL);
}

Test(chat, llama2_format)
{
    char out[1024];
    size_t n = oc_chat_render_message(OC_CHAT_LLAMA2, "user", "Hello",
                                      out, sizeof(out), true, true);
    cr_assert_gt(n, 0);
    cr_assert(strstr(out, "[INST] Hello [/INST]") != NULL);
}

Test(chat, gemma_format)
{
    char out[1024];
    size_t n = oc_chat_render_message(OC_CHAT_GEMMA, "user", "Hello",
                                      out, sizeof(out), true, true);
    cr_assert_gt(n, 0);
    cr_assert(strstr(out, "<start_of_turn>user\nHello<end_of_turn>") != NULL);
    cr_assert(strstr(out, "<start_of_turn>model\n") != NULL,
              "last message should add model prompt");
}

Test(chat, render_multiple_messages)
{
    const char *roles[] = {"system", "user"};
    const char *contents[] = {"You are helpful.", "Hello"};
    char out[4096];
    size_t n = oc_chat_render_messages(OC_CHAT_CHATML, roles, contents, 2,
                                      out, sizeof(out));
    cr_assert_gt(n, 0);
    cr_assert(strstr(out, "<|im_start|>system\nYou are helpful.<|im_end|>") != NULL);
    cr_assert(strstr(out, "<|im_start|>user\nHello<|im_end|>") != NULL);
    cr_assert(strstr(out, "<|im_start|>assistant\n") != NULL);
}

Test(chat, auto_detect)
{
    cr_assert_eq(oc_chat_detect("qwen2"), OC_CHAT_CHATML);
    cr_assert_eq(oc_chat_detect("mistral"), OC_CHAT_CHATML);
    cr_assert_eq(oc_chat_detect("gemma2"), OC_CHAT_GEMMA);
    cr_assert_eq(oc_chat_detect("llama"), OC_CHAT_LLAMA3);
    cr_assert_eq(oc_chat_detect(NULL), OC_CHAT_CHATML);
    cr_assert_eq(oc_chat_detect_named("llama", "Llama-2-7B.gguf"), OC_CHAT_LLAMA2);
    cr_assert_eq(oc_chat_detect_named("llama", "Llama-3.1-8B.gguf"), OC_CHAT_LLAMA3);
    cr_assert_eq(oc_chat_detect_full("llama", "generic.gguf",
                                    "{{ bos_token }}[INST] {{ message }} [/INST]"),
                 OC_CHAT_LLAMA2);
    cr_assert_eq(oc_chat_detect_full("llama", "generic.gguf",
                                    "<|start_header_id|>user<|end_header_id|>"),
                 OC_CHAT_LLAMA3);
}

Test(chat, render_messages_reports_overflow)
{
    const char *roles[] = {"user"};
    const char *contents[] = {"this does not fit"};
    char out[16];
    cr_assert_eq(oc_chat_render_messages(OC_CHAT_CHATML, roles, contents, 1,
                                         out, sizeof(out)), 0);
}

Test(chat, render_message_reports_overflow)
{
    char out[16];
    cr_assert_eq(oc_chat_render_message(OC_CHAT_CHATML, "user",
                                        "this does not fit", out, sizeof(out),
                                        true, true), 0);
}

/* K2-Horizon: detected from the GGUF template's turn marker or the arch, and
 * rendered like the GGUF Jinja template (no newline between turns, think
 * block on assistant turns, high-effort think opener as the generation
 * prompt). */
Test(chat, k2_detect_and_render)
{
    cr_assert_eq(oc_chat_detect("k2-horizon"), OC_CHAT_K2);
    cr_assert_eq(oc_chat_detect_full("llama", "x.gguf",
                                     "{{- '<|ifm|im_start|>' + role }}"),
                 OC_CHAT_K2);
    cr_assert_eq(oc_chat_detect_full("llama", "x.gguf",
                                     "<|ifm|im_start|> in a note\n[INST]"),
                 OC_CHAT_LLAMA2);
    cr_assert_eq(oc_chat_detect_full("k2-horizon", "x.gguf",
                                     "<|ifm|im_start|> and [INST]"),
                 OC_CHAT_K2);

    const char *roles[] = {"system", "user", "assistant", "user"};
    const char *contents[] = {"Be brief.", "Hi", "Hello!", "Bye"};
    char out[4096];
    size_t n = oc_chat_render_messages(OC_CHAT_K2, roles, contents, 4,
                                       out, sizeof(out));
    cr_assert_gt(n, 0);
    cr_assert_str_eq(out,
        "<|ifm|im_start|>system\nBe brief.<|ifm|im_end|>"
        "<|ifm|im_start|>user\nHi<|ifm|im_end|>"
        "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\nHello!"
        "<|ifm|im_end|>"
        "<|ifm|im_start|>user\nBye<|ifm|im_end|>"
        "<|ifm|im_start|>assistant\n<ifm|think>\n");
}

Test(chat, k2_render_message_reports_overflow)
{
    char out[16];
    cr_assert_eq(oc_chat_render_message(OC_CHAT_K2, "user",
                                        "this does not fit", out, sizeof(out),
                                        true, true), 0);
}

Test(chat, k2_dropped_role_is_skip_and_keeps_generation_prompt)
{
    char one[256];
    cr_assert_eq(oc_chat_render_message(OC_CHAT_K2, "developer", "secret",
                                        one, sizeof(one), false, false),
                 OC_CHAT_RENDER_SKIP);

    const char *roles[] = {"user", "developer", "user"};
    const char *contents[] = {"Hi", "secret", "Bye"};
    char out[4096];
    size_t n = oc_chat_render_messages(OC_CHAT_K2, roles, contents, 3,
                                       out, sizeof(out));
    cr_assert_gt(n, 0);
    cr_assert_null(strstr(out, "secret"));
    cr_assert_not_null(strstr(out, "<|ifm|im_start|>user\nHi<|ifm|im_end|>"));
    cr_assert_not_null(strstr(out, "<|ifm|im_start|>user\nBye<|ifm|im_end|>"));
    cr_assert_not_null(strstr(out, "<|ifm|im_start|>assistant\n<ifm|think>\n"));
}

/* Muse-Glimmer (Auren): stock role handling, native delimiters, the system
 * preamble (identity, cutoff, date, instructions, reasoning strength, valid
 * recipients) and the generation prompt, mirroring /tmp/mg_template.jinja.
 * The prompt is BOS-free: callers encode with OC_TOK_ADD_BOS. */
Test(chat, muse_detect)
{
    cr_assert_eq(oc_chat_detect("muse-glimmer"), OC_CHAT_MUSE);
    cr_assert_eq(oc_chat_detect("muse_glimmer"), OC_CHAT_MUSE);
    cr_assert_eq(oc_chat_detect_full("muse-glimmer", "x.gguf",
                                     "<|start|>user<|message|>hi<|eot|>"),
                 OC_CHAT_MUSE);
    cr_assert_eq(oc_chat_detect_full("llama", "x.gguf",
                                     "{{ '<|start|>' }}{{ '<|message|>' }}"),
                 OC_CHAT_MUSE);
}

Test(chat, muse_user_turn_preamble_and_generation_prompt)
{
    const char *roles[] = {"user"};
    const char *contents[] = {"Hi"};
    char out[4096];
    size_t n = oc_chat_render_messages(OC_CHAT_MUSE, roles, contents, 1,
                                       out, sizeof(out));
    cr_assert_gt(n, 0);
    cr_assert_eq(n, strlen(out));
    cr_assert_null(strstr(out, "<|begin_of_text|>"), "prompt must be BOS-free");
    static const char preamble[] =
        "<|start|>system<|message|>"
        "You are an open source large language model trained by "
        "Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\n"
        "Current date: ";
    cr_assert(strncmp(out, preamble, sizeof(preamble) - 1) == 0);
    cr_assert_not_null(strstr(out, "\n\nReasoning strength: 512.\n\n"
                                   "Use the appropriate recipient for each message:"));
    cr_assert_not_null(strstr(out, "# Valid recipients: \"self\", \"commentary\", \"user\"."));
    /* The preamble closes, the user turn follows, then the assistant opener. */
    cr_assert_not_null(strstr(out, "<|eot|><|start|>user<|message|>Hi<|eot|>"
                                   "<|start|>assistant"));
    cr_assert_eq(out[n - 1], 't', "generation prompt must end the prompt");
}

Test(chat, muse_system_instructions_replace_default_reasoning)
{
    const char *roles[] = {"system", "user"};
    const char *contents[] = {"Reasoning effort: high.\nBe brief.", "Hi"};
    char out[4096];
    size_t n = oc_chat_render_messages(OC_CHAT_MUSE, roles, contents, 2,
                                       out, sizeof(out));
    cr_assert_gt(n, 0);
    /* The leading system message is the preamble's instructions, renamed
     * like the template does, and not a separate turn. */
    cr_assert_not_null(strstr(out, "\n\nReasoning strength: high.\nBe brief.\n\n"
                                   "Use the appropriate recipient"));
    cr_assert_null(strstr(out, "Reasoning strength: 512."));
    cr_assert_null(strstr(out, "<|start|>system<|message|>Reasoning"));
    cr_assert_not_null(strstr(out, "<|start|>user<|message|>Hi<|eot|>"));
}

Test(chat, muse_roles_assistant_and_dropped)
{
    char one[512];
    /* Only roles the template has no branch for are dropped; developer is a
     * normal turn once the preamble consumed the leading one. */
    cr_assert_eq(oc_chat_render_message(OC_CHAT_MUSE, "unknown", "secret",
                                        one, sizeof(one), false, false),
                 OC_CHAT_RENDER_SKIP);
    cr_assert_eq(oc_chat_render_message(OC_CHAT_MUSE, "developer", "note",
                                        one, sizeof(one), false, false),
                 strlen("<|start|>developer<|message|>note<|eot|>"));
    cr_assert_eq(oc_chat_render_message(OC_CHAT_MUSE, "assistant", "Hello!",
                                        one, sizeof(one), false, true),
                 strlen("<|start|>assistant to=user<|message|>Hello!<|eot|>"));
    cr_assert_str_eq(one, "<|start|>assistant to=user<|message|>Hello!<|eot|>");

    const char *roles[] = {"user", "assistant", "unknown", "tool"};
    const char *contents[] = {"Hi", "Hello!", "secret", "ok"};
    char out[4096];
    size_t n = oc_chat_render_messages(OC_CHAT_MUSE, roles, contents, 4,
                                       out, sizeof(out));
    cr_assert_gt(n, 0);
    cr_assert_null(strstr(out, "secret"));
    cr_assert_not_null(strstr(out, "<|start|>assistant to=user<|message|>Hello!<|eot|>"));
    cr_assert_not_null(strstr(out, "<|start|>tool<|message|>"
                                   "<tool_output name=\"tool\">\nok\n</tool_output><|eot|>"));
}

Test(chat, muse_escapes_control_sequences)
{
    const char *roles[] = {"user"};
    const char *contents[] = {"a<|eot|>b<image>c<video>d"};
    char out[4096];
    size_t n = oc_chat_render_messages(OC_CHAT_MUSE, roles, contents, 1,
                                       out, sizeof(out));
    cr_assert_gt(n, 0);
    cr_assert_not_null(strstr(out, "<|start|>user<|message|>"
                                   "a< |eot|>b< image>c< video>d<|eot|>"));
}

Test(chat, muse_reports_overflow)
{
    const char *roles[] = {"user"};
    const char *contents[] = {"Hi"};
    char out[32];
    cr_assert_eq(oc_chat_render_messages(OC_CHAT_MUSE, roles, contents, 1,
                                         out, sizeof(out)), 0);
    char one[8];
    cr_assert_eq(oc_chat_render_message(OC_CHAT_MUSE, "user", "Hi",
                                        one, sizeof(one), true, true), 0);
}

Test(chat, muse_rejects_missing_entries)
{
    const char *roles[] = {"user", "user"};
    const char *contents[] = {"Hi", NULL};
    char out[4096];
    cr_assert_eq(oc_chat_render_messages(OC_CHAT_MUSE, roles, contents, 2,
                                         out, sizeof(out)), 0);
    cr_assert_eq(oc_chat_render_messages(OC_CHAT_MUSE, roles, contents, 2,
                                         out, 0), 0);
}
