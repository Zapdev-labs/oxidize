/*
 * test_chat.c — chat template formatting tests.
 */
#include <criterion/criterion.h>

#include "oxidize/chat.h"

#include <stdint.h>
#include <string.h>

Test(chat, glimmer_stream_only_shows_complete_user_messages)
{
    OcGlimmerReply r = {0};
    const char *hidden[] = {
        " to", "=self", "<|message|>", "not an answer", " to=user", "<|message|>",
        "still private", "<|eom|>", "<|start|>", "assistant", " to=commentary",
        "<|message|>", "progress", "<|eom|>", "<|start|>", "assistant", " to", "=user",
        "<|message|>"
    };
    for (size_t i = 0; i < sizeof hidden / sizeof *hidden; i++)
        cr_assert_not(oc_glimmer_reply_visible(&r, hidden[i]), "piece %zu", i);
    cr_assert(oc_glimmer_reply_visible(&r, "Ottawa"));
    cr_assert(oc_glimmer_reply_visible(&r, "."));
    cr_assert_not(oc_glimmer_reply_visible(&r, "<|eom|>"));
    cr_assert_not(oc_glimmer_reply_visible(&r, "trailing data"));
}

Test(chat, glimmer_conversation_has_one_system_header_and_one_open_reply)
{
    const char *roles[] = {"user", "assistant", "user"};
    const char *texts[] = {"Pick a city.", "Lima", "Which country?"};
    char prompt[8192];
    OcChatTemplate kind = oc_chat_detect("muse-glimmer");
    cr_assert_eq(kind, OC_CHAT_GLIMMER);
    cr_assert_gt(oc_chat_render_messages(kind, roles, texts, 3, prompt, sizeof prompt), 0);
    const char *sys = strstr(prompt, "<|start|>system<|message|>");
    cr_assert_not_null(sys);
    cr_assert_null(strstr(sys+1, "<|start|>system<|message|>"));
    cr_assert_not_null(strstr(prompt, "<|start|>assistant to=user<|message|>Lima<|eot|>"));
    const char *tail = strstr(prompt, "Which country?");
    cr_assert_not_null(tail);
    cr_assert_str_eq(tail, "Which country?<|eot|><|start|>assistant");
    cr_assert_eq(oc_chat_render_messages(kind, roles, texts, 3, prompt, 12), 0);
}

Test(chat, glimmer_direct_reply_and_invalid_recipient)
{
    OcGlimmerReply r = {0};
    cr_assert_not(oc_glimmer_reply_visible(&r, " to=user"));
    cr_assert_not(oc_glimmer_reply_visible(&r, "<|message|>"));
    cr_assert(oc_glimmer_reply_visible(&r, "42"));
    cr_assert_not(oc_glimmer_reply_visible(&r, "<|start|>"));
    cr_assert_not(oc_glimmer_reply_visible(&r, "assistant to=user"));
    cr_assert_not(oc_glimmer_reply_visible(&r, "-defined-tool"));
    cr_assert_not(oc_glimmer_reply_visible(&r, "<|message|>"));
    cr_assert_not(oc_glimmer_reply_visible(&r, "tool argument"));
}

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
