/* test_safetensors_to_gguf.c — SafeTensors to GGUF conversion tests. */
#define _POSIX_C_SOURCE 200809L
#include <criterion/criterion.h>
#include "oxidize/safetensors_to_gguf.h"
#include "oxidize/gguf.h"

#include <stdio.h>
#include <string.h>
#include <unistd.h>

/* Write a SafeTensors file: u64 LE header length, JSON header, raw data. */
static void write_safetensors(const char *path, const char *header,
                              const void *data, size_t data_len)
{
    FILE *f = fopen(path, "wb");
    cr_assert_not_null(f);
    uint64_t hl = strlen(header);
    uint8_t le[8];
    for (int i = 0; i < 8; i++) le[i] = (uint8_t)(hl >> (8 * i));
    cr_assert_eq(fwrite(le, 1, 8, f), 8u);
    cr_assert_eq(fwrite(header, 1, hl, f), hl);
    if (data_len) cr_assert_eq(fwrite(data, 1, data_len, f), data_len);
    fclose(f);
}

/* Convert `header`+`data`, then check which tensors made it into the GGUF:
 * every name in `kept` must be present, every name in `dropped` absent. */
static void convert_and_check(const char *tag, const char *header,
                              const void *data, size_t data_len,
                              const char *const *kept, size_t n_kept,
                              const char *const *dropped, size_t n_dropped)
{
    char in[128], out[128];
    snprintf(in, sizeof(in), "/tmp/oc_st_test_%d_%s.safetensors", (int)getpid(), tag);
    snprintf(out, sizeof(out), "/tmp/oc_st_test_%d_%s.gguf", (int)getpid(), tag);
    write_safetensors(in, header, data, data_len);

    OcConvertConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.input_path = in;
    cfg.output_path = out;
    cr_assert_eq(oc_safetensors_to_gguf(&cfg), OC_OK);

    OcGgufMmappedFile mf;
    cr_assert_eq(oc_gguf_map_open(out, &mf), OC_OK);
    for (size_t i = 0; i < n_kept; i++)
        cr_assert_not_null(oc_gguf_map_tensor_get(&mf, kept[i]), "%s missing", kept[i]);
    for (size_t i = 0; i < n_dropped; i++)
        cr_assert_null(oc_gguf_map_tensor_get(&mf, dropped[i]), "%s written", dropped[i]);
    oc_gguf_map_free(&mf);
    unlink(in);
    unlink(out);
}

Test(st_to_gguf, null_config)
{
    cr_assert_neq(oc_safetensors_to_gguf(NULL), OC_OK);
}

Test(st_to_gguf, null_paths)
{
    OcConvertConfig cfg = {0};
    cr_assert_neq(oc_safetensors_to_gguf(&cfg), OC_OK);
}

Test(st_to_gguf, detect_arch_llama)
{
    const char *names[] = {
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.norm.weight",
        "lm_head.weight"
    };
    cr_assert_str_eq(oc_detect_arch_from_tensors(names, 5), "llama");
}

Test(st_to_gguf, detect_arch_qwen)
{
    const char *names[] = {"qwen_model.weight"};
    cr_assert_str_eq(oc_detect_arch_from_tensors(names, 1), "qwen2");
}

Test(st_to_gguf, detect_arch_gemma)
{
    const char *names[] = {"gemma_model.weight"};
    cr_assert_str_eq(oc_detect_arch_from_tensors(names, 1), "gemma");
}

Test(st_to_gguf, detect_arch_default)
{
    const char *names[] = {"some_unknown_tensor"};
    cr_assert_str_eq(oc_detect_arch_from_tensors(names, 1), "unknown");
}

Test(st_to_gguf, map_tensor_name_embed)
{
    cr_assert_str_eq(oc_map_tensor_name("model.embed_tokens.weight", "llama"),
                     "token_embd.weight");
}

Test(st_to_gguf, map_tensor_name_lm_head)
{
    cr_assert_str_eq(oc_map_tensor_name("lm_head.weight", "llama"),
                     "output.weight");
}

Test(st_to_gguf, map_tensor_name_norm)
{
    cr_assert_str_eq(oc_map_tensor_name("model.norm.weight", "llama"),
                     "output_norm.weight");
}

Test(st_to_gguf, map_tensor_name_q_proj)
{
    const char *mapped = oc_map_tensor_name(
        "model.layers.5.self_attn.q_proj.weight", "llama");
    cr_assert_str_eq(mapped, "blk.5.attn_q.weight");
}

Test(st_to_gguf, map_tensor_name_mlp_gate)
{
    const char *mapped = oc_map_tensor_name(
        "model.layers.3.mlp.gate_proj.weight", "llama");
    cr_assert_str_eq(mapped, "blk.3.ffn_gate.weight");
}

Test(st_to_gguf, map_tensor_name_mlp_down)
{
    const char *mapped = oc_map_tensor_name(
        "model.layers.10.mlp.down_proj.weight", "llama");
    cr_assert_str_eq(mapped, "blk.10.ffn_down.weight");
}

Test(st_to_gguf, map_tensor_name_unmapped)
{
    const char *mapped = oc_map_tensor_name("custom_tensor.name", "llama");
    cr_assert_str_eq(mapped, "custom_tensor.name");
}

Test(st_to_gguf, map_tensor_name_mla)
{
    const char *mapped = oc_map_tensor_name(
        "model.layers.0.self_attn.q_a_proj.weight", "deepseek2");
    cr_assert_str_eq(mapped, "blk.0.attn_q_a.weight");
}

Test(st_to_gguf, half_tensor_shorter_than_shape_is_skipped)
{
    /* "h16"/"hbf" declare 4 elements (8 bytes) but own only 2 bytes each. */
    const char *header =
        "{\"h16\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[0,2]},"
        "\"hbf\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[2,4]},"
        "\"ok\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
    const uint8_t data[8] = { 0x00, 0x3C, 0x80, 0x3F, 0x00, 0x00, 0x80, 0x3F };
    const char *kept[] = { "ok" };
    const char *dropped[] = { "h16", "hbf" };
    convert_and_check("short", header, data, sizeof(data), kept, 1, dropped, 2);
}

Test(st_to_gguf, tensor_with_more_than_four_dims_is_skipped)
{
    /* The 5th dim must never be read past the 4-entry dims storage; the next
     * tensor's 8-byte name is what an out-of-bounds dims[4] read would see. */
    const char *header =
        "{\"five\":{\"dtype\":\"F32\",\"shape\":[1,1,1,1,1],\"data_offsets\":[0,4]},"
        "\"zzzzzzzz\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
    const float data[2] = { 1.0f, 2.0f };
    const char *kept[] = { "zzzzzzzz" };
    const char *dropped[] = { "five" };
    convert_and_check("fivedim", header, data, sizeof(data), kept, 1, dropped, 1);
}

Test(st_to_gguf, tensor_with_reversed_offsets_is_skipped)
{
    const char *header =
        "{\"rev\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[4,2]},"
        "\"ok\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    const float data[1] = { 1.0f };
    const char *kept[] = { "ok" };
    const char *dropped[] = { "rev" };
    convert_and_check("revoff", header, data, sizeof(data), kept, 1, dropped, 1);
}
