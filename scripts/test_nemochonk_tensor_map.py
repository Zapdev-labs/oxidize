import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.nemochonk_tensor_map import (
    NANO_PATTERN,
    SkipTensor,
    TensorPlacement,
    map_tensor,
    plan_tensor,
)


class NemoChonkTensorMapTests(unittest.TestCase):
    def check_names(self, mapping, pattern=NANO_PATTERN):
        for source, destination in mapping.items():
            with self.subTest(source=source):
                self.assertEqual(map_tensor(source, pattern), destination)

    def test_trunk_roots(self):
        self.check_names({
            "tok_embeddings.weight": "model.language_model.embed_tokens.weight",
            "norm.weight": "model.language_model.norm.weight",
            "output.weight": "lm_head.weight",
            "wide_residual_readout.read_logit": "model.language_model.wide_residual_readout.read_logit",
        })

    def test_all_released_native_mixer_slots(self):
        # Native slots with attention.* keys in the pinned source index.
        mixer_slots = [
            0, 2, 4, 5, 7, 9, 11, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 30, 32, 34,
            36, 38, 39, 41, 43, 45, 47, 48, 50, 52, 54, 56, 57, 59, 61, 63, 64, 66, 68, 70,
        ]
        self.assertEqual(len(NANO_PATTERN), 72)
        self.assertEqual(len(mixer_slots), 40)
        self.check_names({
            f"layers.{slot}.attention.wq.weight": f"model.language_model.layers.{block}.mixer.q_proj.weight"
            for block, slot in enumerate(mixer_slots)
        })

    def test_dense_own_slot_moe_on_preceding_mixer(self):
        self.check_names({
            "layers.1.ffn.ffn.w1.weight": "model.language_model.layers.0.ffn.w1.weight",
            "layers.3.ffn_norm.weight": "model.language_model.layers.1.ffn_norm.weight",
            "layers.69.ffn.ffn.w2.weight": "model.language_model.layers.38.ffn.w2.weight",
            "layers.71.ffn.ffn.w1.weight": "model.language_model.layers.39.ffn.w1.weight",
            "layers.5.ffn_norm.weight": "model.language_model.layers.3.ffn_norm.weight",
            "layers.5.gate.weight": "model.language_model.layers.3.ffn.gate.weight",
            "layers.7.shared_experts.w1.weight": "model.language_model.layers.4.ffn.shared_w1.weight",
            "layers.66.router_biases": "model.language_model.layers.37.ffn.router_biases",
            "layers.7.routed_expert_down_proj.weight": "model.language_model.layers.4.ffn.routed_expert_down_proj.weight",
            "layers.7.routed_expert_norm.weight": "model.language_model.layers.4.ffn.routed_expert_norm.weight",
            "layers.7.routed_expert_up_proj.weight": "model.language_model.layers.4.ffn.routed_expert_up_proj.weight",
            "layers.7.shortcut_moe_pre_norm.weight": "model.language_model.layers.4.ffn.shortcut_moe_pre_norm.weight",
            "layers.7.shortcut_moe_reader.read_logit": "model.language_model.layers.4.ffn.shortcut_moe_reader.read_logit",
        })

    def test_residual_and_mixer_spellings(self):
        self.check_names({
            "layers.0.attention_norm.weight": "model.language_model.layers.0.attention_norm.weight",
            "layers.0.attention_connection.reader.read_logit": "model.language_model.layers.0.attention_connection.reader.read_logit",
            "layers.0.attention_connection.writer.discount.retention_logit": "model.language_model.layers.0.attention_connection.writer.retention_logit",
            "layers.1.ffn_connection.writer.write_logit": "model.language_model.layers.0.ffn_connection.writer.write_logit",
            "layers.0.attention.decay.A_log": "model.language_model.layers.0.mixer.A_log",
            "layers.0.attention.decay.dt_bias": "model.language_model.layers.0.mixer.dt_bias",
            "layers.0.attention.k_conv1d.weight": "model.language_model.layers.0.mixer.k_conv1d",
            "layers.0.attention.o_norm.weight": "model.language_model.layers.0.mixer.o_norm",
            "layers.0.attention.wo_gate.weight": "model.language_model.layers.0.mixer.o_gate_proj.weight",
            "layers.0.attention.w_beta.weight": "model.language_model.layers.0.mixer.beta_proj.weight",
            "layers.0.attention.w_decay.weight": "model.language_model.layers.0.mixer.decay_proj.weight",
            "layers.5.attention.indexer.q_input_norm.bias": "model.language_model.layers.3.mixer.indexer_q_input_norm.bias",
            "layers.5.attention.indexer.k_norm.weight": "model.language_model.layers.3.mixer.indexer_k_norm.weight",
            "layers.5.attention.indexer.wq_b.weight": "model.language_model.layers.3.mixer.indexer_wq_b.weight",
        })

    def test_expert_weight_and_scale_placements(self):
        for base, target in (
            ("layers.5", "model.language_model.layers.3.ffn"),
            ("mtp_layers.0", "mtp.layers.0.ffn"),
        ):
            for expert in (0, 42, 511):
                for projection in ("w1", "w2"):
                    for leaf, suffix in (("weight", "weight"), ("weight_scale", "scale")):
                        end = f"experts.{expert}.{projection}.{leaf}"
                        source = f"{base}.{end}"
                        with self.subTest(source=source):
                            key = f"{target}.experts_{projection}_{suffix}"
                            self.assertEqual(map_tensor(source, NANO_PATTERN), key)
                            self.assertEqual(plan_tensor(source, NANO_PATTERN), TensorPlacement(key, expert))
                            self.assertEqual(
                                plan_tensor(source, NANO_PATTERN, split_experts=True),
                                TensorPlacement(f"{target}.{end}"),
                            )

    def test_vision(self):
        self.check_names({
            "vision_encoder.ln_pre.weight": "model.vision_tower.ln_pre.weight",
            "vision_encoder.patch_conv.weight": "model.vision_tower.patch_conv.weight",
            "vision_encoder.transformer.layers.0.attention.wk.weight": "model.vision_tower.layers.0.attention.k_proj.weight",
            "vision_encoder.transformer.layers.29.attention_norm.weight": "model.vision_tower.layers.29.attention_norm.weight",
            "vision_encoder.transformer.layers.29.feed_forward.w3.weight": "model.vision_tower.layers.29.feed_forward.w3.weight",
            "pre_mm_projector_norm.weight": "model.multi_modal_projector.pre_mm_projector_norm.weight",
            "patch_merger.merging_layer.weight": "model.multi_modal_projector.patch_merger.weight",
            "vision_language_adapter.w_in.weight": "model.multi_modal_projector.w_in.weight",
            "vision_language_adapter.w_out.weight": "model.multi_modal_projector.w_out.weight",
        })

    def test_mtp(self):
        self.check_names({
            "mtp_linear.weight": "mtp.fc.weight",
            "mtp_norm_e.weight": "mtp.pre_fc_norm_embedding.weight",
            "mtp_norm_h.weight": "mtp.pre_fc_norm_hidden.weight",
            "mtp_norm.weight": "mtp.norm.weight",
            "mtp_layers.0.attention.wq.weight": "mtp.layers.0.mixer.q_proj.weight",
            "mtp_layers.0.attention.indexer.wk.weight": "mtp.layers.0.mixer.indexer_wk.weight",
            "mtp_layers.0.ffn_norm.weight": "mtp.layers.0.ffn_norm.weight",
            "mtp_layers.0.shared_experts.w2.weight": "mtp.layers.0.ffn.shared_w2.weight",
            "mtp_layers.0.shortcut_moe_pre_norm.weight": "mtp.layers.0.ffn.shortcut_moe_pre_norm.weight",
        })

    def test_mxfp8_sidecars_are_explicit_skips(self):
        for stem in (
            "layers.1.ffn.ffn.w1",
            "layers.5.attention.wk",
            "layers.5.attention.indexer.wq_b",
            "layers.7.shared_experts.w1",
            "mtp_layers.0.attention.wq",
            "mtp_linear",
        ):
            with self.subTest(stem=stem):
                self.assertTrue(map_tensor(stem + ".weight", NANO_PATTERN).endswith(".weight"))
                with self.assertRaises(SkipTensor):
                    map_tensor(stem + ".qscale_weight", NANO_PATTERN)

    def test_invalid_tensor_names(self):
        for name in (
            "layers.4.ffn_norm.weight",
            "layers.5.attention.w_beta.weight",
            "layers.6.gate.weight",
            "layers.1.attention_norm.weight",
            "layers.72.attention_norm.weight",
            "layers.5.experts.512.w1.weight",
            "mtp_layers.1.gate.weight",
            "mtp_layers.0.shortcut_moe_reader.read_logit",
            "vision_encoder.transformer.layers.30.attention.wo.weight",
            "layers.0.attention.wq.qscale_weight",
            "unknown.qscale_weight",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError) as error:
                map_tensor(name, NANO_PATTERN)
            self.assertNotIsInstance(error.exception, SkipTensor)

    def test_pattern_controls_mapping_and_is_validated(self):
        self.check_names({
            "layers.0.gate.weight": "model.language_model.layers.0.ffn.gate.weight",
            "layers.2.attention.wk.weight": "model.language_model.layers.1.mixer.k_proj.weight",
            "layers.3.ffn.ffn.w2.weight": "model.language_model.layers.1.ffn.w2.weight",
        }, pattern="ME*-")
        for pattern in ("", "-M", "EM", "ME-", "M-E", "M M", "M?"):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                map_tensor("output.weight", pattern)


if __name__ == "__main__":
    unittest.main()
