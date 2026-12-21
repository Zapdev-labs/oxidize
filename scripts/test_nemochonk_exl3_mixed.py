import unittest

from nemochonk_exl3_mixed import replacements, source_keys
from nemochonk_stage import Tensor


class MixedExportTests(unittest.TestCase):
    def test_fp8_override_removes_quantized_group(self):
        source = "layers.21.attention.wo.weight"
        prefix = "model.language_model.layers.12.mixer.o_proj"
        staged = {
            prefix + ".weight": Tensor("edited", 0, 2048, "F8_E4M3", (32, 64)),
            prefix + ".weight_scale": Tensor("edited", 2048, 64, "U8", (32, 2)),
        }
        stock = {
            prefix + ".trellis": Tensor("stock-shard", 0, 1024, "I16", (4, 2, 64)),
            prefix + ".suh": Tensor("stock-shard", 0, 128, "F16", (64,)),
            prefix + ".svh": Tensor("stock-shard", 0, 64, "F16", (32,)),
            prefix + ".mul1": Tensor("stock-shard", 0, 4, "I32", ()),
            "mtp.layers.0.mixer.o_proj.trellis": Tensor("another", 0, 2, "I16", (1,)),
        }
        drop, additions = replacements({source: True}, staged, stock)
        self.assertEqual(drop, set(stock) - {"mtp.layers.0.mixer.o_proj.trellis"})
        self.assertEqual(additions, {"stock-shard": staged})
        with self.assertRaisesRegex(ValueError, "unexpected stock"):
            replacements({source: True}, staged, stock | {
                prefix + ".weight": Tensor("unexpected", 0, 4096, "BF16", (32, 64)),
            })
        with self.assertRaisesRegex(ValueError, "invalid 1x32"):
            replacements({source: True}, staged | {
                prefix + ".weight_scale": Tensor("edited", 0, 32, "U8", (32, 1)),
            }, stock)

    def test_receipt_count_is_checked(self):
        with self.assertRaisesRegex(ValueError, "verification receipt"):
            source_keys({"verification": {
                "status": "PASS", "total_keys": 60861, "edited_weights_verified": 1,
                "qscales_pow2_verified": 27,
            }})


if __name__ == "__main__":
    unittest.main()
