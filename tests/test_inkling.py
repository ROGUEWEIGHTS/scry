# Depends on: numpy, scry, unittest.
# Provides: Small NumPy checks for the Inkling adapter. Real model checks live in verify_inkling.py.
import unittest

import numpy as np

from scry.inkling_math import expert_norms, layout, queries


class InklingTests(unittest.TestCase):
    def test_schedule(self):
        loop = dict(core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=False)
        text = dict(model_type="inkling2_loop_text", num_hidden_layers=24, hidden_size=2304,
                    n_routed_experts=128, num_experts_per_tok=8, intermediate_size=1152,
                    loop_config=loop, local_layer_ids=[], sliding_window_size=1024,
                    unpadded_vocab_size=200058)
        cfg = dict(model_type="inkling2_loop", text_config=text,
                   quantization_config=dict(quant_algo="NVFP4", quant_method="modelopt"))
        schedule = layout(cfg)["execution"]
        self.assertEqual(len(schedule), 48)
        self.assertEqual([i for i,n in enumerate(schedule) if n==6], [6,18,30])
        self.assertEqual(schedule[42:], list(range(18,24)))
        loop["is_varloop"] = True
        with self.assertRaises(ValueError):
            layout(cfg)

    def test_channel_order(self):
        rows = np.arange(4).reshape(4,1)
        channels = queries(rows, rows+4)
        self.assertEqual([channels[k][1,0] for k in ("q","k","v","mlp")], [2,6,7,3])
        with self.assertRaises(ValueError):
            queries(rows[:3], rows[:3])

    def test_fused_norms(self):
        # Signed E2M1 codes for ±1 and ±6, E4M3 scales 1 and 2.
        packed = np.repeat(np.array([[0xa2],[0xf7],[0xa2],[0xf7]], np.uint8), 8, axis=1)
        scales = np.array([[56],[56],[64],[64]], np.uint8)
        expected = np.sqrt([20.,720.])
        np.testing.assert_allclose(expert_norms(packed, scales, .5, True), expected)
        np.testing.assert_allclose(expert_norms(packed, scales, .5, False), [np.sqrt(740)])
        scales[0,0] = 127
        with self.assertRaises(ValueError):
            expert_norms(packed, scales, 1, True)

    def test_subnormal_scale(self):
        codes = np.full((1,8), 0x11, np.uint8)
        scales = np.ones((1,1), np.uint8)
        self.assertEqual(expert_norms(codes, scales, 512, False), [2.0])
        with self.assertRaises(ValueError):
            expert_norms(codes, scales, 1, True)


if __name__ == "__main__":
    unittest.main()
