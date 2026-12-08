"""Exercise the pinned native aggregator, including its FP32 Sinkhorn behavior."""
import importlib.util
from pathlib import Path
import unittest
import warnings

import torch
import torch.nn.functional as F

from p4.part2.assets import install_megaloc_dtype_compatibility


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p4_test_megaloc", ROOT / "vendor/megaloc/megaloc_model.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


def tiny_model():
    model = torch.nn.Module()
    model.aggregator = torch.nn.Module()
    model.aggregator.agg = native.FeatureAggregator(
        num_channels=8, num_clusters=3, cluster_dim=4, token_dim=4, mlp_dim=8, dropout=0)
    return model.eval()


class MegaLocDtypeTests(unittest.TestCase):
    def test_half_native_failure_fixed_without_changing_weights_or_sinkhorn(self):
        torch.manual_seed(173)
        model = tiny_model().half()
        agg = model.aggregator.agg
        x, t = torch.randn(2, 8, 4, 4).half(), torch.randn(2, 8).half()
        weights = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            with self.assertRaisesRegex(RuntimeError, "(Float|Half|dtype)"):
                agg((x, t))
            # The reference changes only the contraction operand precision.
            f = agg.cluster_features(x).flatten(2)
            p = native.get_matching_probs(agg.score(x).flatten(2), agg.dust_bin, 3).exp()[:, :-1, :]
            self.assertEqual(f.dtype, torch.float16)
            self.assertEqual(p.dtype, torch.float32)
            token = agg.token_features(t)
            expected = F.normalize(torch.cat((F.normalize(token, dim=-1),
                F.normalize(torch.einsum("bdn,bkn->bdk", f.float(), p), dim=1).flatten(1)), dim=-1), dim=-1)
            install_megaloc_dtype_compatibility(model)
            actual = agg((x, t))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue(torch.isfinite(actual).all())
            for k, value in model.state_dict().items():
                torch.testing.assert_close(value, weights[k], rtol=0, atol=0)

    def test_float32_unchanged_and_half_jit_trace_preserves_adapter(self):
        torch.manual_seed(174)
        model = tiny_model()
        x, t = torch.randn(2, 8, 4, 4), torch.randn(2, 8)
        with torch.no_grad():
            before = model.aggregator.agg((x, t))
            install_megaloc_dtype_compatibility(model)
            install_megaloc_dtype_compatibility(model)
            torch.testing.assert_close(model.aggregator.agg((x, t)), before, rtol=0, atol=0)
            self.assertEqual(len(model.aggregator.agg.cluster_features._forward_hooks), 1)
            agg = model.half().aggregator.agg
            inputs = (x.half(), t.half())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", torch.jit.TracerWarning)
                traced = torch.jit.trace(agg, (inputs,), check_trace=False)
            torch.testing.assert_close(traced(inputs), agg(inputs), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
