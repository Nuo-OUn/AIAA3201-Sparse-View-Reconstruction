"""Offline boundary regressions for the native validation launcher."""
import unittest
from pathlib import Path
import numpy as np
from geoquery_native_output_audit import png_psnr_interval,read
from geoquery_native_full import check_approval,full_command,source_defaults
from submit_geoquery_native_full import combined_budget

ROOT=Path(__file__).resolve().parents[2]
GEO=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'


class NativeCompletionTests(unittest.TestCase):
    def test_quantization_intervals_include_original_floats(self):
        rng=np.random.default_rng(7351)
        for _ in range(30):
            gt=rng.integers(0,256,(31,47,3),dtype=np.uint8)
            pred=rng.random((31,47,3),dtype=np.float32)
            interval=png_psnr_interval((pred*255).astype(np.uint8),gt)
            actual=-10*np.log10(np.square(pred.astype(float)-gt.astype(float)/255).mean())
            self.assertLessEqual(interval['native_float_psnr_lower_db'],actual)
            self.assertGreaterEqual(interval['native_float_psnr_upper_db'],actual)

    def test_float_png_mixed_input_rejected(self):
        with self.assertRaises(ValueError):png_psnr_interval(np.zeros((2,2,3),np.float32),np.zeros((2,2,3),np.uint8))

    def test_command_restores_native_schedule_without_resume(self):
        command=full_command(read(GEO/'native_probe_v1/criteria.json'))
        self.assertTrue(command[command.index('--result-dir')+1].startswith('/hpc2hdd/'))
        self.assertNotIn('3100',command)
        for flag in ('--ckpt','--max-steps','--save-steps','--eval-steps'):self.assertNotIn(flag,command)

    def test_source_schedule_has_30_rounds_including_unused_final(self):
        p=GEO/'native_short_acceptance_v1/source_snapshot/examples_geoquery/gsplat/train_geoquery_gsplat.py'
        defaults=source_defaults(p.read_text(encoding='utf8'))
        self.assertEqual(defaults['max_steps'],60000)
        self.assertEqual(sum(s<60000 for s in defaults['fix_steps']),29)
        with self.assertRaises(ValueError):source_defaults(p.read_text(encoding='utf8').replace('60_000','59_999',1))

    def test_missing_approval_rejected(self):
        with self.assertRaises(PermissionError):check_approval({},'plan')

    def test_changed_or_insufficient_approval_rejected(self):
        # In-memory fixture only; never writes an authorization record.
        a={'status':'APPROVED','execution_plan_sha256':'plan','single_job_over_30_minutes':True,
           'maximum_GPU_seconds':3900,'maximum_new_cost_cny':0.63}
        check_approval(a,'plan')
        with self.assertRaises(PermissionError):check_approval(a,'other_plan')
        with self.assertRaises(PermissionError):check_approval({**a,'single_job_over_30_minutes':False},'plan')

    def test_budget_includes_future_VGGT(self):
        gate={'actual_gpu_seconds':4949,'pending_reserved_gpu_seconds':0,'new_gpu_reservation_seconds':1800,'limit_seconds':10800}
        self.assertEqual(combined_budget(gate,3900)['total_with_VGGT_and_native'],10649)
        with self.assertRaises(PermissionError):combined_budget({**gate,'pending_reserved_gpu_seconds':152},3900)


if __name__=='__main__':unittest.main()
