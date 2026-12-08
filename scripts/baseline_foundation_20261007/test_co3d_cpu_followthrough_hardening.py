"""Offline hard-cap and irreversible submission-claim regressions; no scheduler."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import co3d_cpu_followthrough as subject


def row(job='known',stage='old_validation',status='COMPLETED',cpu=False,seconds=100):
    result={'job_id':job,'stage':stage,'status':status,'cpu_only':cpu,
            'walltime_seconds':seconds,'elapsed_seconds':seconds,'cost_actual_cny':'0'}
    if status not in subject.TERMINAL:result['cost_actual_cny']=None
    return result


class Offline(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='co3d_submit_offline_')
        self.root=Path(self.temp.name)
        (self.root/'logs').mkdir()
        self.ledger=self.root/'logs/budget_ledger.json'
        self.ledger.write_text('{"jobs": []}')
        self.patches=[mock.patch.object(subject,'ROOT',self.root),
                      mock.patch.object(subject,'JOBS',self.root/'jobs'),
                      mock.patch.object(subject.subprocess,'run',side_effect=AssertionError('Scheduler/network forbidden'))]
        for patch in self.patches:patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):patch.stop()
        self.temp.cleanup()

    def test_known_and_new_bf_actual_and_pending_union(self):
        rows=[row(),row('new','bf_extra',seconds=200),
              row('pending','bf_pending','PENDING',seconds=300),row('old_unrelated','train_old',seconds=400)]
        gate=subject.budget({'jobs':rows},['known'])
        self.assertEqual((gate['actual_gpu_seconds'],gate['pending_reserved_gpu_seconds']),(383,300))
        self.assertEqual([r['job_id'] for r in gate['included_jobs']],['known','new','pending'])

    def test_known_bf_record_is_counted_once(self):
        gate=subject.budget({'jobs':[row(stage='bf_already_known')]},['known'])
        self.assertEqual(gate['actual_gpu_seconds'],183)
        self.assertEqual(len(gate['included_jobs']),1)

    def test_any_new_unknown_gpu_blocks_even_without_bf_stage_or_job_id(self):
        for status in ['SUBMITTING','UNKNOWN_SUBMISSION']:
            for stage in ['bf_new','unexpected_stage',None]:
                with self.assertRaisesRegex(ValueError,'Unknown allocation'):
                    subject.budget({'jobs':[row(),row(None,stage,status,seconds=10800)]},['known'])

    def test_cpu_records_are_not_charged_even_if_pending_or_unknown(self):
        gate=subject.budget({'jobs':[row(),row('cpu','bf_cpu','RUNNING',True,99999),
                                    row(None,'bf_unknown_cpu','UNKNOWN_SUBMISSION',True,99999)]},['known'])
        self.assertEqual((gate['actual_gpu_seconds'],gate['pending_reserved_gpu_seconds']),(183,0))

    def test_missing_or_ambiguous_scope_fails_closed(self):
        for changed in [dict(cpu_only=None),dict(stage=None),dict(status='UNRECOGNIZED'),dict(job_id=None)]:
            wrong=row('new','bf_extra');wrong.update(changed)
            with self.assertRaises(ValueError):subject.budget({'jobs':[row(),wrong]},['known'])
        with self.assertRaisesRegex(ValueError,'Missing previously'):
            subject.budget({'jobs':[row()]},['missing'])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            subject.budget({'jobs':[row(),row()]},['known'])

    def test_exact_limit_and_one_second_over(self):
        gate=subject.budget({'jobs':[row(seconds=10800-83-1800)]},['known'])
        self.assertEqual(gate['actual_gpu_seconds']+gate['new_gpu_reservation_seconds'],10800)
        with self.assertRaisesRegex(ValueError,'3GPU-hour cap'):
            subject.budget({'jobs':[row(seconds=10800-83-1800+1)]},['known'])

    def test_new_gpu_record_can_make_old_snapshot_exceed_limit(self):
        with self.assertRaisesRegex(ValueError,'3GPU-hour cap'):
            subject.budget({'jobs':[row(seconds=8900),row('new','bf_new',seconds=100)]},['known'])

    def test_invalid_seconds_are_rejected_and_unsettled_terminal_is_reserved(self):
        for value in [-1,1.5,True,None]:
            wrong=row();wrong['elapsed_seconds']=value
            with self.assertRaisesRegex(ValueError,'GPU seconds'):
                subject.budget({'jobs':[wrong]},['known'])
        unsettled=row();unsettled['cost_actual_cny']=None;unsettled['walltime_seconds']=500
        gate=subject.budget({'jobs':[unsettled]},['known'])
        self.assertEqual((gate['actual_gpu_seconds'],gate['pending_reserved_gpu_seconds']),(83,500))

    def test_any_terminal_stage_record_refuses_claim(self):
        for status in subject.TERMINAL|{'UNKNOWN_SUBMISSION','PENDING'}:
            with self.assertRaisesRegex(FileExistsError,'Stage already recorded'):
                subject.claim_submission('bf_once',{'jobs':[row('prior','bf_once',status)]},subject.JOBS)
        self.assertFalse(subject.JOBS.exists())

    def test_claim_is_atomic_under_eight_concurrent_callers(self):
        barrier=threading.Barrier(8)
        def attempt(_):
            barrier.wait()
            try:
                subject.claim_submission('bf_once',{'jobs':[]},subject.JOBS)
                return True
            except FileExistsError:return False
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes=list(pool.map(attempt,range(8)))
        self.assertEqual(sum(outcomes),1)
        claim=json.loads((subject.JOBS/'bf_once_submission.claim.json').read_text())
        self.assertEqual(claim['status'],'CLAIMED_NO_AUTOMATIC_RETRY')

    def test_existing_receipt_is_never_overwritten(self):
        subject.JOBS.mkdir()
        receipt=subject.JOBS/'bf_once_submission.json';receipt.write_text('original')
        with self.assertRaises(FileExistsError):subject.submit('bf_once',['offline'],True)
        self.assertEqual(receipt.read_text(),'original')
        subject.subprocess.run.assert_not_called()

    def test_subprocess_crash_retains_claim_and_prevents_repeat(self):
        with mock.patch.object(subject.subprocess,'run',side_effect=OSError('offline simulated crash')) as run:
            with self.assertRaises(OSError):subject.submit('bf_once',['offline'],True)
            self.assertTrue((subject.JOBS/'bf_once_submission.claim.json').is_file())
            with self.assertRaises(FileExistsError):subject.submit('bf_once',['offline'],True)
            self.assertEqual(run.call_count,1)

    def test_rejected_submission_receipt_is_retained_and_cannot_retry(self):
        reply=mock.Mock(returncode=1,stdout='{"status":"REJECTED"}',stderr='offline')
        with mock.patch.object(subject.subprocess,'run',return_value=reply) as run:
            with self.assertRaisesRegex(RuntimeError,'Submission rejected'):
                subject.submit('bf_once',['offline'],False)
            receipt=subject.JOBS/'bf_once_submission.json'
            self.assertEqual(receipt.read_text(),reply.stdout)
            with self.assertRaises(FileExistsError):subject.submit('bf_once',['offline'],False)
            self.assertEqual(run.call_count,1)
            self.assertEqual(receipt.read_text(),reply.stdout)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--receipt',type=Path,required=True);args=parser.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Offline)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    subject.save(args.receipt,{'status':'PASS' if result.wasSuccessful() else 'FAIL','tests':result.testsRun,
        'failures':len(result.failures),'errors':len(result.errors),'network_requests':0,'submissions':0,'gpu_seconds':0,
        'executor_sha256':hashlib.sha256(Path(subject.__file__).read_bytes()).hexdigest(),
        'test_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Local-only; no HPC source sync or scheduler call'})
    raise SystemExit(not result.wasSuccessful())
