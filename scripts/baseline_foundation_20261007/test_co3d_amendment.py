"""Offline approval and cumulative-cap checks. No source network requests."""
import hashlib,json,tempfile,time,unittest
from pathlib import Path
from unittest import mock
import co3d_parallel_rgb_v3 as module

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.patch=mock.patch.object(module.source,'BASE',self.root);self.patch.start()
        (self.root/'download_plan.json').write_text('{}')
        self.path=self.root/'approval.json'
        self.value={'human_user_authorized':True,'issued_at':'offline-fixture','human_answer':'offline-fixture',
            'original_plan_sha256':hashlib.sha256(b'{}').hexdigest(),'previous_max_network_bytes':4_000_000_000,
            'max_network_bytes':5_000_000_000,'failed_requests_included':True,'reuse_existing_ledger':True}
    def tearDown(self):self.patch.stop();self.temp.cleanup()
    def check(self):
        self.path.write_text(json.dumps(self.value))
        return module.approved_cap(self.path)
    def test_valid(self):self.assertEqual(self.check()[0],5_000_000_000)
    def test_missing_approval(self):
        with self.assertRaises(FileNotFoundError):module.approved_cap(self.path)
    def test_no_human(self):
        self.value['human_user_authorized']=False
        with self.assertRaises(ValueError):self.check()
    def test_wrong_plan(self):
        self.value['original_plan_sha256']='other'
        with self.assertRaises(ValueError):self.check()
    def test_wrong_cap(self):
        self.value['max_network_bytes']=6_000_000_000
        with self.assertRaises(ValueError):self.check()
    def test_no_reset_or_free_retry(self):
        for key in ('failed_requests_included','reuse_existing_ledger'):
            self.value[key]=False
            with self.assertRaises(ValueError):self.check()
            self.value[key]=True
    def test_cumulative_four_to_five(self):
        log=self.root/'network_reservations.jsonl'
        log.write_text(json.dumps({'reserved_bytes':3_999_482_348})+'\n')
        t=module.ParallelTransfer(self.check()[0],deadline_monotonic=time.monotonic()+1000,lock_alive=lambda:True)
        t._reserve(2_097_152,{'purpose':'offline-reservation-no-network'})
        self.assertEqual(t.read_spent(),4_001_579_500)
        with self.assertRaisesRegex(RuntimeError,'DOWNLOAD_CAP_STOP'):t._reserve(1_000_000_000,{})
        self.assertEqual(sum(json.loads(x)['reserved_bytes'] for x in log.read_text().splitlines()),4_001_579_500)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--receipt',required=True,type=Path);a=p.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    module.source.save(a.receipt,{'status':'PASS' if result.wasSuccessful() else 'FAIL','tests':result.testsRun,
        'network_requests':0,'gpu_seconds':0,'executor_sha256':module.file_sha(module.__file__)})
    raise SystemExit(not result.wasSuccessful())
