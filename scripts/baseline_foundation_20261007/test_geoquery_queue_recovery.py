"""Prove that a queue-only recovery cannot repeat an executed/ambiguous run."""
import unittest
from recover_geoquery_unstarted_20261009 import require_unstarted,accounted_budget


class Tests(unittest.TestCase):
    def setUp(self):
        self.old={'job_id':'12946476','stage':'bf_geo_native_full60k','status':'DEADLINE','elapsed_seconds':0,'cost_actual_cny':'0.00'}
        self.sched={'JobID':'12946476','User':'hyan904','JobName':'p4_bf_geo_native_full60k','State':'DEADLINE','ElapsedRaw':'0','Start':'None','AllocTRES':''}

    def test_never_started_can_be_recovered(self):require_unstarted(self.old,self.sched,False)

    def test_execution_or_output_blocks_recovery(self):
        for key,value in [('Start','2026-10-09T01:00:00'),('ElapsedRaw','1'),('AllocTRES','gres/gpu=1'),('State','COMPLETED')]:
            with self.assertRaises(ValueError):require_unstarted(self.old,{**self.sched,key:value},False)
        with self.assertRaises(ValueError):require_unstarted(self.old,self.sched,True)

    def test_unsettled_ledger_blocks_recovery(self):
        for key,value in [('elapsed_seconds',1),('status','UNKNOWN_SUBMISSION'),('cost_actual_cny','0.01')]:
            with self.assertRaises(ValueError):require_unstarted({**self.old,key:value},self.sched,False)

    def test_completed_VGGT_is_counted_once(self):
        rows=[{'job_id':'1','stage':'bf_prior','cpu_only':False,'status':'COMPLETED','elapsed_seconds':4866,'cost_actual_cny':'1.82'},
              {'job_id':'12947045','stage':'bf_vggt_official_full41','cpu_only':False,'status':'COMPLETED','elapsed_seconds':553,'cost_actual_cny':'0.00'}]
        self.assertEqual(accounted_budget({'jobs':rows},['1'])['total_seconds'],9402)
        with self.assertRaises(PermissionError):accounted_budget({'jobs':rows+[{'job_id':'2','stage':'bf_wait','cpu_only':False,'status':'PENDING','walltime_seconds':1399}]},['1'])
        with self.assertRaises(ValueError):accounted_budget({'jobs':rows},['MISSING'])


if __name__=='__main__':unittest.main()
