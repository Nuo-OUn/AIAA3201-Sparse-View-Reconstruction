"""Aggregate saved validation metrics for tuning under the approved RGB scope.

Use p4.baseline_results for test evidence. This entry rejects test evaluations.
"""
import argparse
import json
from pathlib import Path
from p4.baseline_results import aggregate
from p4.evaluation_protocol import VALIDATION_POLICY


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    result=aggregate(args.source,args.output,split='validation',policy_path=VALIDATION_POLICY)
    print(json.dumps({'status':result['status'],'scene':result['scene'],'split':'validation',
                      'coverage':result['coverage'],'metrics':result['metrics']}))


if __name__=='__main__':main()
