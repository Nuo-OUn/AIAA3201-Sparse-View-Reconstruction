# 初学者注释镜像｜原始文件：p4/validation_results.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# 验证集汇总入口：复用同一聚合实现，但强制 validation 角色和独立的验证集名单。

"""Aggregate saved validation metrics for tuning under the approved RGB scope.

Use p4.baseline_results for test evidence. This entry rejects test evaluations.
"""
import argparse
import json
from pathlib import Path
from p4.baseline_results import aggregate
from p4.evaluation_protocol import VALIDATION_POLICY


# 这个命令用于调参/模型选择的验证集汇总；最终测试集应运行 p4.baseline_results。
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    # 即使测试与验证都有相同指标名，也不能把测试评估目录传进来冒充验证结果。
    result=aggregate(args.source,args.output,split='validation',policy_path=VALIDATION_POLICY)
    print(json.dumps({'status':result['status'],'scene':result['scene'],'split':'validation',
                      'coverage':result['coverage'],'metrics':result['metrics']}))


if __name__=='__main__':main()
