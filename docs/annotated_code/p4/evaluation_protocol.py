# 初学者注释镜像｜原始文件：p4/evaluation_protocol.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# 正式评价范围：从已保存逐帧结果中选获准且内容独立的测试/验证图，不训练、不渲染。

"""Frozen, content-disjoint publication scope applied to saved test metrics.

Kept separate from training and original render/evaluation code. All published
baseline/innovation tables must use this scope, even if a renderer saved more
views. No camera fitting or metric recomputation occurs here.
"""
from pathlib import Path
from p4.common import ROOT, load_json, sha256

# 两个 JSON 分别冻结测试集与验证集，二者角色不可互换。
# 当前 Re10k 测试为 9 张、验证为 11 张；旧 35 张集合存在与训练图片内容重复的情况。
POLICY = ROOT/'configs/evaluation_protocols/content_disjoint_v1.json'
VALIDATION_POLICY = ROOT/'configs/evaluation_protocols/content_disjoint_validation_v1.json'


def select_saved_test_rows(scene, rows, policy=None):
    """Require exact source image identity and one row for every frozen target."""
    policy = load_json(POLICY) if policy is None else policy
    return select_saved_rows(scene, rows, policy, 'test')


# 按精确文件名找到每一行，再核验参考 RGB 内容哈希；只匹配名字不足以证明没有换图。
# 少一张、重复一张、角色错误或审批证据失效，都拒绝生成正式结果。
def select_saved_rows(scene, rows, policy, split):
    """Select one explicit held-out role; never accept test as validation."""
    if split not in ('test','validation') or policy.get('status') != 'APPROVED' or policy.get('split') != split:
        raise ValueError('An approved protocol for the exact held-out split is required')
    if scene not in policy['scenes']:
        raise ValueError('Scene has no content-disjoint evaluation audit')
    scope = policy['scenes'][scene]
    names = scope[split+'_names']
    if not names or len(names) != len(set(names)):
        raise ValueError('Empty or repeated protocol target')
    mapping = {}
    for row in rows:
        name = row['image_name']
        if name in mapping:
            raise ValueError('Repeated source metric row')
        mapping[name] = row
    if not set(names) <= set(mapping):
        raise ValueError('Missing an approved held-out target')
    selected = []
    for name in names:
        row = mapping[name]
        if row.get('target_sha256') != scope[split+'_processed_sha256'][name]:
            raise ValueError('Target RGB differs from the content audit')
        selected.append(row)
    return selected


# 检查数据清单、去重审计和批准收据。验证协议还绑定已冻结测试协议，防止二者悄悄交叉。
def verify_policy_sources(scene, prepared, policy_path=POLICY):
    policy = load_json(policy_path)
    scope = policy['scenes'][scene]
    if sha256(Path(prepared)/'manifest.json') != scope['prepared_manifest_sha256']:
        raise ValueError('Prepared data changed; require a new independent content audit')
    if sha256(ROOT/scope['audit_path']) != scope['audit_sha256']:
        raise ValueError('Content identity evidence changed')
    if sha256(ROOT/policy['approval_path']) != policy['approval_sha256']:
        raise ValueError('Protocol approval evidence changed')
    if policy.get('split') == 'validation' and sha256(POLICY) != policy['frozen_test_policy_sha256']:
        raise ValueError('The test scope paired with this validation audit changed')
    return policy
