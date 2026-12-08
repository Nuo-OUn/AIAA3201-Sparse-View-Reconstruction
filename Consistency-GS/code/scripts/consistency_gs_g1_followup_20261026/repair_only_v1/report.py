"""Paired fixed30k scientific readout; repair metrics remain a separate table."""
import csv
import math
import json
import numpy as np
from ..common import *

METRICS=('psnr','ssim','lpips_vgg')

def table(path,rows):
    assert rows
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def frame_delta(left,right):
    assert left.keys()==right.keys(),'Unmatched physical cameras'
    out=[]
    for camera,row in left.items():
        assert row['GT_sha256']==right[camera]['GT_sha256'],'Different GT content'
        out.append(dict(camera=camera,**{k:row[k]-right[camera][k] for k in METRICS}))
    return out

def main():
    assert os.environ.get('SLURM_JOB_ID');verify_freeze()
    from ..dependency import require_release
    require_release()
    training=[]
    for group,(_,seed) in GROUPS.items():
        ep=read(RUN/'training'/group/'endpoint_960.json');done=read(RUN/'training'/group/'complete.json')
        assert ep['updates']==done['completed_updates']==960 and ep['optimizer_steps']==[960]
        checked(ep['checkpoint']);checked(ep['adapter'])
        expected=read(RUN/'planning/paired_initialization.json')[group]
        assert read(RUN/'checks'/group/'initialization.json')['initial_hash']==expected['initial_hash']
        rows=read(RUN/'training'/group/'loss.json');assert len(rows)==960
        schedule=read(RUN/'planning'/f'schedule_{seed}.json')
        cold=[json.loads(s) for s in (RUN/'training'/group/'cold_restores.jsonl').read_text().splitlines()]
        assert any(r['updates']==8 and r['exact'] for r in cold)
        for row,plan in zip(rows,schedule):
            assert all(row[k]==v for k,v in plan.items())
            assert row['effective_modes']==['normal','normal']
            assert row['consistency_weight']==0 and not row['consistency_enabled']
            assert row['optimizer_steps']==1 and row['transformer_backwards']==2
            assert math.isfinite(row['repair_mean']) and math.isfinite(row['gradient_norm']) and row['gradient_norm']>0
        gate=read(RUN/'parallel4_v1/gates'/group/'complete.json')
        assert gate['status']=='PASS' and gate['next_adapter_adam_bitwise_exact']
        assert all(r.get('gpu_count')==2 for r in rows)
        training.append(dict(model=group,seed=seed,updates=960,repair_last20=np.mean([r['repair_mean'] for r in rows[-20:]]),
            update_seconds=sum(r['seconds'] for r in rows),backwards=sum(r['transformer_backwards'] for r in rows),initial_hash=expected['initial_hash']))
    table(RUN/'report/training.csv',training)
    repair=[];repair_summary=[]
    for task in read(RUN/'planning/inference.json'):
        path=RUN/'generation'/task['task'];done=read(path/'complete.json')
        assert done['status']=='PASS' and done['steps']==50 and done['identity']['task']==task
        for key in ('cache','metrics','video'):checked(done[key])
        records=read(path/'metrics.json')['rows'];assert len(records)==47
        plan=read(RUN/'planning/pairs'/f'{task["pair"]}.json');ids=set(plan['common_internal_ids'])
        subset=[r for r in records if r['camera_id'] in ids];assert len(subset)==len(ids)
        repair.extend([{**task,**r,'common_all_modes':r['camera_id'] in ids} for r in records])
        repair_summary.append(dict(**task,common_cameras=len(ids),**{m:float(np.mean([r[m] for r in subset])) for m in METRICS}))
    assert len(repair_summary)==48
    table(RUN/'report/repair_per_camera.csv',repair);table(RUN/'report/repair_summary.csv',repair_summary)
    ledger=read(RUN/'control/jobs.json')
    assert not any(r['stage'].startswith('reconstruct') or r['stage']=='prepare_reconstruction' for r in ledger)
    actual=sum(r.get('elapsed_seconds',0)*r.get('gpu_count',1) for r in ledger if r.get('gpu'))
    write(RUN/'report/results.json',dict(status='PASS',scope='repair_only',training=training,repair_summary=repair_summary,
        actual_gpu_seconds=actual,ledger=ledger,reconstruction_status='CANCELLED_BY_USER_NOT_RUN',utc=utc()))
    lines=['# G1 普通微调：修复图结果','',
        '用户已取消 G1 后续3D重建。本报告仅包含两组960步训练及48段修复生成；不报告或推断G1重建收益。',
        'G1为正常+正常修复微调；W0是带拍摄增强微调，不是G1。评价为uint8 RGB、LPIPS-VGG。',
        '训练各两张A800；生成最多八张A800；GPU小时按实际分配张数累计。','',
        '| 场景 | 模型 | 拍法 | 生成seed | PSNR ↑ | SSIM ↑ | LPIPS-VGG ↓ |',
        '|---|---|---|---:|---:|---:|---:|']
    for row in repair_summary:
        lines.append('|'+ '|'.join(str(row.get(k,'—')) for k in ('pair','model','mode','seed'))+'|'+
            '|'.join(f"{row[k]:.6f}" for k in METRICS)+'|')
    lines += ['',f'实际累计A800耗时 {actual/3600:.4f} GPU-hours（含失败和续跑）。',
        '逐相机指标见 repair_per_camera.csv，三拍法共同物理相机汇总见 repair_summary.csv。',
        'kitchen/KITTI为开发场景；KITTI已有位姿误差和密集SfM依赖限制仍适用。']
    (RUN/'report/REPORT.zh-CN.md').write_text('\n'.join(lines),encoding='utf-8')
    write(RUN/'report/verification.json',dict(status='PASS',scope='repair_only',utc=utc(),training_models=2,
        updates=1920,repair_videos=48,reconstruction_status='CANCELLED_BY_USER_NOT_RUN',actual_gpu_seconds=actual))

if __name__=='__main__':main()
