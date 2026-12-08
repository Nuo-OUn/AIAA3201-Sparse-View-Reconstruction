"""Accuracy, consistency and downstream utility are evaluated separately."""
import argparse
import csv
import numpy as np
from .common import *

def csv_write(name,rows):
    path=RUN/'report'/name;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def sensitivity():
    import torch
    from .metrics import Metric,sharpness
    from .contracts import common_indices
    allocated();metric=Metric();rows=[]
    for pair in read(RUN/'planning/assets.json')['validation_pairs']:
        for group in WEIGHTS:
            for seed in GEN_SEEDS:
                def load(mode):
                    task=f'{pair}__{group}__{mode}__s{seed}'
                    p=read(RUN/'generation'/task/'complete.json')['cache']
                    x=torch.load(checked(p),map_location='cpu',weights_only=False)
                    return x['rgb_uint8'].float().permute(0,3,1,2)/255.,x['camera_ids']
                a,ia=load('normal')
                for mode in ('reverse','nonuniform'):
                    b,ib=load(mode);x,y,ids=common_indices(ia,ib)
                    for i,j,camera in zip(x,y,ids):
                        rows.append(dict(pair=pair,model=group,weight=WEIGHTS[group],seed=seed,mode=mode,camera_id=camera,
                            rgb_l1=float((a[i]-b[j]).abs().mean()),normal_sharpness=sharpness(a[i]),
                            altered_sharpness=sharpness(b[j]),**metric(a[i],b[j])))
    csv_write('sensitivity_per_camera.csv',rows)
    write(RUN/'report/sensitivity_complete.json',dict(status='PASS',rows=len(rows),artifact=pointer(RUN/'report/sensitivity_per_camera.csv')))

def summarize():
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image,ImageDraw
    tasks=read(RUN/'planning/inference.json');schedule=read(RUN/'planning/schedule.json')
    out=RUN/'report';out.mkdir(exist_ok=True)
    initial=[];training=[];losses={};check_count=0
    for group,weight in WEIGHTS.items():
        folder=RUN/'training'/group;endpoint=read(folder/'endpoint_320.json')
        assert endpoint['updates']==320 and endpoint['optimizer_steps']==[320]
        checked(endpoint['checkpoint']);checked(endpoint['adapter'])
        init=read(RUN/'checks'/group/'initialization.json');initial.append(init['initial_hash'])
        assert init['injection']['target_count']==336 and init['optimizer_initial_state_entries']==0
        assert read(RUN/'checks'/group/'real_consistency_gradient.json')['configured_weight']==weight
        cold=[readline for readline in (folder/'cold_restores.jsonl').read_text().splitlines() if readline]
        import json
        assert any(json.loads(x)['updates']==8 and json.loads(x)['exact'] for x in cold)
        rows=read(folder/'loss.json');losses[group]=rows
        assert len(rows)==320
        for r,s in zip(rows,schedule):
            assert all(r[k]==v for k,v in s.items())
            assert r['consistency_weight']==weight and r['optimizer_steps']==1
            assert r['consistency_enabled']==(weight>0 and r['alpha_bar']>=.25)
            assert all(np.isfinite(r[k]) for k in ('gradient_norm','repair_mean','seconds'))
            check_count+=1
        training.append(dict(group=group,weight=weight,updates=320,repair_last20=float(np.mean([r['repair_mean'] for r in rows[-20:]])),
            weighted_consistency_last20=float(np.mean([weight*r.get('consistency_l1',0) for r in rows[-20:]])),
            pure_update_seconds=sum(r['seconds'] for r in rows),consistency_active_updates=sum(r['consistency_enabled'] for r in rows),
            transformer_forwards=sum(r['transformer_forwards'] for r in rows),transformer_backwards=sum(r['transformer_backwards'] for r in rows)))
    assert len(set(initial))==1
    assert initial[0]==read(OLD/'checks/initialization.json')['initial_hash']
    csv_write('training.csv',training)
    gen=[];genraw=[];gs=[];gsraw=[]
    for task in tasks:
        output=RUN/'generation'/task['task'];rec=read(output/'complete.json')
        assert rec['status']=='PASS' and rec['steps']==50
        for k in ('cache','metrics','video'):checked(rec[k])
        assert rec['identity']['adapter']==read(RUN/'training'/task['model']/'endpoint_320.json')['adapter']
        plan=read(RUN/'planning/pairs'/f'{task["pair"]}.json');common=set(plan['common_internal_ids'])
        rows=read(output/'metrics.json')['rows'];selected=[r for r in rows if r['camera_id'] in common]
        assert len(rows)==47 and len(selected)==len(common)
        genraw += [{**task,**r,'common_all_modes':r['camera_id'] in common} for r in rows]
        gen.append({**task,**{k:float(np.mean([r[k] for r in selected])) for k in ('psnr','ssim','lpips_alex')}})
        end=read(RUN/'cases'/task['task']/'complete.json')
        assert end['updates']==2000 and end['actual_optimizer_steps']==[end['parent_optimizer_steps'][0]+2000]
        for p in end['artifacts']:checked(p)
        for u in (0,1000,2000):
            ev=read(RUN/'cases'/task['task']/'evaluation'/f'{u:04d}.json');assert ev['no_test_access'] and ev['updates']==u
            for split,agg in ev['aggregate'].items():gs.append(dict(**task,updates=u,split=split,**agg))
            for r in ev['rows']:gsraw.append(dict(**task,updates=u,**r))
        check_count+=5
    for lane,assignment in read(RUN/'planning/assignment.json').items():
        task=assignment['tasks'][0]
        assert read(RUN/'cases'/task/'cold_restore_pass.json')['updates']==8
    assert len(gen)==TASK_COUNT and len(gs)==TASK_COUNT*6
    csv_write('generation_accuracy.csv',gen);csv_write('generation_per_frame.csv',genraw)
    csv_write('reconstruction_all_results.csv',gs);csv_write('reconstruction_per_frame.csv',gsraw)
    deltas=[];summaries=[]
    for scope,values,keys in [('generation',gen,('psnr','ssim','lpips_alex')),
        ('reconstruction',[r for r in gs if r['split']=='validation' and r['updates']==2000],('psnr_db','ssim','lpips_alex'))]:
        for pair in read(RUN/'planning/assets.json')['validation_pairs']:
            for mode in ('normal','reverse','nonuniform'):
                for group in WEIGHTS:
                    v=[r for r in values if r['pair']==pair and r['mode']==mode and r['model']==group]
                    assert len(v)==2
                    summaries.append(dict(scope=scope,pair=pair,mode=mode,model=group,weight=WEIGHTS[group],
                        **{label+suffix:float(fn([r[key] for r in v])) for key,label in zip(keys,('psnr','ssim','lpips_alex'))
                        for suffix,fn in [('_mean',np.mean),('_std',lambda a:np.std(a,ddof=1))]}))
                for seed in GEN_SEEDS:
                    v={r['model']:r for r in values if r['pair']==pair and r['mode']==mode and r['seed']==seed}
                    for group,ref in [(g,'W10') for g in WEIGHTS if g!='W10']:
                        deltas.append(dict(scope=scope,pair=pair,mode=mode,seed=seed,contrast=group+'-'+ref,
                            **{label:v[group][key]-v[ref][key] for key,label in zip(keys,('psnr','ssim','lpips_alex'))}))
    csv_write('summary.csv',summaries);csv_write('paired_deltas.csv',deltas)
    # Prior ordinary fine-tuning/original/real-only results remain separately identified.
    old_rows=list(csv.DictReader((PREVIOUS_GS/'report/all_results.csv').open(encoding='utf-8')))
    old_rows=[r for r in old_rows if r['updates']=='2000' and r['split']=='validation']
    historical=[]
    for r in gs:
        if r['updates']!=2000 or r['split']!='validation':continue
        scene=r['pair'].rsplit('__p',1)[0]
        for baseline in ('G0','G1','G2','REAL_ONLY'):
            old=[x for x in old_rows if x['scene']==scene and x['model']==baseline and
                 (baseline=='REAL_ONLY' or (x['mode']==r['mode'] and x['seed']==str(r['seed'])))]
            assert len(old)==1
            historical.append(dict(pair=r['pair'],model=r['model'],mode=r['mode'],seed=r['seed'],reference=baseline,
                psnr_db=r['psnr_db']-float(old[0]['psnr_db']),ssim=r['ssim']-float(old[0]['ssim']),
                lpips_alex=r['lpips_alex']-float(old[0]['lpips_alex']),
                caveat='G1/G2 LoRA trained on A40; current weights trained A800, exploratory historical comparison'))
    csv_write('historical_reconstruction_deltas.csv',historical)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for group,rows in losses.items():
        axes[0].plot([r['update'] for r in rows],[r['repair_mean'] for r in rows],alpha=.75,label=group)
    axes[0].set_title('Paired repair loss');axes[0].legend()
    for i,pair in enumerate(read(RUN/'planning/assets.json')['validation_pairs']):
        vals=[s for s in summaries if s['scope']=='reconstruction' and s['pair']==pair and s['mode']=='normal']
        axes[i+1].errorbar([v['weight'] for v in vals],[v['psnr_mean'] for v in vals],yerr=[v['psnr_std'] for v in vals],marker='o')
        axes[i+1].set_title(pair.replace('S2-','')+' / GS validation PSNR');axes[i+1].set_xlabel('consistency coefficient')
    fig.tight_layout();fig.savefig(out/'loss_and_reconstruction.png',dpi=160);plt.close(fig)
    for scene,plan in read(RUN/'planning/scenes.json').items():
        targets=plan['validation']['targets'];chosen=[targets[i] for i in (0,len(targets)//2,len(targets)-1)]
        image=Image.new('RGB',((len(WEIGHTS)+1)*320,3*220),'white');draw=ImageDraw.Draw(image)
        for i,target in enumerate(chosen):
            sources=[('GT',Path(target['rgb']['path']))]+[(g,RUN/'cases'/f'{scene}__p0__{g}__normal__s42'/'images/2000'/target['image_name']) for g in WEIGHTS]
            for j,(name,path) in enumerate(sources):
                with Image.open(path) as im:im=im.convert('RGB');im.thumbnail((320,190));image.paste(im,(j*320,i*220+25))
                draw.text((j*320+4,i*220+5),name+' '+target['image_name'],fill='black')
        image.save(out/(scene+'_GS_fixed_views.png'))
    jobs=read(RUN/'control/jobs.json');actual=sum(r['elapsed_seconds'] for r in jobs if r['gpu'])
    assert actual<=CAP_SECONDS
    lines=['# 一致性权重消融：微调、全新视频与三维重建','',
        '新增 W10/W15/W20/W50 使用相同的正常＋增强拍法、全新同初始化LoRA、相同320次更新，系数分别10/15/20/50。全部在A800训练和生成，旧0/0.1/0.5/1/2/5完整冻结并另作同协议比较。',
        '每组12段全新视频、12组2000实际更新3DGS。三维模型固定取+2000，不按验证最高分选择。下面是正常拍法独立验证集表现；其他拍法另表。',
        '', '|场景|权重|修复PSNR↑|GS PSNR↑|GS SSIM↑|GS LPIPS↓|','|---|---:|---:|---:|---:|---:|']
    for pair in read(RUN/'planning/assets.json')['validation_pairs']:
        for group,w in WEIGHTS.items():
            a=next(x for x in summaries if x['pair']==pair and x['model']==group and x['mode']=='normal' and x['scope']=='generation')
            b=next(x for x in summaries if x['pair']==pair and x['model']==group and x['mode']=='normal' and x['scope']=='reconstruction')
            lines.append(f"|{pair}|{w}|{a['psnr_mean']:.5f}|{b['psnr_mean']:.5f} ± {b['psnr_std']:.5f}|{b['ssim_mean']:.6f}|{b['lpips_alex_mean']:.6f}|")
    lines += ['', '## 有证据支持什么','']
    for contrast in tuple(g+'-W10' for g in WEIGHTS if g!='W10'):
        d=[r for r in deltas if r['scope']=='reconstruction' and r['mode']=='normal' and r['contrast']==contrast]
        assert len(d)==4
        positive=sum(r['psnr']>0 and r['ssim']>=0 and r['lpips_alex']<=0 for r in d)
        lines.append(f'- {contrast}：两场景×两生成seed中，三维三指标同向改善 {positive}/4；平均PSNR差 {np.mean([r["psnr"] for r in d]):+.6f} dB。')
    lines += ['', '一致性下降必须结合真实GT准确性、纹理代理及下游GS一起解释；不因为图像更相似就宣称收益。完整数据见 sensitivity_per_camera.csv、paired_deltas.csv 和 reconstruction_per_frame.csv。',
        'W0是有拍法增强、没有一致性损失，不等于原G1。W0与原G1对比还包含A40/A800训练执行差异，只作探索性证据；本轮四组与旧同A800六系数组构成权重效应对照。',
        '一个训练seed、两个生成seed，不作统计显著结论。两个验证场景未参与这些LoRA训练，但曾用于项目开发。未读取正式测试RGB。',
        '3DGS只继续2000更新，不是完整30k；固定相机/拓扑/曝光，ATE保持不变。保留密集训练相机依赖及估计对齐误差，不以RGB提升证明几何正确。',
        f'本轮新增实际A800用量 {actual/3600:.4f} GPU小时，含全部失败及续跑。训练、生成、GS和GPU诊断逐作业明细见 runtime.json；历史费用不混入新增账本。',
        '结果固定汇报全部十系数，不自动选择“最佳”后继续搜索，不自动扩展数据或控制器。']
    (out/'REPORT.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'runtime.json',dict(actual_gpu_seconds=actual,jobs=jobs,hardware='A800',cap_gpu_seconds=CAP_SECONDS))
    write(out/'results.json',dict(status='PASS',utc=utc(),training_models=len(WEIGHTS),training_updates_each=320,new_repairs=TASK_COUNT,
        gs_cases=TASK_COUNT,gs_updates_each=2000,initial_hash=initial[0],checks=check_count,actual_gpu_seconds=actual,
        all_models_same_A800_training=True,normal_primary=True,summary=summaries))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['sensitivity','summary'],required=True);a=p.parse_args()
    if a.mode=='sensitivity':sensitivity()
    else:
        summarize()
        from .reference_comparison import combine
        combine()
