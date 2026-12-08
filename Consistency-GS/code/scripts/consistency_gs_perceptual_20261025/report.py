"""Repair accuracy, cross-mode sensitivity and generation-seed variation, no GS."""
import argparse,csv,json
import numpy as np
from .common import *

def csv_write(name,rows):
    path=RUN/'report'/name;path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def references():
    return {g:(OLD/'a800_evaluation_v1' if g=='G0' else REFERENCE) for g in ('G0','W0','W1')}

def sensitivity():
    import torch
    from .contracts import common_indices
    from .metrics import Metric,sharpness
    allocated();metric=Metric();rows=[];seed_rows=[]
    roots={**references(),**{g:RUN for g in GROUPS}}
    for pair in read(RUN/'planning/assets.json')['validation_pairs']:
        for group,root in roots.items():
            def load(mode,seed):
                r=read(root/'generation'/f'{pair}__{group}__{mode}__s{seed}'/'complete.json')
                data=torch.load(checked(r['cache']),map_location='cpu',weights_only=False)
                return data['rgb_uint8'].float().permute(0,3,1,2)/255.,data['camera_ids']
            for seed in GEN_SEEDS:
                a,ia=load('normal',seed)
                for mode in ('reverse','nonuniform'):
                    b,ib=load(mode,seed);x,y,ids=common_indices(ia,ib)
                    for i,j,camera in zip(x,y,ids):
                        rows.append(dict(pair=pair,model=group,training_seed=GROUPS[group]['seed'] if group in GROUPS else None,
                            generation_seed=seed,mode=mode,camera_id=camera,rgb_l1=float((a[i]-b[j]).abs().mean()),
                            normal_sharpness=sharpness(a[i]),altered_sharpness=sharpness(b[j]),**metric(a[i],b[j])))
            for mode in ('normal','reverse','nonuniform'):
                a,ia=load(mode,42);b,ib=load(mode,2026);assert ia==ib
                for i,camera in enumerate(ia[1:-1],1):seed_rows.append(dict(pair=pair,model=group,mode=mode,camera_id=camera,
                    seed_a=42,seed_b=2026,rgb_l1=float((a[i]-b[i]).abs().mean()),**metric(a[i],b[i])))
    csv_write('sensitivity_per_camera.csv',rows);csv_write('generation_seed_variation.csv',seed_rows)
    write(RUN/'report/sensitivity_complete.json',dict(status='PASS',rows=len(rows),seed_rows=len(seed_rows),
        artifacts=[pointer(RUN/'report'/x) for x in ('sensitivity_per_camera.csv','generation_seed_variation.csv')]))

def summarize():
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image,ImageDraw
    from scripts.gsfixer_multimode_20261023.data_gpu import real_rgb
    out=RUN/'report';out.mkdir(exist_ok=True)
    mu=read(RUN/'calibration/mu.json');assert mu['status']=='PASS' and len(mu['probes'])==4
    initials={};loss_rows=[];train=[];endpoints={}
    for group,config in GROUPS.items():
        train_dir=RUN/'training'/group;end=read(train_dir/'endpoint_320.json');endpoints[group]=end
        assert end['updates']==320 and end['optimizer_steps']==[320]
        checked(end['adapter']);checked(end['checkpoint'])
        init=read(RUN/'checks'/group/'initialization.json');initials[group]=init['initial_hash']
        assert init['seed']==config['seed'] and init['mu']==mu['mu'] and init['injection']['target_count']==336
        gate=read(RUN/'checks'/group/'gradient_gate.json');assert gate['status']=='PASS'
        assert gate['perceptual']['gradient_norm']>0 and (gate['consistency']['gradient_norm']>0)==bool(config['weight'])
        cold=[json.loads(x) for x in (train_dir/'cold_restores.jsonl').read_text().splitlines()]
        assert any(x['updates']==8 and x['exact'] for x in cold)
        records=read(train_dir/'loss.json');schedule=read(schedule_path(group));assert len(records)==320
        for r,s in zip(records,schedule):
            assert all(r[k]==v for k,v in s.items()) and r['optimizer_steps']==1 and r['mu']==mu['mu']
            assert r['perceptual_enabled']==(r['alpha_bar']>=.25)
            assert r['consistency_enabled']==(config['weight']>0 and r['alpha_bar']>=.25)
            assert all(np.isfinite(r[k]) for k in ('repair_mean','gradient_norm','seconds'))
            loss_rows.append(dict(model=group,**r))
        train.append(dict(model=group,training_seed=config['seed'],updates=320,mu=mu['mu'],
            perceptual_active=sum(r['perceptual_enabled'] for r in records),consistency_active=sum(r['consistency_enabled'] for r in records),
            transformer_forwards=sum(r['transformer_forwards'] for r in records),transformer_backwards=sum(r['transformer_backwards'] for r in records),
            pure_update_seconds=sum(r['seconds'] for r in records),repair_last20=np.mean([r['repair_mean'] for r in records[-20:]])))
    assert initials['P0A']==initials['P1A'] and initials['P0B']==initials['P1B'] and initials['P0A']!=initials['P0B']
    assert initials['P0A']==read(REFERENCE/'report/results.json')['initial_hash']
    csv_write('training.csv',train);csv_write('loss_per_update.csv',loss_rows)
    values=[];frames=[];roots={**references(),**{g:RUN for g in GROUPS}}
    for group,root in roots.items():
        for pair in read(RUN/'planning/assets.json')['validation_pairs']:
            plan=read(RUN/'planning/pairs'/f'{pair}.json');common=set(plan['common_internal_ids'])
            for mode in ('normal','reverse','nonuniform'):
                for seed in GEN_SEEDS:
                    path=root/'generation'/f'{pair}__{group}__{mode}__s{seed}';receipt=read(path/'complete.json')
                    assert receipt['status']=='PASS' and receipt['steps']==50
                    for k in ('cache','metrics','video'):checked(receipt[k])
                    if group in GROUPS:assert receipt['identity']['adapter']==endpoints[group]['adapter']
                    rows=read(path/'metrics.json')['rows'];assert len(rows)==47
                    identity=dict(pair=pair,model=group,mode=mode,generation_seed=seed,
                        training_seed=GROUPS[group]['seed'] if group in GROUPS else 20261023 if group!='G0' else None,
                        replicate=GROUPS[group]['replicate'] if group in GROUPS else 'historical',source=str(path),
                        inference_hardware='A40' if group in GROUPS else 'A800')
                    frames += [dict(**identity,**r,common_all_modes=r['camera_id'] in common) for r in rows]
                    chosen=[r for r in rows if r['camera_id'] in common];assert len(chosen)==len(common)
                    values.append(dict(**identity,**{k:float(np.mean([r[k] for r in chosen])) for k in ('psnr','ssim','lpips_alex')}))
    csv_write('accuracy_per_camera.csv',frames);csv_write('accuracy_per_video.csv',values)
    contrasts=[('P1A','P0A'),('P1B','P0B'),('P0A','W0'),('P1A','W1'),('P0B','W0'),('P1B','W1')]
    deltas=[];frame_deltas=[]
    for pair in read(RUN/'planning/assets.json')['validation_pairs']:
        for mode in ('normal','reverse','nonuniform'):
            for seed in GEN_SEEDS:
                idx={r['model']:r for r in values if r['pair']==pair and r['mode']==mode and r['generation_seed']==seed}
                for g,b in contrasts:
                    info=dict(pair=pair,mode=mode,generation_seed=seed,contrast=g+'-'+b,training_seed=GROUPS[g]['seed'],
                        paired_training_seed=not(g.endswith('B') and b.startswith('W')),
                        same_inference_hardware=b in GROUPS)
                    deltas.append(dict(**info,**{k:idx[g][k]-idx[b][k] for k in ('psnr','ssim','lpips_alex')}))
                    def fidx(m):return {r['camera_id']:r for r in frames if r['pair']==pair and r['mode']==mode and r['generation_seed']==seed and r['model']==m}
                    aa,bb=fidx(g),fidx(b);assert set(aa)==set(bb)
                    for camera in aa:frame_deltas.append(dict(**info,camera_id=camera,**{k:aa[camera][k]-bb[camera][k] for k in ('psnr','ssim','lpips_alex')}))
    csv_write('paired_deltas.csv',deltas);csv_write('paired_frame_deltas.csv',frame_deltas)
    summary=[]
    for pair in read(RUN/'planning/assets.json')['validation_pairs']:
        for mode in ('normal','reverse','nonuniform'):
            for group in roots:
                a=[v for v in values if v['pair']==pair and v['mode']==mode and v['model']==group];assert len(a)==2
                summary.append(dict(pair=pair,mode=mode,model=group,training_seed=a[0]['training_seed'],
                    **{k+suffix:float(fn([r[k] for r in a])) for k in ('psnr','ssim','lpips_alex') for suffix,fn in [('_mean',np.mean),('_std',lambda x:np.std(x,ddof=1))]}))
    csv_write('summary.csv',summary)
    fig,axs=plt.subplots(1,3,figsize=(15,4))
    for group in GROUPS:
        rows=[r for r in loss_rows if r['model']==group]
        for ax,key in zip(axs,('repair_mean','perceptual_weighted','consistency_weighted')):
            data=[r for r in rows if r.get(key) is not None];ax.plot([r['update'] for r in data],[r[key] for r in data],label=group,alpha=.75);ax.set_title(key)
    axs[0].legend();fig.tight_layout();fig.savefig(out/'loss_curves.png',dpi=150);plt.close(fig)
    # Fixed common physical cameras; never choose by improvement.
    for pair in read(RUN/'planning/assets.json')['validation_pairs']:
        plan=read(RUN/'planning/pairs'/f'{pair}.json');cams=plan['modes']['normal']
        common=[i for i,c in enumerate(cams) if c['camera_id'] in set(plan['common_internal_ids'])]
        selected=[common[i] for i in (0,len(common)//2,len(common)-1)]
        control=torch.load(checked(read(folder(pair,'normal')/'render.json')['control']),map_location='cpu',weights_only=False)['control_rgb']
        for rep in ('A','B'):
            for seed in GEN_SEEDS:
                labels=['W0','W1','P0'+rep,'P1'+rep];cache={}
                for g in labels:
                    rec=read(roots[g]/'generation'/f'{pair}__{g}__normal__s{seed}'/'complete.json')
                    cache[g]=torch.load(checked(rec['cache']),map_location='cpu',weights_only=False)['rgb_uint8']
                image=Image.new('RGB',(6*280,3*210),'white');draw=ImageDraw.Draw(image)
                for row,i in enumerate(selected):
                    images=[('GT',(real_rgb(cams[i]).permute(1,2,0)*255).round().to(torch.uint8)),('input',(control[i].permute(1,2,0)*255).round().to(torch.uint8))]+[(g,cache[g][i]) for g in labels]
                    for col,(name,pixels) in enumerate(images):
                        im=Image.fromarray(pixels.numpy());im.thumbnail((280,180));image.paste(im,(col*280,row*210+25))
                        draw.text((col*280+3,row*210+3),name+' '+cams[i]['camera_id'].split('/')[-1],fill='black')
                image.save(out/f'{pair}_{rep}_seed{seed}_fixed.png')
    jobs=read(RUN/'control/jobs.json');gpu_jobs=[r for r in jobs if r['gpu']]
    costs={hw:sum(r.get('elapsed_seconds',0) for r in gpu_jobs if r['gpu_type']==hw) for hw in ('A800','A40')}
    assert sum(costs.values())<=CAP_SECONDS
    lines=['# Consistency-GS：GT感知监督与跨拍法一致性','',f"固定 μ={mu['mu']:.8g}，四个训练场景的初始化梯度校准后冻结；没有根据验证成绩调参。",'',
        '四个模型各320更新、同seed内初始化/样本/噪声一致，A精确继承旧采样与初始化，B为独立训练seed20261025。新48视频全部在单A40生成；历史G0/W0/W1来自A800，硬件执行差异须保留。',
        '训练目标是原paired denoising + GT VGG16多层L1 +（仅P1）原RGB一致性。所有指标来自相同物理相机真实GT；正常拍法单列。',
        '', '|开发场景|训练seed|模型|正常PSNR↑|正常SSIM↑|正常LPIPS↓|','|---|---|---|---:|---:|---:|']
    for r in summary:
        if r['mode']=='normal':lines.append(f"|{r['pair']}|{r['training_seed']}|{r['model']}|{r['psnr_mean']:.6f}|{r['ssim_mean']:.6f}|{r['lpips_alex_mean']:.6f}|")
    lines+=['','## 五个问题的实测证据','']
    for g,b in contrasts:
        rows=[r for r in deltas if r['contrast']==g+'-'+b and r['mode']=='normal'];assert len(rows)==4
        wins=sum(r['lpips_alex']<0 and r['psnr']>0 and r['ssim']>=0 for r in rows)
        lines.append(f"- {g}−{b}：两场景×两生成seed，平均PSNR {np.mean([r['psnr'] for r in rows]):+.6f}，SSIM {np.mean([r['ssim'] for r in rows]):+.6f}，LPIPS {np.mean([r['lpips_alex'] for r in rows]):+.6f}；三指标同时改善 {wins}/4。")
    lines+=['','感知监督是否缓解LPIPS：看P0A−W0及P1A−W1；一致性独立作用：分别看P1A−P0A、P1B−P0B。只有两训练seed方向一致且正常拍法不退化时，才有跨seed复现证据。',
        '拍法稳定性及同拍法换生成seed的波动分别见sensitivity_per_camera.csv、generation_seed_variation.csv，使用已有无损uint8缓存；GT准确性沿用各视频保存的floatRGB指标，两种评价对象分开。一致性变好不能替代GT准确性。固定图同时展示GT、缺陷、W0、W1、P0、P1，保留退化。',
        'kitchen/KITTI已经用于项目开发和权重选择；均非全新独立测试。KITTI原估计轨迹约17.34m/22.60度误差及密集训练相机依赖仍在；CPU坐标转换与独立渲染已检查，不能把低分直接归因于修复模型。',
        'B与历史W0/W1不构成训练初始化/序列严格配对；历史与新生成的GPU型号也不同。两个生成seed不能当两个训练seed。room未用于本轮μ或方法选择，但此前已有基线测试。',
        '本轮没有3DGS优化或30k结果；只在P1对P0有一致增量且相对W1缓解LPIPS退化时建议后续锁定方法的重建验证，不自动启动。',
        f"实际A800 {costs['A800']/3600:.4f} GPUh，A40 {costs['A40']/3600:.4f} GPUh，失败和断点续跑均计入；不是硬件等效算力。"]
    (out/'REPORT.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'runtime.json',dict(gpu_seconds_by_hardware=costs,jobs=jobs,cap_seconds=CAP_SECONDS))
    write(out/'results.json',dict(status='PASS',training_models=4,updates_each=320,new_repairs=48,no_gs=True,mu=mu['mu'],
        seeds={'A':20261023,'B':20261025},initials=initials,metric_rows=len(frames),new_metric_rows=sum(r['model'] in GROUPS for r in frames),
        loss_rows=len(loss_rows),gpu_seconds_by_hardware=costs,summary=summary,paired_deltas=len(deltas)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['sensitivity','summary'],required=True);a=p.parse_args()
    sensitivity() if a.mode=='sensitivity' else summarize()
