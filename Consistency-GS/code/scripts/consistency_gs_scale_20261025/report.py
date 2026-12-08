"""All outcomes, paired seeds, VGG metrics, texture and sampling sensitivity."""
import csv,json
from collections import defaultdict
import numpy as np
from .common import *

def table(name,rows):
    assert rows
    path=RUN/'report'/name;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def sharp(x):
    return float((x[:,1:]-x[:,:-1]).abs().mean()+(x[:,:,1:]-x[:,:,:-1]).abs().mean())

def main():
    import torch
    torch.set_num_threads(4)
    from PIL import Image,ImageDraw
    from scripts.gsfixer_multimode_20261023.data_gpu import real_rgb
    out=RUN/'report';out.mkdir(exist_ok=True)
    assets=read(RUN/'planning/assets.json');tasks=read(RUN/'planning/inference.json')
    raw=[];accuracy=[];training=[];initial={};losses={};checks=0
    for g,(w,seed) in GROUPS.items():
        ep=read(RUN/'training'/g/f'endpoint_{updates():03d}.json');end=read(RUN/'training'/g/'complete.json')
        assert ep['updates']==updates() and ep['optimizer_steps']==[updates()] and end['completed_updates']==updates()
        checked(ep['checkpoint']);checked(ep['adapter'])
        init=read(RUN/'checks'/g/'initialization.json');initial[g]=init['initial_hash']
        assert init['injection']['target_count']==336
        cold=[json.loads(line) for line in (RUN/'training'/g/'cold_restores.jsonl').read_text().splitlines() if line]
        assert any(r['updates']==8 and r['exact'] for r in cold)
        rows=read(RUN/'training'/g/'loss.json');losses[g]=rows;schedule=read(RUN/'planning'/f'schedule_{seed}.json')
        assert len(rows)==len(schedule)==updates()
        for r,s in zip(rows,schedule):
            assert all(r[k]==v for k,v in s.items()) and r['optimizer_steps']==1 and r['consistency_weight']==w
            assert r['consistency_enabled']==(w>0 and r['alpha_bar']>=.25)
            assert all(np.isfinite(r[k]) for k in ('gradient_norm','repair_mean','seconds'))
            checks+=1
        training.append(dict(model=g,weight=w,training_seed=seed,updates=len(rows),
            active_consistency_updates=sum(r['consistency_enabled'] for r in rows),
            pure_update_seconds=sum(r['seconds'] for r in rows),
            repair_last20=float(np.mean([r['repair_mean'] for r in rows[-20:]])),
            consistency_raw_last20=float(np.mean([r.get('consistency_l1',0) for r in rows[-20:]])),
            consistency_weighted_last20=float(np.mean([w*r.get('consistency_l1',0) for r in rows[-20:]])),
            transformer_forwards=sum(r['transformer_forwards'] for r in rows),
            transformer_backwards=sum(r['transformer_backwards'] for r in rows)))
    assert initial['W0_A']==initial['W5_A'] and initial['W0_B']==initial['W5_B'] and initial['W0_A']!=initial['W0_B']
    table('training.csv',training)
    for task in tasks:
        d=RUN/'generation'/task['task'];rec=read(d/'complete.json')
        assert rec['status']=='PASS' and rec['steps']==50 and rec['identity']['task']==task
        for key in ('cache','metrics','video'):checked(rec[key])
        if task['model']!='G0':assert rec['identity']['adapter']==read(RUN/'training'/task['model']/f'endpoint_{updates():03d}.json')['adapter']
        plan=read(RUN/'planning/pairs'/f'{task["pair"]}.json');common=set(plan['common_internal_ids'])
        rows=read(d/'metrics.json')['rows'];assert len(rows)==47
        selected=[r for r in rows if r['camera_id'] in common];assert len(selected)==len(common)
        raw.extend([{**task,**r,'common_all_modes':r['camera_id'] in common} for r in rows])
        accuracy.append({**task,'n_common':len(common),**{k:float(np.mean([r[k] for r in selected])) for k in ('psnr','ssim','lpips_vgg')}})
    assert len(accuracy)==120
    table('generation_per_camera.csv',raw);table('generation_accuracy.csv',accuracy)
    deltas=[];summary=[]
    for pair in assets['validation_pairs']:
        for mode in ('normal','reverse','nonuniform'):
            for g in ['G0']+list(GROUPS):
                r=[v for v in accuracy if v['pair']==pair and v['mode']==mode and v['model']==g];assert len(r)==2
                summary.append(dict(pair=pair,split='locked_new_scene' if pair.startswith(('treehill','tandt_train')) else 'previous_development',
                    model=g,training_seed=GROUPS[g][1] if g in GROUPS else None,mode=mode,
                    **{k:float(np.mean([v[k] for v in r])) for k in ('psnr','ssim','lpips_vgg')}))
            for seed in GEN_SEEDS:
                rows={r['model']:r for r in accuracy if r['pair']==pair and r['mode']==mode and r['seed']==seed}
                for g,ref in [('W5_A','W0_A'),('W5_B','W0_B'),('W0_A','G0'),('W5_A','G0'),('W0_B','G0'),('W5_B','G0')]:
                    deltas.append(dict(pair=pair,mode=mode,generation_seed=seed,training_seed=GROUPS[g][1],contrast=g+'-'+ref,
                        **{k:rows[g][k]-rows[ref][k] for k in ('psnr','ssim','lpips_vgg')}))
    table('summary.csv',summary);table('paired_deltas.csv',deltas)
    sensitivity=[];seedvariation=[];imageindex=[]
    for pair in assets['validation_pairs']:
        plan=read(RUN/'planning/pairs'/f'{pair}.json');common=sorted(plan['common_internal_ids']);chosen=[common[i] for i in sorted({0,len(common)//2,len(common)-1})]
        for g in ['G0']+list(GROUPS):
            packs={}
            for mode in ('normal','reverse','nonuniform'):
                for seed in GEN_SEEDS:
                    task=f'{pair}__{g}__{mode}__s{seed}'
                    p=torch.load(checked(read(RUN/'generation'/task/'complete.json')['cache']),map_location='cpu',weights_only=False)
                    assert len(set(p['camera_ids']))==49
                    packs[mode,seed]=(p['rgb_uint8'].float().permute(0,3,1,2)/255.,p['camera_ids'])
            for seed in GEN_SEEDS:
                x,ids=packs['normal',seed]
                for mode in ('reverse','nonuniform'):
                    y,jds=packs[mode,seed]
                    for cam in common:
                        a,b=x[ids.index(cam)],y[jds.index(cam)]
                        sensitivity.append(dict(pair=pair,model=g,training_seed=GROUPS[g][1] if g in GROUPS else None,
                            generation_seed=seed,mode=mode,camera_id=cam,rgb_l1=float((a-b).abs().mean()),
                            normal_sharpness=sharp(a),altered_sharpness=sharp(b)))
            for mode in ('normal','reverse','nonuniform'):
                x,ids=packs[mode,GEN_SEEDS[0]];y,jds=packs[mode,GEN_SEEDS[1]]
                for cam in common:seedvariation.append(dict(pair=pair,model=g,mode=mode,camera_id=cam,
                    rgb_l1=float((x[ids.index(cam)]-y[jds.index(cam)]).abs().mean())))
            rgb,ids=packs['normal',42]
            for k,cam in enumerate(chosen):
                path=out/'images'/pair/f'{k:02d}_{g}.png';path.parent.mkdir(parents=True,exist_ok=True)
                Image.fromarray((rgb[ids.index(cam)].permute(1,2,0).numpy()*255).round().astype(np.uint8)).save(path)
                imageindex.append(dict(pair=pair,camera_id=cam,mode='normal',model=g,generation_seed=42,path=str(path)))
            del packs,rgb
        frames=plan['modes']['normal'];control=torch.load(checked(read(folder(pair,'normal')/'render.json')['control']),map_location='cpu',weights_only=False)
        for k,cam in enumerate(chosen):
            i=[f['camera_id'] for f in frames].index(cam)
            for name,img in [('GT',real_rgb(frames[i])),('input',control['control_rgb'][i])]:
                path=out/'images'/pair/f'{k:02d}_{name}.png';Image.fromarray((img.permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8)).save(path)
                imageindex.append(dict(pair=pair,camera_id=cam,mode='normal',model=name,generation_seed=None,path=str(path)))
        panel=Image.new('RGB',(7*320,len(chosen)*240),'white');draw=ImageDraw.Draw(panel)
        for k in range(len(chosen)):
            for j,g in enumerate(['GT','input','G0']+list(GROUPS)):
                with Image.open(out/'images'/pair/f'{k:02d}_{g}.png') as im:panel.paste(im.resize((320,213)),(320*j,k*240+25))
                draw.text((320*j+5,k*240+5),g,fill='black')
        panel.save(out/f'{pair}_fixed_views.png')
    table('sensitivity_per_camera.csv',sensitivity);table('generation_seed_variation.csv',seedvariation);table('image_index.csv',imageindex)
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for g,rows in losses.items():
        x=[r['update'] for r in rows];axes[0].plot(x,[r['repair_mean'] for r in rows],alpha=.5,label=g)
        axes[1].plot(x,[r.get('consistency_l1',0)*WEIGHTS[g] for r in rows],alpha=.5,label=g)
    axes[0].set_title('Repair loss');axes[1].set_title('Weighted RGB consistency');axes[0].legend();fig.tight_layout();fig.savefig(out/'loss.png',dpi=160);plt.close(fig)
    jobs=read(RUN/'control/jobs.json');actual=sum(r.get('elapsed_seconds',0) for r in jobs if r['gpu'])
    assert actual<=CAP_SECONDS
    lines=['# Consistency-GS 扩规模结果','',
        '12 个训练场景、48 对真实照片序列；W0/W5 各两个配对训练 seed，每模型固定 960 次更新。W0 有拍法增强，没有一致性项；没有任何感知训练损失。',
        '以下统一从本轮 uint8 输出计算 PSNR/SSIM/LPIPS-VGG v0.1，不与旧 LPIPS-Alex 或 floatRGB 表混用。正常拍法单独比较；完整拍法、逐相机、逐 seed 结果另附。',
        '', '|场景|模型|训练seed|PSNR ↑|SSIM ↑|LPIPS-VGG ↓|','|---|---|---:|---:|---:|---:|']
    for r in summary:
        if r['mode']=='normal':lines.append(f"|{r['pair']}|{r['model']}|{r['training_seed'] or '—'}|{r['psnr']:.4f}|{r['ssim']:.5f}|{r['lpips_vgg']:.5f}|")
    lines+=['','## 配对结论','']
    for pair in assets['validation_pairs']:
        for label in ('A','B'):
            rows=[r for r in deltas if r['pair']==pair and r['mode']=='normal' and r['contrast']==f'W5_{label}-W0_{label}']
            d={k:float(np.mean([r[k] for r in rows])) for k in ('psnr','ssim','lpips_vgg')}
            lines.append(f"- {pair} / 训练seed {label}：W5−W0，PSNR {d['psnr']:+.5f} dB，SSIM {d['ssim']:+.6f}，LPIPS-VGG {d['lpips_vgg']:+.6f}。")
    lines+=['','## 解释边界','',
        'treehill 与 tandt_train 在本轮方法及路径冻结前被划为保留评价场景；kitchen/KITTI 仍是历史开发场景，不冒称全新测试。两个训练seed分别报告，两个生成seed不是更多独立训练。',
        '新增数据是按位姿与SfM共同可见点构造的静态多视图路径，不是文件名原始采集时间顺序。反向和非均匀采样都在同一固定路径内进行，没有用RGB插值造GT。',
        '新场景使用发布者密集SfM相机与几何初始化；点颜色只从八张稀疏输入重新提取。此设置不验证稀疏图像独立恢复位姿的能力。旧KITTI估计相机误差依然存在，不通过选分修改。',
        '本轮不区分更多场景和更多更新各自的贡献，不做一致性权重搜索；未进行下游3DGS收益评价，更不是完整30k比较。PSNR改善不能直接证明几何正确。',
        f'累计A800 {actual/3600:.4f} GPU小时（含准备、失败与完整续跑）。逐作业账本见 runtime.json。报告保留全部负结果，不自动进入30k。']
    (out/'REPORT.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(out/'runtime.json',dict(actual_gpu_seconds=actual,jobs=jobs,cap_gpu_seconds=CAP_SECONDS))
    write(out/'results.json',dict(status='PASS',utc=utc(),training_models=4,updates_each=960,training_scenes=12,
        new_repairs=120,metric='LPIPS-VGG0.1',checks=checks,initial_hashes=initial,summary=summary,actual_gpu_seconds=actual,no_downstream_GS=True))

if __name__=='__main__':main()
