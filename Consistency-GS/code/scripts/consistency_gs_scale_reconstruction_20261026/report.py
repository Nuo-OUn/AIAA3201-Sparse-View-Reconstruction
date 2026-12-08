"""Fixed30k downstream endpoints, seed-paired comparisons and full provenance."""
import csv
import math
import numpy as np
from PIL import Image,ImageDraw
from .common import *

METRICS=('psnr','ssim','lpips_vgg')

def csv_out(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def loss_records(folder):
    merged={}
    for path in sorted(folder.glob('*.jsonl')):
        for line in path.read_text().splitlines():
            r=json.loads(line);i=r['iteration']
            assert math.isfinite(r['native_total_loss']) and math.isfinite(r['generated_weight'])
            if i==30000:assert r['generated_loss'] is None and r['generated_weight']==0
            else:
                assert r['generated_loss'] is not None and math.isfinite(r['generated_loss'])
                assert abs(r['generated_weight']-math.sin((i-7000)/23000*math.pi))<1e-10
            if i in merged:assert r==merged[i]
            merged[i]=r
    assert set(merged)==set(range(7001,30001))
    return [merged[i] for i in sorted(merged)]

def build():
    assert os.environ.get('SLURM_JOB_ID')
    verify_freeze();cases=read(RUN/'planning/cases.json');scenes=read(RUN/'planning/scenes.json')
    records=[];frames=[];receipts=[];loss_summary=[]
    for c in cases:
        out=RUN/'cases'/c['task'];done=read(out/'complete.json')
        assert done['status']=='PASS' and done['clips']==21 and done['new_optimizer_step_calls']==22999
        assert read(out/'initial_pairing.json')['parent']==scenes[c['scene']]['parent']
        assert read(out/'cold_restore_pass.json')['iteration']==7008
        assert read(out/'camera_diagnosis_v1.json')['status']=='PASS'
        checked(done['checkpoint']);receipts.append(pointer(out/'complete.json'))
        clips=list((out/'clip_receipts').glob('*.json'));assert len(clips)==21
        for path in clips:
            r=read(path);assert r['model']==c['model'];checked(r['clip'])
        # Existing native scalar stream records both losses and the global schedule.
        loss=loss_records(out/'training_logs')
        loss_summary.append(dict(task=c['task'],rows=len(loss),last_loss=loss[-1]['native_total_loss'],
                                 training_seconds=done['training_seconds'],generation_seconds=done['generation_seconds']))
        for step in (7000,17000,27000,30000):
            ev=read(out/'evaluation'/str(step)/'complete.json');rows=read(checked(ev['rows']))
            for split,m in ev['metrics'].items():
                subset=[r for r in rows if r['split']==split]
                assert len(subset)==m['frames']
                for key in METRICS:assert abs(float(np.mean([r[key] for r in subset]))-m[key])<1e-10
                records.append(dict(scene=c['scene'],model=c['model'],training_seed=c['training_seed'],generation_seed=43,
                                    iteration=step,split=split,**m))
            for r in rows:
                frames.append(dict(scene=c['scene'],model=c['model'],training_seed=c['training_seed'],generation_seed=43,
                    iteration=step,split=r['split'],camera=r['image_name'],GT_sha256=r['target']['sha256'],
                    render_path=r['render']['path'],**{k:r[k] for k in METRICS}))
    deltas=[];frame_deltas=[]
    for scene,plan in scenes.items():
        for split in plan['splits']:
            for step in (7000,17000,27000,30000):
                bymodel={r['model']:r for r in records if (r['scene'],r['split'],r['iteration'])==(scene,split,step)}
                if step==7000:
                    for r in bymodel.values():
                        for k in METRICS:assert abs(r[k]-bymodel['G0'][k])<1e-6
                for suffix in ('A','B'):
                    for base in ('G0','W0_'+suffix):
                        name='W5_'+suffix;row=dict(scene=scene,split=split,iteration=step,training_seed=bymodel[name]['training_seed'],comparison=name+'-'+base)
                        deltas.append(dict(**row,**{k:bymodel[name][k]-bymodel[base][k] for k in METRICS}))
                        left={r['camera']:r for r in frames if (r['scene'],r['split'],r['iteration'],r['model'])==(scene,split,step,name)}
                        right={r['camera']:r for r in frames if (r['scene'],r['split'],r['iteration'],r['model'])==(scene,split,step,base)}
                        assert left.keys()==right.keys()
                        for camera,r in left.items():
                            assert r['GT_sha256']==right[camera]['GT_sha256']
                            frame_deltas.append(dict(**row,camera=camera,**{k:r[k]-right[camera][k] for k in METRICS}))
    for name,rows in [('results',records),('paired_deltas',deltas),('per_frame',frames),('per_frame_deltas',frame_deltas),('runtime',loss_summary)]:
        csv_out(RUN/'report'/f'{name}.csv',rows)
    ledger=read(RUN/'control/status.json')
    write(RUN/'report/results.json',dict(status='PASS',results=records,paired_deltas=deltas,receipts=receipts,
        accounting=ledger,protocol=pointer(RUN/'protocol.json'),utc=utc()))
    lines=['# Consistency-GS 扩规模：完整30k三轮重建结果','',
        '本表是 **3DGS重建**，不是视频修复分数。共同7k，7k/17k/27k各7完整片段，各分支独立生成和优化；固定30k，不挑步数。',
        'W0为拍摄增强修复微调；W5额外加入5倍跨拍法RGB一致性，均为12场景960步端点。A/B是两个LoRA训练seed，生成与重建固定seed43。',
        'LPIPS使用VGG16 v0.1；不与历史Alex或uint8修复指标合表。','',
        '| 场景 | 模型 | 训练seed | 30k测试PSNR ↑ | SSIM ↑ | LPIPS-VGG ↓ |','|---|---|---:|---:|---:|---:|']
    for r in records:
        if r['iteration']==30000 and r['split']=='test':lines.append(f"|{r['scene']}|{r['model']}|{r['training_seed'] or '—'}|{r['psnr']:.5f}|{r['ssim']:.6f}|{r['lpips_vgg']:.6f}|")
    lines+=['','| 场景 | 配对比较 | ΔPSNR | ΔSSIM | ΔLPIPS-VGG |','|---|---|---:|---:|---:|']
    for r in deltas:
        if r['iteration']==30000 and r['split']=='test':lines.append(f"|{r['scene']}|{r['comparison']}|{r['psnr']:+.5f}|{r['ssim']:+.6f}|{r['lpips_vgg']:+.6f}|")
    primary=[r for r in deltas if r['iteration']==30000 and r['split']=='test' and '-W0_' in r['comparison']]
    wins=sum(r['psnr']>0 and r['ssim']>0 and r['lpips_vgg']<0 for r in primary)
    lines+=['',f'八个场景×训练seed配对中，W5对W0三项同时改善 {wins}/8。负结果全部保留，两个训练seed不足以宣称统计显著。',
        'kitchen/KITTI是旧开发场景；KITTI已知估计位姿误差仍存在，不能将低分全部归因于修复模型。',
        'treehill/Train未参与LoRA训练；采用已公布的密集SfM几何。重建验证集为原先固定修复相机池，测试集为除此池和8张输入外的全部相机；不按分数选图。',
        '修复生成只读取8张输入照片作为参考，不读取验证/测试RGB；测试数据仅用于固定端点评分。',
        f"实际GPU账本当前共 {ledger['actual_gpu_seconds']/3600:.4f} A800小时，含失败，完整记录见control/status.json。",
        '原生第30000步只反传无optimizer.step；每支新增22999次step调用，各参数Adam步数及全部损失另存。','']
    (RUN/'report/REPORT.zh-CN.md').write_text('\n'.join(lines),encoding='utf-8')
    for scene,plan in scenes.items():
        targets=plan['splits']['test']
        for i in sorted({0,len(targets)//2,len(targets)-1}):
            c=targets[i];labels=['GT','G0','W0_A','W5_A','W0_B','W5_B']
            images=[Image.open(c['image_path']).convert('RGB')]
            images += [Image.open(RUN/'cases'/(scene+'__'+m)/'evaluation/30000/test'/(Path(c['image_name']).stem+'.png')).convert('RGB') for m in labels[1:]]
            w,h=images[0].size;panel=Image.new('RGB',(3*w,2*(h+30)),'white');draw=ImageDraw.Draw(panel)
            for k,(im,label) in enumerate(zip(images,labels)):
                x=(k%3)*w;y=(k//3)*(h+30);panel.paste(im,(x,y+30));draw.text((x+8,y+8),label,fill='black')
            dest=RUN/'report/figures'/f'{scene}_{i}.png';dest.parent.mkdir(parents=True,exist_ok=True);panel.save(dest)
    write(RUN/'report/verification.json',dict(status='PASS',cases=20,new_optimizer_step_calls=20*22999,generated_clips=420,
        evaluations=80,per_frame_rows=len(frames),loss_rows=20*23000,full_checkpoint_clip_hashes=True,
        frozen_sources=True,exact_initial_scores=True,paired_GT_verified=True,utc=utc()))

if __name__=='__main__':build()
