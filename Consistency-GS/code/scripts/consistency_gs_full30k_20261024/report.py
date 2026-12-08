"""All nine fixed endpoints and both negative and positive paired differences."""
import csv
import numpy as np
from PIL import Image,ImageDraw
from .common import *

def build():
    verify_freeze();cases=read(RUN/'planning/cases.json');scenes=read(RUN/'planning/scenes.json')
    records=[];artifacts=[]
    for c in cases:
        out=RUN/'cases'/c['task'];done=read(out/'complete.json')
        assert done['status']=='PASS' and done['clips']==21 and done['new_optimizer_step_calls']==22999
        assert read(out/'initial_pairing.json')['parent']==scenes[c['scene']]['parent']
        assert read(out/'cold_restore_pass.json')['iteration']==7008
        checked(done['checkpoint']);artifacts.append(pointer(out/'complete.json'))
        clips=list((out/'clip_receipts').glob('*.json'));assert len(clips)==21
        for clip in clips:
            rec=read(clip);checked(rec['clip']);assert rec['model']==c['model']
        for step in (7000,17000,27000,30000):
            ev=read(out/'evaluation'/str(step)/'complete.json');rows=read(checked(ev['rows']))
            for split,m in ev['metrics'].items():
                subset=[r for r in rows if r['split']==split]
                assert len(subset)==m['frames']
                for key in ('psnr','ssim','lpips_alex'):assert abs(np.mean([r[key] for r in subset])-m[key])<1e-10
                records.append(dict(scene=c['scene'],model=c['model'],iteration=step,split=split,**m))
    differences=[]
    for scene in scenes:
        for split in scenes[scene]['splits']:
            for step in (7000,17000,27000,30000):
                selected={r['model']:r for r in records if r['scene']==scene and r['split']==split and r['iteration']==step}
                for base in ('G0','W0'):
                    differences.append(dict(scene=scene,split=split,iteration=step,comparison='W1-'+base,
                      **{k:selected['W1'][k]-selected[base][k] for k in ('psnr','ssim','lpips_alex')}))
    write(RUN/'report/results.json',dict(status='PASS',results=records,paired_deltas=differences,source_receipts=artifacts,
         protocol=pointer(RUN/'protocol.json'),accounting=read(RUN/'control/status.json'),single_seed=True,utc=utc()))
    with (RUN/'report/results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    lines=['# Consistency-GS 完整三轮重建验证','','固定 30k 终态；每个分支由共同 7k 恢复，三轮共21个49帧修复片段。',
      'G0为原版；W0/W1为上一轮320步端点。每条新增22999次 optimizer.step 调用；增密换参可能使部分调用无梯度，实际分组 Adam 计数另存于 complete.json。原生第30000步只反传、不更新。','',
      '| 场景 | 模型 | 测试 PSNR ↑ | SSIM ↑ | LPIPS-Alex ↓ |','|---|---|---:|---:|---:|']
    for r in records:
        if r['iteration']==30000 and r['split']=='test':lines.append(f"|{r['scene']}|{r['model']}|{r['psnr']:.4f}|{r['ssim']:.5f}|{r['lpips_alex']:.5f}|")
    lines+=['','| 场景 | 对比 | ΔPSNR | ΔSSIM | ΔLPIPS |','|---|---|---:|---:|---:|']
    for r in differences:
        if r['iteration']==30000 and r['split']=='test':lines.append(f"|{r['scene']}|{r['comparison']}|{r['psnr']:+.5f}|{r['ssim']:+.6f}|{r['lpips_alex']:+.6f}|")
    wins=[r for r in differences if r['iteration']==30000 and r['split']=='test' and r['psnr']>0 and r['ssim']>0 and r['lpips_alex']<0]
    lines+=['',f'六个场景内配对比较中，三项指标同时改善的有 {len(wins)}/6 个。所有负结果完整保留。',
      'kitchen/KITTI 是已用于开发的场景；room 未参与 Consistency-GS 微调和权重选择，但曾用于 GSFixer 基线。',
      'room 为已知稠密 SfM 位姿和公开 fallback6；与项目估计位姿分开解释，不声称完全复现论文划分。',
      'KITTI 的参考矩阵有限精度、训练相机对齐残差及独立坐标/渲染核验见 planning/camera_audit.json 和各案例 camera_gate.json。',
      '单个训练种子与生成种子，不做统计显著性声明。中间17k/27k结果不用于选择模型。',
      '逐帧结果、训练loss、全状态、21片段及独立验证收据均保留在 cases/。GPU分项账本见 control/status.json。','']
    (RUN/'report/REPORT.zh-CN.md').write_text('\n'.join(lines),encoding='utf-8')
    for scene,plan in scenes.items():
        targets=plan['splits']['test']
        for index in (0,len(targets)//2,len(targets)-1):
            c=targets[index];images=[Image.open(c['image_path']).convert('RGB')]
            images += [Image.open(RUN/'cases'/(scene+'__'+m)/'evaluation/30000/test'/c['image_name']).convert('RGB') for m in ('G0','W0','W1')]
            w,h=images[0].size;panel=Image.new('RGB',(w*4,h+32),'white');draw=ImageDraw.Draw(panel)
            for i,(im,label) in enumerate(zip(images,['GT','G0','W0','W1'])):panel.paste(im,(i*w,32));draw.text((i*w+8,8),label,fill='black')
            dest=RUN/'report/figures'/f'{scene}_{index}.png';dest.parent.mkdir(parents=True,exist_ok=True);panel.save(dest)
    write(RUN/'report/verification.json',dict(status='PASS',cases=9,new_optimizer_step_calls=9*22999,generated_clips=189,
          evaluations=36,freeze_verified=True,full_checkpoint_and_clip_hashes_checked=True,utc=utc()))

if __name__=='__main__':build()
