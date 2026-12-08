"""Fixed ten-coefficient readout, reusing the frozen A800 reference measurements."""
import csv
from .common import *

ARCHIVED={'W0':0.,'W01':.1,'W05':.5,'W1':1.,'W2':2.,'W5':5.}
ALL_WEIGHTS={**ARCHIVED,**WEIGHTS}
def source_for(group):
    return RUN if group in WEIGHTS else HIGH_REFERENCE if group in ('W2','W5') else REFERENCE
CONTRASTS=[(g,r) for g in WEIGHTS for r in ARCHIVED]+[(g,r) for i,g in enumerate(WEIGHTS) for r in list(WEIGHTS)[:i]]

def load_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def paired_rows(new,old,scope,keys):
    """Pair physical task identity; never subtract unrelated seed/mode averages."""
    index={}
    for row in old+new:
        identity=(row['pair'],row['mode'],str(row['seed']),row['model'])
        assert identity not in index,identity
        index[identity]=row
    result=[]
    for pair,mode,seed in sorted({key[:3] for key in index}):
        for group,reference in CONTRASTS:
            a=index[pair,mode,seed,group];b=index[pair,mode,seed,reference]
            result.append(dict(scope=scope,pair=pair,mode=mode,seed=seed,contrast=group+'-'+reference,
                **{label:float(a[key])-float(b[key]) for key,label in keys}))
    return result

def combine():
    from .report import csv_write
    import numpy as np
    from PIL import Image,ImageDraw
    checked(read(RUN/'release.json')['report'])
    # Hardware, sample/noise schedule and initial LoRA are exactly the same;
    # new high weights are not independent training-seed replications.
    assert digest(RUN/'planning/schedule.json')==digest(REFERENCE/'planning/schedule.json')
    for g in WEIGHTS:
        assert read(RUN/'checks'/g/'initialization.json')['initial_hash']==read(REFERENCE/'report/results.json')['initial_hash']
    summary=sum((load_csv(root/'report/summary.csv') for root in (REFERENCE,HIGH_REFERENCE,RUN)),[])
    csv_write('all_ten_summary.csv',summary)
    newgen=load_csv(RUN/'report/generation_accuracy.csv');oldgen=load_csv(REFERENCE/'report/generation_accuracy.csv')+load_csv(HIGH_REFERENCE/'report/generation_accuracy.csv')
    def final_gs(root):
        return [r for r in load_csv(root/'report/reconstruction_all_results.csv') if r['updates']=='2000' and r['split']=='validation']
    deltas=paired_rows(newgen,oldgen,'generation',[('psnr','psnr'),('ssim','ssim'),('lpips_alex','lpips_alex')])
    deltas+=paired_rows(final_gs(RUN),final_gs(REFERENCE)+final_gs(HIGH_REFERENCE),'reconstruction',[('psnr_db','psnr'),('ssim','ssim'),('lpips_alex','lpips_alex')])
    assert len(deltas)==len(CONTRASTS)*24
    csv_write('all_ten_paired_deltas.csv',deltas)
    for scene,plan in read(RUN/'planning/scenes.json').items():
        targets=plan['validation']['targets'];chosen=[targets[i] for i in (0,len(targets)//2,len(targets)-1)]
        image=Image.new('RGB',((len(ALL_WEIGHTS)+1)*280,3*205),'white');draw=ImageDraw.Draw(image)
        for i,t in enumerate(chosen):
            sources=[('GT',Path(t['rgb']['path']))]+[(g,source_for(g)/'cases'/f'{scene}__p0__{g}__normal__s42'/'images/2000'/t['image_name']) for g in ALL_WEIGHTS]
            for j,(name,path) in enumerate(sources):
                with Image.open(path) as im:
                    im=im.convert('RGB');im.thumbnail((280,175));image.paste(im,(j*280,i*205+25))
                draw.text((j*280+3,i*205+4),name+' '+t['image_name'],fill='black')
        image.save(RUN/'report'/(scene+'_ten_weights_fixed_views.png'))
    lines=['# 一致性系数 0、0.1、0.5、1、2、5、10、15、20、50 完整对照','',
        '10、15、20、50为本轮新增；0–5引用已完成且冻结的同A800实验。全部使用相同初始LoRA、样本/噪声表、320次更新、完整新视频和2000次三维续训。',
        '先看正常拍法；所有拍法及逐生成seed差值见 all_ten_summary.csv / all_ten_paired_deltas.csv。',
        '', '|场景|系数|修复PSNR|3DGS PSNR|3DGS SSIM|3DGS LPIPS-Alex|','|---|---:|---:|---:|---:|---:|']
    for pair in read(RUN/'planning/assets.json')['validation_pairs']:
        for g,w in ALL_WEIGHTS.items():
            def select(scope):
                rows=[r for r in summary if r['scope']==scope and r['pair']==pair and r['mode']=='normal' and r['model']==g]
                assert len(rows)==1;return rows[0]
            a=select('generation');b=select('reconstruction')
            lines.append(f"|{pair}|{w:g}|{float(a['psnr_mean']):.5f}|{float(b['psnr_mean']):.5f} ± {float(b['psnr_std']):.5f}|{float(b['ssim_mean']):.6f}|{float(b['lpips_alex_mean']):.6f}|")
    lines+=['','正常拍法的下游配对结果（PSNR/SSIM升且LPIPS降才计为三指标同时改善）：']
    for g,ref in CONTRASTS:
        rows=[r for r in deltas if r['scope']=='reconstruction' and r['mode']=='normal' and r['contrast']==g+'-'+ref]
        assert len(rows)==4
        wins=sum(r['psnr']>0 and r['ssim']>=0 and r['lpips_alex']<=0 for r in rows)
        lines.append(f'- {g}−{ref}：平均PSNR {np.mean([r["psnr"] for r in rows]):+.6f} dB；三指标同时改善 {wins}/4。')
    lines+=['','这不是全局最优搜索。只有一个训练seed、两个生成seed，标准差表示生成随机性，不宣称统计显著。',
        'kitchen/KITTI未参与这些LoRA训练，但已用于项目开发；未读取测试RGB。RGB提升不能证明几何正确，2000次续训不能冒充完整30k。',
        '正常拍法、其他拍法、纹理代理和一致性须一起判断；高一致性权重也可能平滑纹理或损害修复。失败与负结果保留。',
        '旧组不重训，新组在另一次A800分配上执行；科学配置相同，节点/执行时段不同仍披露。新旧GPU账本分开。']
    output=RUN/'report/COMPARISON.zh-CN.md';output.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    result=read(RUN/'report/results.json');result['ten_weights_comparison']=pointer(output)
    result['paired_contrasts']=len(deltas);write(RUN/'report/results.json',result)
