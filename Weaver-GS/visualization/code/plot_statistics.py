"""Scene-paired figures. Bootstrap resamples scenes, never individual frames."""
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from figure_common import COLORS, DATA, NAMES, bootstrap_mean, gate, load_json, plt, save, source_path

def scorer_figures():
    meta=load_json(DATA/'visual_diagnostics_complete.json')
    df=pd.read_csv(source_path(meta['per_frame']))
    assert len(df)==189*47*7 and df.scene.nunique()==21
    methods=['Normal','Random','PRIQA','CrossScore','QSS','Oracle']
    fields=['psnr','ssim','lpips','rgb_mae','official_regret','official_E','top1']
    scene=df.groupby(['method','scene'])[fields].mean()
    summary=scene.groupby('method').mean();summary.to_csv(DATA/'selector_scene_equal_means.csv',float_format='%.12g')
    grouped=df.groupby(['method','view','stage','scene'])[fields].mean().reset_index()
    grouped.to_csv(DATA/'selector_scene_view_stage_means.csv',index=False,float_format='%.12g')
    paired=[]
    fig=plt.figure(figsize=(7.2,5.8));gs=fig.add_gridspec(2,3,height_ratios=[1.35,1],hspace=.62,wspace=.28)
    configs=[('psnr',1,'PSNR gain (dB)'),('lpips',-1,'LPIPS reduction'),('official_regret',-1,'Regret reduction (E)')]
    for col,(field,direction,title) in enumerate(configs):
        ax=fig.add_subplot(gs[0,col]);ax.axvline(0,color='#89959D',lw=.8,ls='--',zorder=0)
        for i,m in enumerate(methods):
            vals=direction*(scene.loc[m][field]-scene.loc['Random'][field])
            mean,lo,hi=bootstrap_mean(vals.values)
            y=len(methods)-1-i
            ax.plot([lo,hi],[y,y],color=COLORS[m],lw=2,alpha=.65)
            ax.scatter(mean,y,s=40 if m=='QSS' else 25,color=COLORS[m],marker='D' if m=='QSS' else 'o',zorder=4)
            paired.append(dict(method=m,metric=field,mean=mean,ci_low=lo,ci_high=hi,scenes=21,positive_is_better=True))
        ax.set_yticks(range(6),[NAMES[m] for m in methods[::-1]] if col==0 else ['']*6)
        ax.set_xlabel(title);ax.set_ylim(-.6,5.6);ax.grid(axis='x',alpha=.15)
        ax.set_title(chr(97+col)+')  '+title.split(' (')[0],loc='left',fontweight='bold',pad=10)
    # Percent of oracle headroom captured, using the SAME official composite E.
    base=grouped[grouped.method=='Random'].groupby(['view','stage']).official_regret.mean()
    for col,m in enumerate(['PRIQA','CrossScore','QSS']):
        ax=fig.add_subplot(gs[1,col]);current=grouped[grouped.method==m].groupby(['view','stage']).official_regret.mean()
        values=(100*(1-current/base)).unstack('stage').reindex(index=[3,6,9],columns=[7000,17000,27000]).values
        im=ax.imshow(values,cmap='YlGnBu',vmin=0,vmax=100,aspect='auto')
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{values[i,j]:.1f}%',ha='center',va='center',fontsize=8,color='white' if values[i,j]>65 else '#233943')
        ax.set_xticks(range(3),['7k','17k','27k']);ax.set_yticks(range(3),['3 views','6 views','9 views'] if col==0 else ['']*3)
        ax.set_title(chr(100+col)+')  '+NAMES[m],loc='left',fontweight='bold',pad=8)
        ax.set_xlabel('Degradation stage')
    fig.text(.125,.985,'Image selection on exact-GT validation candidates',fontsize=12,fontweight='bold',va='top')
    fig.text(.125,.936,'Paired with exact random expectation  |  21 scenes  |  8,883 targets',fontsize=8,color='#60717B')
    fig.text(.125,.435,'Oracle headroom recovered (%)',fontsize=9,fontweight='bold')
    fig.text(.125,.015,'Intervals: 95% scene bootstrap. Oracle is an offline image-selection reference, not a 3D upper bound.',fontsize=7,color='#60717B')
    save(fig,'04_selector_effectiveness','selector_effectiveness')
    pd.DataFrame(paired).to_csv(DATA/'selector_paired_bootstrap.csv',index=False,float_format='%.12g')
    # Absolute quality by sparsity and stage; no conflation with reconstruction.
    fig,axs=plt.subplots(2,3,figsize=(7.2,5.0));fig.subplots_adjust(wspace=.4,hspace=.65,top=.85,bottom=.18)
    for row,(dimension,levels) in enumerate([('view',[3,6,9]),('stage',[7000,17000,27000])]):
        for col,(metric,label) in enumerate([('rgb_mae','Selected RGB MAE'),('lpips','Selected LPIPS'),('official_regret','Composite regret')]):
            ax=axs[row,col]
            for m in methods:
                vals=df[df.method==m].groupby([dimension,'scene'])[metric].mean().groupby(dimension).mean().reindex(levels)
                ax.plot(range(3),vals,'o-',ms=3,lw=1.1,color=COLORS[m],label=NAMES[m])
            ax.set_xticks(range(3),[str(v) for v in levels] if dimension=='view' else ['7k','17k','27k'])
            ax.set_xlabel('Input views' if dimension=='view' else 'Degradation stage');ax.set_ylabel(label);ax.grid(alpha=.15)
    fig.suptitle('Selection quality across sparsity and degradation',x=.08,ha='left',fontsize=11,fontweight='bold')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.005))
    save(fig,'04_selector_effectiveness','selector_breakdown')
    # Original label-based Top-1 is intentionally named separately.
    top=df.groupby(['method','scene']).top1.mean().groupby('method').mean().reindex(methods)
    fig,ax=plt.subplots(figsize=(6.1,2.75));fig.subplots_adjust(bottom=.29,top=.76)
    bars=ax.bar(range(6),top.values*100,color=[COLORS[m] for m in methods],width=.65)
    ax.set_ylim(0,105);ax.set_xticks(range(6),[NAMES[m] for m in methods],rotation=12,ha='right');ax.set_ylabel('Top-1 (%)');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8)
    fig.suptitle('Top-1 under the original frozen training target',fontsize=10,fontweight='bold')
    fig.text(.125,.865,'GT oracle selects by official E; its choice can differ from the original training-E optimum.',fontsize=6.8,color='#60717B')
    save(fig,'04_selector_effectiveness','selector_training_target_top1')

def paired_scene_gains(rows):
    """Compute improvement over each baseline, pairing all metrics by scene ID."""
    comparisons = []
    for dataset in ['DL3DV', 'mipnerf360', 'nerfbusters']:
        baselines = ['W0_Normal', 'Random_Frame'] if dataset == 'DL3DV' else ['W0_Normal']
        for view in (3, 6, 9):
            subset = rows[(rows.dataset == dataset) & (rows.view == view)].set_index('scene')
            weaver = subset[subset.method == 'QSS_Frame'].sort_index()
            for method in baselines:
                baseline = subset[subset.method == method].sort_index()
                assert weaver.index.equals(baseline.index), (dataset, view, method)
                comparisons.append(pd.DataFrame({
                    'dataset': dataset,
                    'view': view,
                    'baseline': method,
                    'scene': weaver.index,
                    'psnr_gain': weaver.psnr - baseline.psnr,
                    'ssim_gain': weaver.ssim - baseline.ssim,
                    'lpips_reduction': baseline.lpips - weaver.lpips,
                }))
    return pd.concat(comparisons, ignore_index=True)


def gains_figures():
    rows = pd.read_csv(DATA / 'official_main_per_scene.csv')
    verified = rows[(rows.version == 'original') & (rows.status == 'VERIFIED')]
    delta = paired_scene_gains(verified)
    delta.to_csv(DATA / 'paired_scene_gains.csv', index=False, float_format='%.12g')
    stats = []
    def scatter_grid(configs,name,title):
        fig,axs=plt.subplots(2,3,figsize=(7.2,5.6));fig.subplots_adjust(left=.1,right=.985,bottom=.12,top=.84,hspace=.58,wspace=.32)
        for r,(dataset,method) in enumerate(configs):
            sub=delta[(delta.dataset==dataset)&(delta.baseline==method)]
            xlim=max(abs(sub.psnr_gain.min()),abs(sub.psnr_gain.max()))*1.18
            ylim=max(abs(sub.lpips_reduction.min()),abs(sub.lpips_reduction.max()))*1.18
            for col,view in enumerate([3,6,9]):
                ax=axs[r,col];d=sub[sub.view==view];x=d.psnr_gain.to_numpy();y=d.lpips_reduction.to_numpy()
                ax.axhspan(0,ylim,xmin=.5,xmax=1,color='#E8F4F1',zorder=0)
                ax.axhline(0,color='#8C9AA2',lw=.7);ax.axvline(0,color='#8C9AA2',lw=.7)
                ax.scatter(x,y,s=20,color=COLORS[method],alpha=.78,edgecolors='white',linewidths=.35,zorder=3)
                mx,lx,hx=bootstrap_mean(x);my,ly,hy=bootstrap_mean(y)
                ax.errorbar(mx,my,xerr=[[mx-lx],[hx-mx]],yerr=[[my-ly],[hy-my]],fmt='D',color=COLORS['QSS_Frame'],ms=5,lw=1.3,capsize=2,zorder=5)
                ax.set_xlim(-xlim,xlim);ax.set_ylim(-ylim,ylim);ax.grid(alpha=.12)
                ax.set_title(f'{view} views',loc='left',fontweight='bold');ax.set_xlabel('PSNR gain (dB)')
                if col==0:ax.set_ylabel('LPIPS reduction')
                both=int(((x>0)&(y>0)).sum());ax.text(.04,.96,f'Both improve: {both}/{len(x)}',transform=ax.transAxes,va='top',fontsize=7)
                ax.text(.04,.04,f'Mean: {mx:+.3f} dB / {my:+.4f}',transform=ax.transAxes,fontsize=6.7,color='#445963')
                stats.append(dict(dataset=dataset,view=view,baseline=method,n=len(x),both_improved=both,psnr_mean=mx,psnr_ci_low=lx,psnr_ci_high=hx,lpips_reduction_mean=my,lpips_ci_low=ly,lpips_ci_high=hy))
            label=('DL3DV: vs '+NAMES[method]) if dataset=='DL3DV' else ({'mipnerf360':'Mip-NeRF 360','nerfbusters':'NeRFBusters'}[dataset]+': vs DTS FT + Normal')
            fig.text(.1,.88-r*.43,label,fontsize=9,fontweight='bold')
        fig.suptitle(title,x=.1,ha='left',fontsize=12,fontweight='bold',y=.995)
        fig.text(.1,.02,'Each dot is one scene. Teal diamond: paired mean with 95% scene-bootstrap intervals. Upper right is better.',fontsize=7,color='#60717B')
        save(fig,'05_scene_gain_distribution',name)
    scatter_grid([('DL3DV','W0_Normal'),('DL3DV','Random_Frame')],'scene_gains_main','Where does Weaver-GS help?')
    scatter_grid([('mipnerf360','W0_Normal'),('nerfbusters','W0_Normal')],'scene_gains_ood','Cross-dataset gains, scene by scene')
    pd.DataFrame(stats).to_csv(DATA/'paired_scene_uncertainty.csv',index=False,float_format='%.12g')
    for method,suffix in [('W0_Normal','normal'),('Random_Frame','random')]:
        d=delta[(delta.dataset=='DL3DV')&(delta.baseline==method)]
        order=sorted(d.scene.unique());fig,axs=plt.subplots(1,2,figsize=(7.2,8.0));fig.subplots_adjust(left=.18,right=.9,top=.9,bottom=.08,wspace=.4)
        for col,(metric,label) in enumerate([('psnr_gain','PSNR gain (dB)'),('lpips_reduction','LPIPS reduction')]):
            mat=d.pivot(index='scene',columns='view',values=metric).reindex(index=order,columns=[3,6,9]);lim=float(np.abs(mat.values).max());ax=axs[col]
            im=ax.imshow(mat.values,cmap='BrBG',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
            ax.set_xticks(range(3),['3 views','6 views','9 views']);ax.set_yticks(range(28),[s[:8] for s in order] if col==0 else ['']*28);ax.set_title(label,fontweight='bold',pad=10)
            for i in range(28):
                for j in range(3):ax.text(j,i,f'{mat.iloc[i,j]:+.3f}',ha='center',va='center',fontsize=6.2,color='white' if abs(mat.iloc[i,j])>.62*lim else '#24363B')
            fig.colorbar(im,ax=ax,fraction=.05,pad=.04,shrink=.75)
        fig.suptitle('All 28 DL3DV scenes: Weaver-GS vs '+NAMES[method],fontsize=11,fontweight='bold')
        fig.text(.18,.02,'All values are paired within the same scene and held-out cameras. Positive is better; negative cases are retained.',fontsize=7)
        save(fig,'05_scene_gain_distribution','all_scene_gains_vs_'+suffix)

if __name__=='__main__':
    gate();scorer_figures();gains_figures();print('Statistical figures rendered; visual review still required.')
