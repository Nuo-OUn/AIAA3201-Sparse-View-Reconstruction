"""Real cached pixels only. Crops are identical for every method in a case."""
from figure_common import *
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpecFromSubplotSpec
import pandas as pd

ROI_COLOR='#E27637'
METHODS=['G1_Normal','W0_Normal','Random_Frame','QSS_Frame','GT']
DISPLAY={'G1_Normal':'Standard FT\n+ Normal','W0_Normal':'DTS FT\n+ Normal','Random_Frame':'DTS + Random','QSS_Frame':'Weaver-GS','GT':'Ground truth'}
RECON_ROIS={'Toy shop':(.43,.48,.3,.18),'Library':(.31,.18,.3,.18),'Stone facade':(.53,.35,.3,.18),
             'Coffee machines':(.27,.28,.3,.18),'Garden':(.48,.27,.3,.18),'Silverware':(.39,.38,.3,.18)}
CROP_RECORD=[]
def crop_box(im,frac):
    h,w=im.shape[:2];x,y,cw,ch=frac;box=(round(x*w),round(y*h),round(cw*w),round(ch*h))
    assert box[0]+box[2]<=w and box[1]+box[3]<=h
    return box
def crop(im,box):
    x,y,w,h=box;return im[y:y+h,x:x+w]
def frame(ax,color=ROI_COLOR,lw=.8):
    for s in ax.spines.values():s.set_visible(True);s.set_color(color);s.set_linewidth(lw)
def annotated(ax,im,box):
    image_axis(ax,im);x,y,w,h=box;ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor=ROI_COLOR,lw=.9))

def recon_figures():
    cases=load_json(DATA/'reconstruction_selected.json')
    for role,filename in [('main','reconstruction_comparison'),('supplement','reconstruction_additional_scenes')]:
        subset=[c for c in cases if c['role']==role];fig=plt.figure(figsize=(7.2,5.55))
        outer=fig.add_gridspec(3,1,left=.025,right=.99,bottom=.035,top=.875,hspace=.32)
        fig.text(.025,.995,'Sparse-view reconstruction at 30k',fontsize=12,fontweight='bold',va='top')
        fig.text(.025,.952,'Matched held-out cameras  |  Identical crops  |  Original frozen selector',fontsize=7,color='#60717B')
        for j,m in enumerate(METHODS):fig.text(.025+(.965/5)*(j+.5),.914,DISPLAY[m],ha='center',va='center',fontsize=7,fontweight='bold' if m=='QSS_Frame' else 'normal',color=COLORS.get(m,'#343B43'))
        for i,c in enumerate(subset):
            grid=GridSpecFromSubplotSpec(2,5,subplot_spec=outer[i],height_ratios=[1,.55],hspace=.035,wspace=.035)
            gt=image_array(c['methods']['QSS_Frame']['image']['target']);box=crop_box(gt,RECON_ROIS[c['label']])
            CROP_RECORD.append(dict(figure=filename,scene=c['scene'],view=c['view'],camera=c['camera_key'],box_xywh=box,selection='GT-only content overview; structural region, same crop across methods'))
            bb=outer[i].get_position(fig);fig.text(bb.x0,bb.y1+.009,f"{chr(97+i)})  {c['label']}  /  {c['view']} views",fontsize=7.5,fontweight='bold')
            for j,m in enumerate(METHODS):
                im=gt if m=='GT' else image_array(c['methods'][m]['image']['render']);assert im.shape==gt.shape
                annotated(fig.add_subplot(grid[0,j]),im,box)
                ax=fig.add_subplot(grid[1,j]);image_axis(ax,crop(im,box));frame(ax)
        save(fig,'01_reconstruction_comparison',filename)

def repair_figures():
    repairs=load_json(DATA/'repair_records.json');indices=[23,23,38,23]
    labels=['Fountain and foliage','Indoor furniture','Pond and flowers','Decorated interior']
    rois=[(.30,.35,.32,.32),(.35,.47,.32,.32),(.22,.55,.32,.32),(.50,.24,.32,.32)]
    methodnames={'defect':'Defect','G0':'GSFixer (G0)','G1':'Standard FT (G1)','W0':'DTS FT (W0)','QSS':'Weaver-GS choice','GT':'Ground truth'}
    fig=plt.figure(figsize=(7.2,7.3));outer=fig.add_gridspec(2,2,left=.025,right=.99,bottom=.025,top=.925,wspace=.10,hspace=.20)
    fig.text(.025,.995,'From degraded input to repaired detail',fontsize=12,fontweight='bold',va='top')
    fig.text(.025,.96,'Four predefined validation scenes  |  Matched 6-view / 7k inputs and cameras',fontsize=7.3,color='#60717B')
    for k,(rep,t,label,roi) in enumerate(zip(repairs,indices,labels,rois)):
        rec=next(r for r in rep['records'] if r['index']==t);gt=image_array(rec['files']['GT']);box=crop_box(gt,roi)
        grid=GridSpecFromSubplotSpec(4,3,subplot_spec=outer[k//2,k%2],height_ratios=[.95,.04,.64,.64],hspace=.32,wspace=.06)
        ax=fig.add_subplot(grid[0,:2]);annotated(ax,gt,box)
        ax.set_title(f'{chr(97+k)})  {label}',loc='left',fontsize=8,fontweight='bold',pad=5)
        info=fig.add_subplot(grid[0,2]);info.axis('off');info.text(0,.93,'GT context',fontsize=8,fontweight='bold',va='top')
        info.text(0,.69,f"Frame {t}\n{rec['choice'].capitalize()}\nselected",fontsize=7,linespacing=1.4,color=COLORS['QSS_Frame'],va='top')
        info.text(0,.14,rep['input']['path'].split('/')[-1][:8],fontsize=6,color='#6C7A83')
        for j,m in enumerate(['defect','G0','G1','W0','QSS','GT']):
            im=image_array(rec['files'][m]);assert im.shape==gt.shape
            a=fig.add_subplot(grid[2+j//3,j%3]);image_axis(a,crop(im,box));a.set_title(methodnames[m],fontsize=6.3,pad=4)
            frame(a,COLORS['QSS_Frame'] if m=='QSS' else '#B3BFC5',1.0 if m=='QSS' else .4)
        CROP_RECORD.append(dict(figure='direct_repair_details',scene=rep['input']['path'].split('/')[-1].split('__')[0],index=t,camera_id=rec['camera_id'],box_xywh=box,selection='Same GT-anchored local region for every method; four scenes fixed before new scores'))
    save(fig,'02_direct_repair','direct_repair_details')
    # Every predefined source example, including severe failures, in full context.
    for page,rep in enumerate(repairs):
        fig,axs=plt.subplots(3,6,figsize=(10.8,4.15));fig.subplots_adjust(left=.02,right=.995,top=.89,bottom=.03,wspace=.025,hspace=.12)
        for i,t in enumerate([9,23,38]):
            rec=next(r for r in rep['records'] if r['index']==t)
            for j,m in enumerate(['defect','G0','G1','W0','QSS','GT']):
                ax=axs[i,j];image_axis(ax,image_array(rec['files'][m]))
                if i==0:ax.set_title(methodnames[m],fontsize=8,pad=6)
                if j==0:ax.text(.02,.96,f'Frame {t}',transform=ax.transAxes,va='top',fontsize=6,color='white',bbox=dict(facecolor='#26343D',alpha=.75,pad=2,edgecolor='none'))
        sid=rep['input']['path'].split('/')[-1][:8]
        fig.suptitle(f'Matched direct repairs - {labels[page]} ({sid})',fontsize=11,fontweight='bold',x=.02,ha='left')
        save(fig,'02_direct_repair',f'direct_repair_full_context_{page+1}')

def trajectory_figures():
    examples=load_json(DATA/'trajectory_examples.json');mode_colors={'normal':'#3979AD','reverse':'#BD6B43','nonuniform':'#8A659E'}
    for group in range(2):
        rows=examples[group*3:(group+1)*3];fig=plt.figure(figsize=(7.2,7.35))
        outer=fig.add_gridspec(4,1,height_ratios=[1,1,1,.74],left=.025,right=.99,bottom=.075,top=.91,hspace=.38)
        fig.text(.025,.995,'One camera, three temporal contexts',fontsize=12,fontweight='bold',va='top')
        fig.text(.025,.958,'Frozen DTS restorer  |  Actual per-frame choices  |  No pixel mixing',fontsize=7.5,color='#60717B')
        for i,row in enumerate(rows):
            sub=GridSpecFromSubplotSpec(2,4,subplot_spec=outer[i],height_ratios=[1,.42],hspace=.035,wspace=.045)
            gt=image_array(row['gt']);box=crop_box(gt,(.3,.37,.35,.19) if group==0 else (.34,.45,.35,.19))
            for j,m in enumerate(['normal','reverse','nonuniform','GT']):
                im=gt if m=='GT' else np.asarray(Image.open(ROOT/row['images'][m]['local']).convert('RGB'))
                ax=fig.add_subplot(sub[0,j]);annotated(ax,im,box)
                if j==0:ax.text(-.10,.5,chr(65+i),transform=ax.transAxes,ha='center',va='center',fontsize=8,fontweight='bold',color='#516670',bbox=dict(boxstyle='round,pad=.25',facecolor='#EDF2F4',edgecolor='none'))
                text='Ground truth' if m=='GT' else m.capitalize()+f"  /  pos {row['images'][m]['source_frame']}"
                if m==row['selected_mode']:text+='  [selected]';frame(ax,COLORS['QSS_Frame'],1.3)
                ax.set_title(text,fontsize=6.7,color=COLORS['QSS_Frame'] if m==row['selected_mode'] else '#343B43',pad=5,fontweight='bold' if m==row['selected_mode'] else 'normal')
                cropax=fig.add_subplot(sub[1,j]);image_axis(cropax,crop(im,box));frame(cropax)
            CROP_RECORD.append(dict(figure=f'temporal_selection_{group+1}',scene=row['scene'],index=row['index'],camera_id=row['camera_id'],box_xywh=box,selected=row['selected_mode']))
        # The exact source-photograph order: no invented camera path.
        sub=GridSpecFromSubplotSpec(1,3,subplot_spec=outer[3],wspace=.45)
        for j,m in enumerate(['normal','reverse','nonuniform']):
            ax=fig.add_subplot(sub[0,j]);seq=rows[0]['sequence_source_indices'][m]
            ax.plot(range(49),seq,color=mode_colors[m],lw=1.1);ax.scatter(range(49),seq,s=4,color=mode_colors[m])
            for k,row in enumerate(rows):
                x=row['images'][m]['source_frame'];y=seq[x];ax.scatter(x,y,s=32,facecolors='white',edgecolors=COLORS['QSS_Frame'],lw=.9,zorder=3)
                ax.annotate(chr(65+k),(x,y),xytext=(3,3),textcoords='offset points',fontsize=6,color=COLORS['QSS_Frame'])
            ax.set_xlabel('Position in 49-frame sequence',fontsize=6.5);ax.set_title(m.capitalize(),fontsize=8,color=mode_colors[m],loc='left')
            if j==0:ax.set_ylabel('Source photo index',fontsize=6.5)
            ax.tick_params(labelsize=6);ax.grid(alpha=.15)
        fig.text(.025,.015,'Rows A-C are exact camera matches; rings below mark their positions in each actual input sequence.',fontsize=7,color='#60717B')
        save(fig,'03_temporal_selection','temporal_selection' if group==0 else 'temporal_selection_indoor')

if __name__=='__main__':
    gate();recon_figures();repair_figures();trajectory_figures()
    (DATA/'crop_and_example_manifest.json').write_text(json.dumps(CROP_RECORD,indent=2),encoding='utf-8')
    print('Qualitative figures rendered from verified source pixels; review required.')
