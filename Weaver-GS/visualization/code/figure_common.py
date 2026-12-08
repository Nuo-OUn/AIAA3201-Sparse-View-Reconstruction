from pathlib import Path
import json, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data';DATA.mkdir(exist_ok=True)
SOURCE=ROOT/'sources'
COLORS={'G1_Normal':'#75649A','W0_Normal':'#CC8B2D','Random_Frame':'#6B7C93','QSS_Frame':'#00877B',
        'Normal':'#CC8B2D','Random':'#6B7C93','QSS':'#00877B','PRIQA':'#527BB2','CrossScore':'#9B638C','Oracle':'#343B43'}
NAMES={'G1_Normal':'Standard FT + Normal','W0_Normal':'DTS FT + Normal','Random_Frame':'DTS + Random','QSS_Frame':'Weaver-GS',
       'Normal':'Normal','Random':'Random (exact)','QSS':'Weaver-GS','PRIQA':'PR-IQA','CrossScore':'CrossScore','Oracle':'GT oracle'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,
 'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#CCD2D7','axes.labelcolor':'#343B43','text.color':'#26343D','xtick.color':'#56636C','ytick.color':'#56636C',
 'axes.linewidth':.6,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})

def load_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def source_path(ptr):return ROOT/ptr['path']
def image_array(ptr):return np.asarray(Image.open(source_path(ptr)).convert('RGB'))
def save(fig,group,name):
    folder=ROOT/group;folder.mkdir(exist_ok=True)
    for ext in ('pdf','svg','png'):
        fig.savefig(folder/(name+'.'+ext),dpi=400,facecolor='white',bbox_inches='tight',pad_inches=.06)
    plt.close(fig)
    return folder/(name+'.png')
def bootstrap_mean(arr,seed=20261114,replicates=10000):
    arr=np.asarray(arr,float);rng=np.random.default_rng(seed)
    means=arr[rng.integers(0,len(arr),(replicates,len(arr)))].mean(axis=1)
    return float(arr.mean()),*map(float,np.quantile(means,[.025,.975]))
def image_axis(ax,im):
    ax.imshow(im,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def gate():
    receipt=load_json(DATA/'experiment_closeout.json')
    assert receipt['status']=='ALL_ACTIVE_EXPERIMENTS_VERIFIED'

