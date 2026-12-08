"""Build a five-page, vector-preserving atlas; never access the paper folder."""
from pathlib import Path
import json, hashlib, shutil
import fitz
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
CAPTIONS=json.loads((ROOT/'code/captions.json').read_text(encoding='utf-8'))
TEAL=(0,.53,.48);INK=(.15,.20,.23);GRAY=(.38,.44,.48)

def build_pdf():
    result=fitz.open()
    for item in CAPTIONS:
        src=fitz.open(ROOT/(item['file']+'.pdf'))
        page=result.new_page(width=595.28,height=841.89)
        page.draw_rect(fitz.Rect(0,0,595.28,7),color=None,fill=TEAL)
        page.insert_text((36,32),'WEAVER-GS  /  VISUAL EVIDENCE',fontname='hebo',fontsize=9,color=TEAL)
        page.insert_text((36,51),f"{item['id']:02d}  {item['title']}",fontname='hebo',fontsize=13,color=INK)
        width=523.28; height=width*src[0].rect.height/src[0].rect.width
        top=72
        page.show_pdf_page(fitz.Rect(36,top,559.28,top+height),src,0)
        y=top+height+24
        remaining=page.insert_textbox(fitz.Rect(36,y,559.28,792),item['caption'],fontname='helv',fontsize=9,lineheight=1.4,color=INK)
        assert remaining>=0,(item['id'],remaining)
        page.draw_line((36,810),(559.28,810),color=(.8,.84,.86),width=.5)
        page.insert_text((36,826),'Verified experimental pixels and scene-paired results  |  14 November 2026',fontsize=7,fontname='helv',color=GRAY)
        page.insert_text((535,826),f"{item['id']} / 5",fontsize=7,fontname='helv',color=GRAY)
        src.close()
    result.set_toc([[1,f"{x['id']:02d}  {x['title']}",x['id']] for x in CAPTIONS])
    result.set_metadata({'title':'Weaver-GS visualizations','author':'Weaver-GS experiment artifacts','subject':'Five verified visualization groups; separate from the manuscript'})
    result.save(ROOT/'Weaver-GS_visualizations.pdf',garbage=4,deflate=True)
    result.close()

def font(size,bold=False):
    # Use the same font family as the plots; supplied by Matplotlib when available.
    try:
        import matplotlib.font_manager as fm
        return ImageFont.truetype(fm.findfont(fm.FontProperties(family='DejaVu Sans',weight='bold' if bold else 'normal')),size)
    except ImportError:
        return ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf',size)

def overview():
    canvas=Image.new('RGB',(1500,1730),'#edf2f3');d=ImageDraw.Draw(canvas)
    d.rectangle((0,0,1500,10),fill='#00877b')
    d.text((40,34),'Weaver-GS',font=font(46,True),fill='#26343d')
    d.text((40,94),'Five views of the evidence',font=font(25),fill='#60717b')
    cells=[(40,160,710,700),(770,160,710,700),(40,890,710,700),(770,890,710,330),(770,1250,710,340)]
    order=[CAPTIONS[i] for i in [0,1,2,3,4]]
    for item,(x,y,w,h) in zip(order,cells):
        d.rounded_rectangle((x,y,x+w,y+h),radius=12,fill='white')
        d.text((x+18,y+14),f"{item['id']:02d}  {item['title']}",font=font(21,True),fill='#00877b')
        im=Image.open(ROOT/(item['file']+'.png')).convert('RGB');im.thumbnail((w-30,h-65))
        canvas.paste(im,(x+(w-im.width)//2,y+55+(h-65-im.height)//2))
    d.text((40,1650),'30k paired renders  /  Repair details  /  Actual selections  /  Selector diagnostics  /  Scene gains',font=font(21),fill='#60717b')
    canvas.save(ROOT/'overview.png',dpi=(150,150))

def captions():
    parts=['# Weaver-GS figure captions','These figures are separate artifacts; the manuscript was not modified.']
    for item in CAPTIONS:
        parts += [f"## {item['id']}. {item['title']}",item['caption'],'Main: `'+item['file']+'.pdf`','Supplements: '+', '.join('`'+s+'.pdf`' for s in item['supplements'])]
    parts += ['## Additional caption notes',
        'The Top-1 supplement uses the frozen original training-E optimum as its target. The displayed official-E oracle is not defined by that target, so its Top-1 is 96.0%, not 100%. The separate Oracle_TrainingE row in the source CSV has 100% Top-1.',
        'The OOD gain plot reports Mip-NeRF 360 (9 scenes) and NeRFBusters (12 scenes) separately. All paired 3/6/9-view rows are complete. The heatmaps list every DL3DV scene in lexicographic hash order; the CSV supplies full scene identifiers.',
        'All image selection examples use the original frozen selector, SHA256 47cdb9a938f87fb2f764a80cf554bd3c39ac64e7362a9a91357cda330107bd61. All original image pixels, crops, source-frame mappings and SHA256 fingerprints are recorded in the accompanying manifests.'
    ]
    (ROOT/'captions.md').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')

def tables():
    import pandas as pd
    df=pd.read_csv(ROOT/'data/official_main_per_scene.csv')
    df=df[(df.version=='original')&(df.status=='VERIFIED')].copy()
    assert len(df)==462
    df.to_csv(ROOT/'data/official_active_per_scene.csv',index=False,float_format='%.12g')
    grp=df.groupby(['dataset','method','view'])
    table=grp[['psnr','ssim','lpips']].mean().join(grp.scene.nunique().rename('scenes'))
    table.to_csv(ROOT/'data/official_scene_equal_means.csv',float_format='%.12g')

if __name__=='__main__':
    build_pdf();overview();captions();tables()
    print('Five-page atlas, overview, captions and active-result summary written.')
