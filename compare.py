"""Native-resolution comparison reel. No interpolation or frame selection."""
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import numpy as np
import cv2
import sys
from geometry import scene,W,H,T,ray_read
from evaluate import TEST
CW,CH=1360,968
ink='#f0f4f9'
mute='#aabbd0'
teal='#69e1c2'
amber='#ffc483'
def font(n,bold=False):
    for name in ['Arial'+(' Bold' if bold else '')+'.ttf','DejaVuSans'+('-Bold' if bold else '')+'.ttf']:
        try: return ImageFont.truetype(name,n)
        except OSError: pass
    return ImageFont.load_default(size=n)
def stack(i,reverse,seed):
    m,meta,t,hist=scene(i,True)
    vids={'truth':t}
    for folder in (['reversed_rt'] if reverse else ['main','bank']):
        with np.load(f'{folder}/s{i:02d}_{seed}.npz') as z:
            vids.update({k:z[k] for k in z.files if k!='metadata'})
    vids['direct']=np.stack([ray_read(hist,meta['angles'],q)[0] for q in meta['query']])
    return meta,vids

def panel(i,reverse,seed,meta,vids):
    titles=[('truth','Reference view'),('recent','Last observed frame'),('visual','Appearance retrieval'),
            ('pose','Nearest pose'),('single','One view reprojected'),('ray','Multi-view RGB rays'),
            ('latent_full','Latent rays   /   8,100 records'),('latent_merge','Merged rays   /   3,290 records'),
            ('direct','Direct projection   /   no model')]
    base=Image.new('RGB',(CW,CH),'#101923')
    d=ImageDraw.Draw(base)
    d.text((24,16),'ECHO-MEMORY     /     REVISIT TEST',font=font(18,True),fill=teal)
    d.text((24,42),meta['scene'].replace('_',' ').title(),font=font(27,True),fill=ink)
    d.text((CW-24,18),f'SCENE  {i-1:02d} / 13      SEED  {seed}',font=font(17,True),fill=mute,anchor='rt')
    d.text((CW-24,50),'Reversed RT    /    diagnostic' if reverse else 'Original RT    /    primary run',font=font(18),fill=amber,anchor='rt')
    coords=[]
    for j,(k,name) in enumerate(titles):
        x=20+(W+12)*(j%3)
        y=82+(H+37)*(j//3)
        d.text((x,y),name,font=font(18,True),fill=teal if k in ['truth','ray','latent_merge'] else ink)
        coords.append((x,y+26))
    for j in range(T):
        canvas=base.copy()
        for (x,y),(k,_) in zip(coords,titles):
            canvas.paste(Image.fromarray(vids[k][j]),(x,y))
        d=ImageDraw.Draw(canvas)
        d.text((20,922),f'Frame  {j+1:02d} / {T}      Target yaw  {meta["query"][j]:+.0f} deg',font=font(17,True),fill=ink)
        d.text((CW-20,924),'Observed history   /   fixed optical center   /   one context frame',font=font(17),fill=mute,anchor='rt')
        d.rectangle((20,951,CW-20,955),fill='#283e55')
        d.rectangle((20,951,20+(CW-40)*(j+1)//T,955),fill=teal)
        yield np.asarray(canvas)

def make(reverse,seed):
    folder=Path('results_reversed' if reverse else 'results')
    folder.mkdir(exist_ok=True)
    file=str(folder/f'compare_{seed}.mp4')
    writer=cv2.VideoWriter(file,cv2.VideoWriter_fourcc(*'avc1'),8,(CW,CH))
    if not writer.isOpened(): writer=cv2.VideoWriter(file,cv2.VideoWriter_fourcc(*'mp4v'),8,(CW,CH))
    assert writer.isOpened()
    for i in TEST:
        meta,vids=stack(i,reverse,seed)
        for j,canvas in enumerate(panel(i,reverse,seed,meta,vids)):
            writer.write(cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
            if j==8 and seed==1701 and i in (2,5,8): Image.fromarray(canvas).save(folder/f'scene_{i:02d}.jpg',quality=94)
    writer.release()
    cap=cv2.VideoCapture(file)
    count=0
    while True:
        ok,img=cap.read()
        if not ok: break
        assert img.shape==(CH,CW,3)
        count+=1
    cap.release()
    assert count==T*len(TEST)
    print(file,count)
if __name__=='__main__':
    reverse='--reversed' in sys.argv
    for s in [1701,2903]: make(reverse,s)
