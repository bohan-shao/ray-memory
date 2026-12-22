"""Evaluate paired video samples. Run from the project root, on CPU."""
import csv, json, argparse, hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from geometry import W,H,T,METHODS,scene,project,ray_read,SCENES

SEEDS=(1701,2903)
BANK=['latent_full','latent_merge']
TEST=range(2,15)
OUT=Path('results')
COLS=('psnr','ssim','end_psnr','delta_mae','warp_mae','yaw_error')
def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def frame_psnr(err):
    return -10*np.log10(np.maximum(np.mean(err**2,axis=(1,2,3)),1e-12))

def ssim(a,b):
    # RGB channel mean, valid 11x11 windows, std 1.5, normalized inputs.
    def blur(x):
        return cv2.GaussianBlur(x,(11,11),1.5)[5:-5,5:-5]
    mu,nu=blur(a),blur(b)
    s,t=mu*mu,nu*nu
    cov=blur(a*b)-mu*nu
    return float(np.mean(((2*mu*nu+.01**2)*(2*cov+.03**2))/
                         ((s+t+.01**2)*(blur(a*a)-s+blur(b*b)-t+.03**2))))

# Approximate relative yaw from frame 0 to frame 16. Fixed patch inside FOV for all candidates.
def fit_yaw(first,last):
    # A signed rotation of up to 25 degrees. Use an interior window and a 0.5-degree grid.
    if not hasattr(fit_yaw,'lookup'):
        grids=np.arange(-25,25.01,.5)
        xs=[];ys=[]
        for d in grids:
            x,y,ok,_=project(0,d)
            roi=np.s_[H//8:7*H//8:3, W*36//100:W*64//100:3]
            assert ok[roi].all()
            xs.append(x[roi])
            ys.append(y[roi])
        fit_yaw.lookup=grids,roi,np.vstack(xs).astype('f'),np.vstack(ys).astype('f')
    grid,roi,x,y=fit_yaw.lookup
    a=cv2.cvtColor(first,cv2.COLOR_RGB2GRAY)
    b=cv2.cvtColor(last,cv2.COLOR_RGB2GRAY)[roi]
    warps=cv2.remap(a,x,y,cv2.INTER_LINEAR).reshape(len(grid),*b.shape)
    return float(grid[np.argmin(np.abs(warps-b).mean((1,2)))])

def measure(pred,truth,query):
    a=pred.astype('f')/255.
    b=truth.astype('f')/255.
    err=a-b
    p=frame_psnr(err)
    s=[ssim(x,y) for x,y in zip(a,b)]
    x,y,mask,_=project(0,query[1]-query[0])
    x,y=x.astype('f'),y.astype('f')
    warp=np.array([np.abs(cv2.remap(v,x,y,cv2.INTER_LINEAR)-w)[mask].mean() for v,w in zip(a,a[1:])])
    yaw=fit_yaw(a[0],a[-1])
    return dict(psnr=float(p.mean()),ssim=float(np.mean(s)),end_psnr=float(p[-1]),
                delta_mae=float(255*np.abs(np.diff(err,axis=0)).mean()),warp_mae=float(255*warp.mean()),
                yaw_error=abs(yaw-(query[-1]-query[0])),fitted_yaw=yaw),p,s

def evaluate_scene(item):
    i,reverse=item
    cv2.setNumThreads(1)
    mem,meta,truth,hist=scene(i,True)
    assert len(set(meta['angles'])&set(meta['query']))==0
    scene_id=meta['scene']
    assert list(mem)==METHODS and fit_yaw(truth[0]/np.float32(255),truth[-1]/np.float32(255))==meta['query'][-1]-meta['query'][0]
    inputs=[]; rows=[]; frames=[]; files=[]
    for k,(im,yaw) in mem.items():
        inputs.append(dict(index=i,scene=scene_id,method=k,yaw=float(yaw),
            center_psnr=float(frame_psnr((im[None]*1.-truth[None,T//2])/255)[0]),
            valid_fraction=meta.get(k+'_coverage','')))
    def record(seed,k,video):
        assert video.dtype==np.uint8 and video.shape==(T,H,W,3)
        vals,ps,ss=measure(video,truth,meta['query'])
        key=dict(index=i,scene=scene_id,seed=seed,method=k)
        rows.append(dict(**key,**vals))
        for j in range(T):
            frames.append(dict(**key,frame=j,yaw=meta['query'][j],psnr=float(ps[j]),ssim=ss[j]))
    for seed in (SEEDS if reverse else ()):
        path=Path(f'reversed_rt/s{i:02d}_{seed}.npz')
        files.append((str(path),hashlib.sha256(path.read_bytes()).hexdigest()))
        with np.load(path,allow_pickle=False) as data:
            md=json.loads(str(data['metadata']))
            assert md['index']==i and md['rt_sign']==-1 and md['seed']==seed
            assert md['size']==[W,H,T] and md['steps']==20 and md['cfg']==1.
            for k in METHODS+BANK: record(seed,k,data[k])
    for seed in (() if reverse else SEEDS):
        path=Path(f'main/s{i:02d}_{seed}.npz')
        if not path.exists(): continue
        files.append((str(path),hashlib.sha256(path.read_bytes()).hexdigest()))
        with np.load(path,allow_pickle=False) as data:
            md=json.loads(str(data['metadata']))
            assert md['scene']==scene_id and md['seed']==seed and md['steps']==20 and md['cfg']==1
            assert md['size']==[W,H,T] and md['method_yaw']==[x[1] for x in mem.values()]
            assert set(data.files)==set(METHODS+['metadata'])
            for k in METHODS: record(seed,k,data[k])
        bankfile=Path(f'bank/s{i:02d}_{seed}.npz')
        if not bankfile.exists(): continue
        files.append((str(bankfile),hashlib.sha256(bankfile.read_bytes()).hexdigest()))
        with np.load(bankfile,allow_pickle=False) as data:
            md=json.loads(str(data['metadata']))
            assert md['scene']==scene_id and md['seed']==seed and md['steps']==20 and md['cfg']==1
            assert md['size']==[W,H,T] and md['yaw']==meta['query'][T//2]
            assert set(data.files)==set(BANK+['metadata'])
            for k in BANK: record(seed,k,data[k])
    # Extra controls outside the one-frame diffusion comparison.
    record('fixed','direct',np.stack([ray_read(hist,meta['angles'],q)[0] for q in meta['query']]))
    record('fixed','freeze',np.repeat(mem['ray'][0][None],T,0))
    return inputs,rows,frames,files

def summarize(rows,nseeds=2):
    ids=sorted({r['index'] for r in rows})
    methods=METHODS+[k for k in BANK if sum(r['method']==k for r in rows)==nseeds*len(ids)]+['direct','freeze']
    def by_scene(k,col):
        return np.array([np.mean([r[col] for r in rows if r['index']==i and r['method']==k]) for i in ids])
    stats=[]
    for k in methods:
        stats.append(dict(method=k,scenes=len(ids),**{c:by_scene(k,c).mean() for c in COLS}))
    save('summary',stats)
    pairs=[]
    boot=np.random.default_rng(617).integers(0,len(ids),(20000,len(ids)))
    contrasts=[('ray',k) for k in ('recent','visual','pose','single','freeze','direct')]
    if 'latent_merge' in methods:
        contrasts.extend([('latent_merge','latent_full'),('latent_merge','recent'),('ray','latent_merge'),('ray','latent_full')])
    for method,other in contrasts:
        for col in COLS:
            d=by_scene(method,col)-by_scene(other,col)
            low,high=np.quantile(d[boot].mean(1),[.025,.975])
            gain=d if col in ('psnr','ssim','end_psnr') else -d
            pairs.append(dict(method=method,baseline=other,metric=col,difference=d.mean(),
                     low=low,high=high,wins=int((gain>0).sum()),ties=int((gain==0).sum()),scenes=len(ids)))
    save('paired',pairs)
    for row in stats: print(row['method'],*(round(row[k],4) for k in COLS))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--reversed',action='store_true')
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    assert len(SCENES)==15 and len({s['id'] for s in SCENES})==15
    ids=[i for i in TEST if Path(f'main/s{i:02d}_1701.npz').exists()]
    if args.reversed:
        ids=[i for i in TEST if Path(f'reversed_rt/s{i:02d}_1701.npz').exists()]
        assert len(ids)==13 or args.partial
        OUT=Path('results_reversed')
    elif not args.partial:
        assert len(ids)==13 and all(Path(f'main/s{i:02d}_2903.npz').is_file() for i in ids)
        assert all(Path(f'bank/s{i:02d}_{s}.npz').is_file() for i in ids for s in SEEDS)
    else: OUT=Path('preview_metrics')
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        data=list(pool.map(evaluate_scene,[(i,args.reversed) for i in ids]))
    inputs,rows,frames,files=([row for part in group for row in part] for group in zip(*data))
    save('inputs',inputs)
    save('clips',rows)
    save('frames',frames)
    (OUT/'sha256.txt').write_text(''.join(f'{digest}  {name}\n' for name,digest in files))
    summarize(rows)
