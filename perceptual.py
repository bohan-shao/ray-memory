"""LPIPS v0.1, SqueezeNet, native resolution and RGB in [-1,1]."""
import csv,sys
from pathlib import Path
import torch
import lpips
import numpy as np
from geometry import METHODS,scene,ray_read,T
KEYS=METHODS+['latent_full','latent_merge']
@torch.inference_mode()
def run(reverse=False):
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    net=lpips.LPIPS(net='squeeze',version='0.1',verbose=False).eval().to(device)
    print('LPIPS',device)
    def tensor(x):
        return torch.from_numpy(x).permute(0,3,1,2).contiguous().float().to(device)/127.5-1.
    rows=[]
    partial='--partial' in sys.argv
    for i in range(2,15):
        m,meta,t,hist=scene(i,True)
        gt=tensor(t)
        def record(k,seed,x):
            val=net(tensor(x),gt).flatten().cpu().numpy()
            assert len(val)==T and np.isfinite(val).all()
            rows.append(dict(index=i,scene=meta['scene'],seed=seed,method=k,lpips=float(val.mean())))
        for seed in [1701,2903]:
            for folder in (['reversed_rt'] if reverse else ['main','bank']):
                file=Path(folder)/f's{i:02d}_{seed}.npz'
                if partial and not file.exists(): continue
                if '--stream' in sys.argv:
                    import time
                    deadline=time.time()+900
                    while not file.exists():
                        if time.time()>deadline: raise TimeoutError(file)
                        time.sleep(3)
                with np.load(file) as z:
                    for k in KEYS:
                        if k in z: record(k,seed,z[k])
        record('freeze','fixed',np.repeat(m['ray'][0][None],T,axis=0))
        record('direct','fixed',np.stack([ray_read(hist,meta['angles'],q)[0] for q in meta['query']]))
        print(i,len(rows),flush=True)
        if partial and i>=3: break
    base=Path('preview_metrics' if partial else ('results_reversed' if reverse else 'results'))
    base.mkdir(exist_ok=True)
    with (base/'lpips.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    for k in KEYS+['freeze','direct']:
        vals=[r['lpips'] for r in rows if r['method']==k]
        if vals: print(k,round(np.mean(vals),5))
if __name__=='__main__': run('--reversed' in sys.argv)
