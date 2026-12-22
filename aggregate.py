"""Additional paired analyses, keeping correlated clips in the same scene."""
import csv
import numpy as np
from pathlib import Path
from evaluate import COLS,METHODS,BANK,TEST
keys=METHODS+BANK
metrics=list(COLS)+['lpips','correct_sign']
def read(base,name):
    with (base/(name+'.csv')).open() as f: return list(csv.DictReader(f))
def save(base,name,rows):
    with (base/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def key(r):return (int(r['index']),r['seed'],r['method'])
def load(base):
    rows=read(base,'clips')
    lpips={key(r):float(r['lpips']) for r in read(base,'lpips')}
    assert {key(r) for r in rows}==set(lpips) and len(lpips)==len(rows)
    for r in rows:
        r['lpips']=lpips[key(r)]
        r['correct_sign']=float(float(r['fitted_yaw'])*((-1)**int(r['index']))>0)
    save(base,'all_metrics',rows)
    return rows
def vals(rows,k,col,seed=None):
    return np.array([np.mean([float(r[col]) for r in rows if r['method']==k and int(r['index'])==i and
            (seed is None or r['seed']==str(seed))]) for i in TEST])
idx=np.random.default_rng(617).integers(0,13,(20000,13))
def paired(method,baseline,metric,d):
    low,high=np.quantile(d[idx].mean(1),[.025,.975])
    gain=d if metric in ('psnr','ssim','end_psnr','correct_sign') else -d
    return dict(method=method,baseline=baseline,metric=metric,difference=d.mean(),low=low,high=high,
                wins=int((gain>0).sum()),ties=int((gain==0).sum()),scenes=len(TEST))
def process(folder):
    base=Path(folder)
    rows=load(base)
    full=[]
    for k in keys+['freeze','direct']:
        full.append(dict(method=k,**{c:vals(rows,k,c).mean() for c in metrics}))
    save(base,'comparison',full)
    save(base,'contrasts',[paired(a,b,c,vals(rows,a,c)-vals(rows,b,c)) for a,b in
        [('ray',k) for k in keys+['direct','freeze'] if k!='ray']+[('latent_merge','latent_full'),('latent_merge','recent')]
        for c in metrics])
    print(folder)
    for r in full: print(r['method'],*(round(r[k],4) for k in ('psnr','ssim','lpips','end_psnr','yaw_error','correct_sign')))
    return rows
if __name__=='__main__':
    primary=process('results')
    if Path('results_reversed/lpips.csv').exists():
        rev=process('results_reversed')
        save(Path('results_reversed'),'rt_effect',[paired(k+'_reversed',k,c,
            vals(rev,k,c)-vals(primary,k,c)) for k in keys for c in metrics])
