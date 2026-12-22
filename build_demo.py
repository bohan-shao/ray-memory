"""Create on-demand filmstrips and numeric overlays from the paired evaluation."""
import json,csv,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from geometry import scene,METHODS,SCENES

DEST=Path('assets')
INPUT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
def export(video,id):
    # 17 full-size frames, arranged vertically to fit mobile texture limits.
    assert video.shape==(17,240,432,3)
    Image.fromarray(np.vstack(video)).save(DEST/f'{id}.webp',quality=85,method=2)
def process(i):
    _,meta,gt,_=scene(i,True)
    export(gt,f'{i}-truth')
    for run,dirs in [('original',['main','bank']),('reversed',['reversed_rt'])]:
        for seed in (1701,2903):
            for d in dirs:
                with np.load(INPUT/d/f's{i:02d}_{seed}.npz') as raw:
                    for k in raw.files:
                        if k!='metadata': export(raw[k],f'{run}-{seed}-{i}-{k}')
    return meta['scene']
def read(folder,name):
    with (folder/f'{name}.csv').open() as f:return list(csv.DictReader(f))
if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        scenes=list(pool.map(process,range(2,15)))
    data=dict(scenes=scenes)
    for run,folder in [('original','results'),('reversed','results_reversed')]:
        base=Path(folder)
        data[run]={'summary':read(base,'comparison'),'clips':{}}
        for r in read(base,'frames'):
            if r['seed']=='fixed':continue
            key='-'.join([run,r['seed'],r['index'],r['method']])
            v=data[run]['clips'].setdefault(key,[])
            assert len(v)==int(r['frame'])
            v.append(round(float(r['psnr']),3))
        assert len(data[run]['clips'])==182
    (DEST/'data.js').write_text('const study='+json.dumps(data,separators=(',',':'))+';\n')
