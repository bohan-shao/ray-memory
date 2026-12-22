from inference import models,sample_context,D
from geometry import W,H,T,observed,SCENES
from raybank import bank
import numpy as np
import torch,json,time
from pathlib import Path

@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    print(torch.cuda.get_device_name(),torch.__version__)
    output=Path('bank')
    output.mkdir(exist_ok=True)
    net,vae=models()
    texts=torch.load('text.pt',weights_only=True,map_location='cuda')[:2]
    for i in range(2,15):
        start=time.time()
        hist,angles,path=observed(i)
        center=path[T//2]
        hist=torch.from_numpy(hist).permute(0,3,1,2)[:,:,None]
        lat=vae.encode((hist.float()/127.5-1).to(D),device='cuda')
        records=lat[:,:,0].permute(0,2,3,1).reshape(-1,16)
        ctx=[]
        meta=dict(index=i,scene=SCENES[i]['id'],size=[W,H,T],steps=20,cfg=1.,yaw=center)
        keys=['latent_full','latent_merge']
        for k in keys:
            indices,meta[k]=bank(angles,center,k=='latent_merge')
            ctx.append(records[torch.as_tensor(indices,device='cuda')].reshape(H//8,W//8,16).permute(2,0,1))
        ctx=torch.stack(ctx)[:,:,None]
        for seed in (1701,2903):
            file=output/f's{i:02d}_{seed}.npz'
            if file.exists(): continue
            out=sample_context(net,vae,texts,ctx,[center,center],path,seed,20,1.)
            with file.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f,**dict(zip(keys,out,strict=True)),metadata=json.dumps(dict(meta,seed=seed)))
            file.with_suffix('.tmp').replace(file)
        print(i,meta['scene'],meta['latent_merge'],time.time()-start,flush=True)
    print('COMPLETE')
run()
