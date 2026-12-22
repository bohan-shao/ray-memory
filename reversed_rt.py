"""Post-hoc camera convention check. Negate all relative rotations, history and targets together."""
from inference import models,sample_context,D
from geometry import W,H,T,METHODS
from raybank import bank
import numpy as np
import torch,json,time
from pathlib import Path

@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    print(torch.cuda.get_device_name(),torch.__version__)
    output=Path('reversed_rt')
    output.mkdir(exist_ok=True)
    net,vae=models()
    texts=torch.load('text.pt',weights_only=True,map_location='cuda')[:2]
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=1701)
    seed=parser.parse_args().seed
    for i in range(2,15):
        file=output/f's{i:02d}_{seed}.npz'
        if file.exists(): continue
        start=time.time()
        # Use only observed frames. No target images.
        from geometry import observed,retrieve
        hist,angles,path=observed(i)
        views,_=retrieve(hist,angles,path)
        center=path[T//2]
        batch=np.concatenate((hist,np.stack([im for im,yaw in views.values()])))
        batch=torch.from_numpy(batch).permute(0,3,1,2)[:,:,None]
        lat=vae.encode((batch.float()/127.5-1).to(D),device='cuda')
        records=lat[:len(hist),:,0].permute(0,2,3,1).reshape(-1,16)
        ctx=list(lat[len(hist):])
        keys=METHODS+['latent_full','latent_merge']
        for merge in [False,True]:
            indices,_=bank(angles,center,merge)
            ctx.append(records[torch.as_tensor(indices,device='cuda')].reshape(H//8,W//8,16).permute(2,0,1)[:,None])
        yaws=[-yaw for im,yaw in views.values()]+[-center,-center]
        out=sample_context(net,vae,texts,torch.stack(ctx),yaws,-path,seed,20,1.)
        meta=dict(index=i,seed=seed,rt_sign=-1,size=[W,H,T],cfg=1.,steps=20)
        with file.with_suffix('.tmp').open('wb') as f:
            np.savez_compressed(f,**dict(zip(keys,out,strict=True)),metadata=json.dumps(meta))
        file.with_suffix('.tmp').replace(file)
        print(i,file,time.time()-start,flush=True)
    print('COMPLETE')
run()
