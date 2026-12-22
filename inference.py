"""Single-frame conditioning on the public Echo context_k1 model, no retraining."""
import gc, json, time, argparse
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load
from echo.wan_video_dit import WanModel, precompute_freqs_cis_3d, sinusoidal_embedding_1d
from echo.wan_video_vae import WanVideoVAE
from echo.action import DiTBlock_w_Action
from echo.flow_match import FlowMatchScheduler
from load_weights import fetch
from geometry import scene, W,H,T, METHODS
D=torch.bfloat16

def models():
    with torch.device('meta'):
        net=WanModel(1536,16,8960,16,4096,256,1e-6,(1,2,2),12,30,False)
        net.blocks=torch.nn.ModuleList([DiTBlock_w_Action(False,1536,12,8960,
              add_action_attn=True,action_use_temporal_attention=True) for _ in range(30)])
    net.freqs=precompute_freqs_cis_3d(128)
    f=fetch('context_k1/epoch-0.safetensors')
    state=load(f.getvalue())
    f.close()
    net.load_state_dict(state,strict=True,assign=True)
    del state
    net.eval().to('cuda',D)
    print('strict DiT load',sum(p.numel() for p in net.parameters()),flush=True)
    vae=WanVideoVAE()
    f=fetch('Wan2.1_VAE.pth')
    vae.load_state_dict(vae.state_dict_converter().from_civitai(
        torch.load(f,map_location='cpu',weights_only=True)),strict=True)
    f.close()
    vae.eval().to('cuda',D)
    gc.collect()
    return net,vae

def actions(path,ctx):
    theta=np.deg2rad(np.r_[path[::4],ctx]-path[0])
    rows=[[0,0,0,np.cos(t),-np.sin(t),0,np.sin(t),np.cos(t),0,0,0,1] for t in theta]
    return torch.tensor(rows,device='cuda',dtype=D)

def predict(net,x,t,text,poses):
    # Batched guidance with a clean context in the suffix position, as in Echo-Memory.
    temb=net.time_embedding(sinusoidal_embedding_1d(256,t))
    mod=net.time_projection(temb).unflatten(1,(6,1536))
    x,(f,h,w)=net.patchify(x)
    assert f==poses.shape[1]
    a,b,c=net.freqs
    freqs=torch.cat([a[:f,None,None].expand(f,h,w,-1),b[None,:h,None].expand(f,h,w,-1),
                     c[None,None,:w].expand(f,h,w,-1)],dim=-1).reshape(f*h*w,1,-1).to(x.device)
    for block in net.blocks:
        x=block(x,text,mod,freqs,actions=poses,num_context_frames=1,context_position='suffix')
    return net.unpatchify(net.head(x,temb),(f,h,w))[:,:,:-1]

@torch.inference_mode()
def generate(net,vae,text,items,path,seed,steps,cfg=1.):
    b=len(items)
    images=torch.from_numpy(np.stack([v[0] for v in items])).permute(0,3,1,2)[:,:,None]
    ctx=vae.encode((images.float()/127.5-1).to(D),device='cuda')
    return sample_context(net,vae,text,ctx,[yaw for _,yaw in items],path,seed,steps,cfg)

@torch.inference_mode()
def sample_context(net,vae,text,ctx,yaws,path,seed,steps,cfg=1.):
    b=len(yaws)
    branches=1 if cfg==1 else 2
    acts=torch.stack([actions(path,yaw) for yaw in yaws]).repeat(branches,1,1)
    target=torch.randn((1,16,(T-1)//4+1,H//8,W//8),generator=torch.Generator().manual_seed(seed))
    target=target.to('cuda',D).repeat(b,1,1,1,1)
    text=net.text_embedding(text[:branches]).repeat_interleave(b,0)
    schedule=FlowMatchScheduler(num_inference_steps=steps,shift=5,sigma_min=0,extra_one_step=True)
    for t in schedule.timesteps:
        x=torch.cat([target,ctx],dim=2).repeat(branches,1,1,1,1)
        vel=predict(net,x,t.reshape(1).to('cuda',D),text,acts)
        if branches==2:
            pos,neg=vel.chunk(2)
            vel=neg+cfg*(pos-neg)
        target=schedule.step(vel,t,target)
    assert torch.isfinite(target).all()
    decoded=torch.cat([vae.decode(row,device='cuda') for row in target.split(1)])
    assert torch.isfinite(decoded).all() and decoded.shape==(b,3,T,H,W)
    return ((decoded.float()+1)*127.5).round().clamp(0,255).byte().permute(0,2,3,4,1).cpu().numpy()

@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    print('device',torch.cuda.get_device_name(),torch.__version__,args)
    output=Path(args.out)
    output.mkdir(exist_ok=True)
    net,vae=models()
    texts=torch.load('text.pt',weights_only=True,map_location='cuda')[[0,1]]
    for seed in args.seeds:
        for i in range(args.start,args.end):
            target=output/f's{i:02d}_{seed}.npz'
            if target.exists(): continue
            views,meta=scene(i)
            path=np.array(meta['query'])
            key=[v[1] for v in views.values()]
            unique=list(views.values())
            t=time.time()
            chunks=[]
            for n in range(0,len(unique),args.batch):
                items=unique[n:n+args.batch]
                chunks.append(generate(net,vae,texts,items,path,seed, args.steps,args.cfg))
            out=np.concatenate(chunks)
            meta.update(seed=seed,cfg=args.cfg,size=[W,H,T],steps=args.steps,method_yaw=key,
                        elapsed=time.time()-t,peak_gb=torch.cuda.max_memory_allocated()/1e9)
            # Same pose does not imply identical input! The ray and single rows must both run.
            packed=dict(zip(METHODS,out,strict=True))
            if args.save:
                with target.with_suffix('.tmp').open('wb') as f:
                    np.savez_compressed(f,**packed,metadata=json.dumps(meta))
                target.with_suffix('.tmp').replace(target)
            print(target,meta['scene'],meta['elapsed'],meta['peak_gb'],out.shape,
                  out.mean().round(2),out.std().round(2),flush=True)
    print('COMPLETE')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=2)
    p.add_argument('--seeds',nargs='+',type=int,default=[1701])
    p.add_argument('--cfg',type=float,default=1.)
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--batch',type=int,default=5)
    p.add_argument('--out',default='pilot')
    p.add_argument('--save',action='store_true')
    main(p.parse_args())
