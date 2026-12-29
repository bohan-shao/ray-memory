"""Original reader versus physically packed BF16 payloads, batch one."""
import numpy as np, torch,random,time,json,gc,os
from pathlib import Path
from geometry import observed,H,W,T
from raybank import bank
sizes=[810,1620,2430,3290,8100]
def plan(a,c,n):
    idx,stats=bank(a,c,n!=8100,n if n<3290 else None)
    assert stats['retained']==n and len(idx)==1620
    return idx
def read(records,ids):
    x=records[torch.as_tensor(ids,device=records.device)]
    return x.reshape(H//8,W//8,16).permute(2,0,1)[None,:,None]
def compact(a,c,n):
    # Retain the same ordered IDs as bank() before visibility filtering.
    from raybank import coordinates,h,w
    kept=[]
    for i,ang in enumerate(a):
        mask=np.ones((h,w),bool)
        if n!=8100:
            for j in range(i):
                x,y,ok=coordinates(ang,a[j]);mask[ok]&=~kept[j][y[ok].astype(int),x[ok].astype(int)]
        kept.append(mask)
    pool=np.flatnonzero(kept)
    if n<3290:pool=pool[np.sort(np.random.default_rng(37).permutation(len(pool))[:n])]
    ids=plan(a,c,n)
    local=np.searchsorted(pool,ids)
    assert np.array_equal(pool[local],ids)
    return pool,local
def micro():
    from time import perf_counter
    results=[]
    for i in range(2,15):
        _,a,p=observed(i)
        for n in np.random.default_rng(i).permutation(sizes).tolist():
            c=p[T//2]
            plan(a,c,n)
            pool,local=compact(a,c,n)
            raw=torch.arange(8100*16,dtype=torch.float32).reshape(-1,16).to(torch.bfloat16)
            assert torch.equal(read(raw,plan(a,c,n)),read(raw[pool],local))
            for rep in range(5):
                t=perf_counter();ids=plan(a,c,n);elapsed=(perf_counter()-t)*1000
                results.append(dict(scene=i,size=n,rep=rep,lookup_ms=elapsed,bytes_bf16=n*32))
    dest=Path(os.getenv('OUTPUT','cpu'));dest.mkdir(exist_ok=True)
    (dest/'reader.json').write_text(json.dumps(results))
    for n in sizes:print(n,np.median([v['lookup_ms'] for v in results if v['size']==n]))
def timer(fn):
    torch.cuda.synchronize()
    t=time.perf_counter();obj=fn();torch.cuda.synchronize()
    return obj,(time.perf_counter()-t)*1000
@torch.inference_mode()
def full():
    from inference import models,D,sample_context
    torch.set_num_threads(3)
    out=Path('server');out.mkdir(exist_ok=True)
    net,vae=models()
    text=torch.load('text.pt',weights_only=True,map_location='cuda')[:2]
    with (out/'gpu.jsonl').open('w') as fp:
        for i in [0,2,5,8,11,14]:
            hist,a,p=observed(i);c=p[T//2]
            src=torch.from_numpy(hist).permute(0,3,1,2)[:,:,None]
            def encode():return vae.encode((src.float()/127.5-1).to(D),device='cuda')[:,:,0].permute(0,2,3,1).reshape(-1,16)
            def generate(ctx):return sample_context(net,vae,text,ctx,[-c],-p,1701,20,1.)
            # Clear unused blocks per trial, then time encoding, uncached retrieval and sampling.
            for n in ([8100] if i==0 else np.random.default_rng(631+i).permutation(sizes).tolist()):
                gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
                start=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                records,enc=timer(encode)
                assert records.shape==(8100,16)
                after=torch.cuda.memory_allocated()
                def original():return read(records,plan(a,c,n))
                ctx,retrieval=timer(original)
                frames,sample=timer(lambda:generate(ctx))
                peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
                # Read-only comparison of the physical layout on identical VAE features.
                pool,local=compact(a,c,n)
                packidx=torch.as_tensor(pool,device='cuda')
                before=torch.cuda.memory_allocated()
                packed,pack=timer(lambda:records[packidx])
                used=torch.cuda.memory_allocated()-before
                assert torch.equal(read(packed,local),ctx)
                times=[]
                for _ in range(10):
                    t0=time.perf_counter();idx=plan(a,c,n);t1=time.perf_counter()
                    x,ms=timer(lambda:read(records,idx));del x
                    times.append([(t1-t0)*1000,ms])
                row=dict(scene=i,size=n,encode_ms=enc,retrieval_ms=retrieval,sample_ms=sample,total_ms=enc+retrieval+sample,
                    model_bytes=start,peak_bytes=peak,reserved_bytes=reserved,allocated_with_records=after,
                    lookup_ms=float(np.median(times,0)[0]),gather_ms=float(np.median(times,0)[1]),packed_alloc_bytes=used,
                    payload_bytes=packed.numel()*packed.element_size(),dtype=str(records.dtype),physical_original_bytes=records.numel()*records.element_size(),
                    pack_ms=pack,frame_mean=float(frames.mean()),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
                if i:print(json.dumps(row),file=fp,flush=True)
                print(i,n,round(sample),peak,used,flush=True)
                del packidx,packed,records,ctx,frames
if __name__=='__main__':
    micro()
    if torch.cuda.is_available():full()
