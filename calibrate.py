from inference import *
from PIL import Image
import geometry
@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    net,vae=models()
    texts=torch.load('text.pt',weights_only=True,map_location='cuda')[:2]
    for cfg in [1.,3.]:
        m,meta,t,_=scene(0,True)
        vals=[m[k] for k in ['recent','ray']]
        now=time.time()
        b=generate(net,vae,texts,vals,np.array(meta['query']),1701,20,cfg)
        grid=np.vstack([np.hstack(q[::8]) for q in (t,*b)])
        Image.fromarray(grid).resize((864,480)).save(f'check{W}_{cfg}.jpg',quality=95)
        print(W,cfg,time.time()-now,b.std(),flush=True)
    print('COMPLETE')
run()
