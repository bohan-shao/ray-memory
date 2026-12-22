"""Pure rotation in a static real panorama. The memory reader sees history only."""
import numpy as np
import json
from pathlib import Path
from PIL import Image
import os
W,H,T=map(int,os.getenv('ECHO_SIZE','432,240,17').split(','))
HFOV=80.
F=(W/2)/np.tan(np.deg2rad(HFOV/2))
X,Y=np.meshgrid((np.arange(W)+.5-W/2)/F,(np.arange(H)+.5-H/2)/F)
METHODS=['recent','visual','pose','ray','single']
SCENES=json.loads(Path('panos/sources.json').read_text())

def sample(im,x,y,wrap=False):
    h,w=im.shape[:2]
    if not wrap: x=x.clip(0,w-1)
    y=y.clip(0,h-1)
    i,j=np.floor(x).astype(int),np.floor(y).astype(int)
    a,b=(x-i)[...,None],(y-j)[...,None]
    i1=(i+1)%w if wrap else (i+1).clip(max=w-1)
    i=i%w
    j1=(j+1).clip(max=h-1)
    return np.rint((im[j,i]*(1-a)+im[j,i1]*a)*(1-b)+(im[j1,i]*(1-a)+im[j1,i1]*a)*b).clip(0,255).astype('uint8')

def render(pano,yaw):
    h,w=pano.shape[:2]
    lon=np.arctan(X)-np.deg2rad(yaw)
    lat=np.arctan2(Y,np.sqrt(1+X**2))
    return sample(pano,(.5+lon/(2*np.pi))*w-.5,(.5+lat/np.pi)*h-.5,True)

def project(src_yaw,dst_yaw):
    angle=np.deg2rad(src_yaw-dst_yaw)
    depth=np.cos(angle)-np.sin(angle)*X
    u=(np.cos(angle)*X+np.sin(angle))/depth
    v=Y/depth
    x=u*F+W/2-.5
    y=v*F+H/2-.5
    valid=(depth>0)&(x>=0)&(x<=W-1)&(y>=0)&(y<=H-1)
    return x,y,valid,depth/np.sqrt(1+X**2+Y**2)

def ray_read(images,angles,dst):
    # Ray-indexed RGB proxy. Per 8x8 tile, prefer visible, front-facing source views.
    # Use a pixelwise visibility check at boundaries and fill unseen rays by edge extension.
    views=[]; weights=[]
    for im,src in zip(images,angles):
        x,y,valid,cos=project(src,dst)
        views.append(sample(im,x,y))
        quality=np.where(valid,cos,0.)
        tile=quality.reshape(H//8,8,W//8,8).mean((1,3)).repeat(8,0).repeat(8,1)
        weights.append(np.where(valid,tile+.01*cos,-1.))
    scores=np.stack(weights)
    indices=scores.argmax(0)
    best=np.take_along_axis(np.stack(views),indices[None,:,:,None],axis=0)[0]
    return best,scores.max(0)>=0,indices

def visual_descriptor(frame):
    # Coarse 8x4 pooled RGB appearance. No target pixels used.
    return frame.reshape(4,H//4,8,W//8,3).mean((1,3))/255.

def retrieve(images,angles,query):
    center=(query[0]+query[-1])/2
    pose=int(np.argmin(np.abs(angles-center)))
    desc=visual_descriptor(images[-1])
    visual=int(np.argmin([np.square(visual_descriptor(im)-desc).mean() for im in images[:-1]]))
    picks={'recent':len(images)-1,'visual':visual,'pose':pose}
    values={m:(images[k],angles[k]) for m,k in picks.items()}
    fused,valid,idx=ray_read(images,angles,center)
    single,svalid,_=ray_read([images[pose]],[angles[pose]],center)
    values.update(ray=(fused,center),single=(single,center))
    return values,dict(visual=visual,pose=pose,ray_coverage=valid.mean(),single_coverage=svalid.mean(),
                       ray_sources=np.bincount(idx[valid],minlength=len(images)).tolist())

def observed(i):
    name=SCENES[i]['id']
    pano=np.array(Image.open('panos/'+name+'.png').convert('RGB'))
    direction=1 if i%2==0 else -1
    yaw0=(i*73)%360
    # A prior sweep away from a place, followed by a return. No exact target pose in history.
    angles=direction*np.array([45.,22.,-32.,-12.,0.])
    query=direction*np.linspace(4.,20.,T)
    history=np.stack([render(pano,yaw0+a) for a in angles])
    return history,angles,query

def scene(i,truth=False):
    name=SCENES[i]['id']
    history,angles,query=observed(i)
    memory,meta=retrieve(history,angles,query)
    meta.update(scene=name,index=i,angles=angles.tolist(),query=query.tolist())
    if truth:
        pano=np.array(Image.open('panos/'+name+'.png').convert('RGB'))
        yaw0=(i*73)%360
        return memory,meta,np.stack([render(pano,yaw0+a) for a in query]),history
    return memory,meta
