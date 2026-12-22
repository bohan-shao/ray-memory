"""Single optical center: deduplicate VAE-grid records in the earlier cameras."""
import numpy as np
from geometry import H,W,F
h,w=H//8,W//8
u,v=np.meshgrid((np.arange(w)+.5-w/2)*8/F,(np.arange(h)+.5-h/2)*8/F)

def coordinates(src,dst):
    a=np.deg2rad(dst-src)
    depth=np.cos(a)-np.sin(a)*u
    x=(np.cos(a)*u+np.sin(a))/depth*F/8+w/2
    y=v/depth*F/8+h/2
    ok=(depth>0)&(x>=0)&(x<w)&(y>=0)&(y<h)
    return x,y,ok

def unit_rays(angle):
    lon=np.arctan(u)-np.deg2rad(angle)
    lat=np.arctan2(v,np.sqrt(1+u*u))
    return np.stack([np.sin(lon)*np.cos(lat), np.sin(lat),np.cos(lon)*np.cos(lat)],-1).reshape(-1,3)

def bank(angles,center,merge,budget=None):
    kept=[]
    for i,ang in enumerate(angles):
        live=np.ones((h,w),bool)
        if merge:
            for j in range(i):
                x,y,ok=coordinates(ang,angles[j])
                # With a common origin the same-ray branch needs no depth/appearance test.
                live[ok]&=~kept[j][y[ok].astype(int),x[ok].astype(int)]
        kept.append(live)
    ids=np.flatnonzero(kept)
    if budget is not None:
        if not 0 < budget <= len(ids):
            raise ValueError("Budget is outside the available pool")
        # A fixed permutation makes smaller pools subsets of the larger pools.
        keep = np.random.default_rng(37).permutation(len(ids))[:budget]
        ids = ids[np.sort(keep)]
    rays=np.vstack([unit_rays(a) for a in angles])[ids]
    visible=np.concatenate([coordinates(a,center)[2].ravel() for a in angles])[ids]
    pool=ids[visible]
    target=unit_rays(center)
    # Read a single virtual view. Select closest visible ray by cosine for each cell.
    choice=np.concatenate([(chunk@rays[visible].T).argmax(1) for chunk in np.array_split(target,12)])
    selected=pool[choice]
    return selected,dict(written=int(np.size(kept)),retained=len(ids),visible=len(pool),
                         unique_read=len(np.unique(selected)))
