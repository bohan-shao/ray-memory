"""Prepare small tone-mapped CC0 equirectangular references from Poly Haven."""
import concurrent.futures, hashlib, json, subprocess
from pathlib import Path
import cv2, numpy as np
NAMES='brown_photostudio_07 potsdamer_platz old_hall industrial_sunset_02 modern_buildings_2 abandoned_hall_01 studio_country_hall derelict_underpass venice_sunset peppermint_powerplant small_hangar_01 kiara_1_dawn rathaus thatch_chapel cobblestone_street_night'.split()
def download(url):
    return subprocess.check_output(['curl','--connect-timeout','12','-fsSL','--max-time','65','-A','AcademicCameraStudy/1.0',url])
def fetch(name):
    try:
        d=json.loads(download('https://api.polyhaven.com/files/'+name))['hdri']['1k']['hdr']
        b=download(d['url'])
        assert hashlib.md5(b).hexdigest()==d['md5']
        img=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_UNCHANGED)
        assert img.shape[1]==img.shape[0]*2
        lin=np.maximum(img,0)/max(1e-6,np.percentile(img,55))*0.26
        rgb=np.clip((lin/(1+lin))**(1/2.2)*255,0,255).astype('uint8')
        cv2.imwrite('panos/'+name+'.png',rgb)
        print(name, img.shape,flush=True)
        return {'id':name,'url':d['url'],'page':'https://polyhaven.com/a/'+name,'sha256':hashlib.sha256(b).hexdigest()}
    except Exception as ex:
        print(name,repr(ex),flush=True)
if __name__=='__main__':
    Path('panos').mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        rows=list(filter(None,pool.map(fetch,NAMES)))
    Path('panos/sources.json').write_text(json.dumps(rows,indent=2))
