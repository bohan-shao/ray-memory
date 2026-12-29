import json,csv
import numpy as np
from pathlib import Path
p=Path('server')
bench=[json.loads(line) for line in (p/'gpu.jsonl').read_text().splitlines()]
reader=json.loads((p/'reader.json').read_text())
sizes=[810,1620,2430,3290,8100]
assert len(bench)==25 and {(x['scene'],x['size']) for x in bench}=={(i,n) for i in [2,5,8,11,14] for n in sizes}
assert len(reader)==325 and len({(x['scene'],x['size'],x['rep']) for x in reader})==325
assert all(x['physical_original_bytes']==259200 and x['payload_bytes']==32*x['size'] and np.isfinite(x['frame_mean']) for x in bench)
def series(n,key):
    a=np.array([x[key] for x in sorted(bench,key=lambda x:x['scene']) if x['size']==n])
    assert np.isfinite(a).all()
    return a
print(bench[0]['gpu'],bench[0]['torch'])
with (p/'summary.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['size','metric','median','min','max','median_paired_diff_vs_full','paired_min','paired_max'])
    for n in sizes:
        for k in ['reader_ms','retrieval_ms','gather_ms','encode_ms','sample_ms','total_ms','peak_bytes','reserved_bytes','packed_alloc_bytes','payload_bytes','pack_ms']:
            def values(size):
                if k=='reader_ms':
                    return np.array([np.median([x['lookup_ms'] for x in reader if x['scene']==i and x['size']==size]) for i in range(2,15)])
                return series(size,k)
            x=values(n)
            d=x-values(8100)
            row=[n,k,np.median(x),min(x),max(x),np.median(d),min(d),max(d)]
            w.writerow(row)
            print(n,k,*[round(float(v),4) for v in row[2:]])
