"""Download to RAM in a Slurm job, checking the pinned LFS digest before decoding."""
import io, hashlib, subprocess, time
from pathlib import Path

def fetch(name):
    meta={n:(sha,url) for n,sha,url in (row.split() for row in Path("weights.tsv").read_text().splitlines())}
    sha,url=meta[name]
    print('fetch',name,flush=True)
    t=time.time()
    buf=io.BytesIO()
    h=hashlib.sha256()
    path=Path("weights")/name
    if path.exists():
        stream=path.open('rb')
    else:
        proc=subprocess.Popen(['curl','-sfSL','--connect-timeout','15','--max-time','900',url],stdout=subprocess.PIPE)
        stream=proc.stdout
    with stream:
        while part:=stream.read(4<<20):
            h.update(part)
            buf.write(part)
    if not path.exists():
        assert proc.wait()==0
    assert sha!='-' and h.hexdigest()==sha, (name,buf.tell())
    print('verified', name,buf.tell(),round(time.time()-t,2),flush=True)
    buf.seek(0)
    return buf
