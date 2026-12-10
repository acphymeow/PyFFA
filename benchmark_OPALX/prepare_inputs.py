"""Download individual frozen input files; no archive extraction or HPC paths."""
from pathlib import Path
import hashlib,json,urllib.request,shutil
ROOT=Path(__file__).resolve().parent
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def verify():
    manifest=json.loads((ROOT/'inputs/manifest.json').read_text())
    for row in manifest['files']:
        p=ROOT/'inputs'/row['path']
        assert p.stat().st_size==row['bytes'] and digest(p)==row['sha256'],p
    return manifest
def main():
    manifest=json.loads((ROOT/'inputs/manifest.json').read_text())
    for row in manifest['files']:
        p=ROOT/'inputs'/row['path']
        if p.exists():
            assert p.stat().st_size==row['bytes'] and digest(p)==row['sha256'],p
            continue
        p.parent.mkdir(parents=True,exist_ok=True)
        temporary=p.with_name(p.name+'.download')
        request=urllib.request.Request(manifest['base_url']+row['asset'],headers={'User-Agent':'PyFFA-OPALX-benchmark'})
        with urllib.request.urlopen(request,timeout=180) as src,temporary.open('wb') as dst:shutil.copyfileobj(src,dst)
        assert temporary.stat().st_size==row['bytes'] and digest(temporary)==row['sha256'],temporary
        temporary.replace(p)
        print('VERIFIED',row['path'],flush=True)
    verify();print('All frozen inputs verified.')
if __name__=='__main__':main()
