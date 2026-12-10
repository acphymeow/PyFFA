"""Generate lattice/SEO/RF/initial inputs locally on the computing host.

No input download, archived-field copy, or reference trajectory is used.
Each completed stage is recorded to allow restarting a long build.
"""
from pathlib import Path
import os,sys,json,subprocess,hashlib
import settings as S

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def recipe_hash():
    return hashlib.sha256(b''.join(p.read_bytes() for p in sorted((S.ROOT/'recipes').glob('*.json')))).hexdigest()

def verify():
    manifest=json.loads((S.INPUTS/'manifest.json').read_text())
    assert manifest['recipe_sha256']==recipe_hash(),'Generation recipe changed; preserve old inputs and generate in a new output directory.'
    for row in manifest['files']:
        p=S.INPUTS/row['path']
        assert p.stat().st_size==row['bytes'] and digest(p)==row['sha256'],p
    return manifest

def main():
    if (S.INPUTS/'manifest.json').exists():
        verify();print('Generated inputs already verified.');return
    S.INPUTS.mkdir(parents=True,exist_ok=True)
    logs=S.INPUTS/'logs';logs.mkdir(exist_ok=True)
    # SEO is already parallel across MPI ranks; nested Numba pools oversubscribe
    # the node and make the small orbit interpolation kernels much slower.
    env=dict(os.environ,MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    env['PYTHONPATH']=os.pathsep.join((str(S.REPOSITORY/'src'),str(S.REPOSITORY/'examples'),str(S.ROOT)))
    b=json.loads((S.ROOT/'recipes/bmap.json').read_text())
    assert b['Bmap']['Type']=='SCALE'
    b['config']['folder']=str(S.INPUTS/'lattice/FD16')
    b['Bmap']['B0_T']=b['Bmap']['B0_max_T']/b['Bmap']['R0_m']**b['Bmap']['k_value']
    b['Bmap']['coefficients_tupel']=[b['Bmap']['B0_T'],b['Bmap']['k_value']]
    b['Bmap']['Bmean']=None;b['Bmap']['r_axis']=None
    bfile=S.INPUTS/'bmap_recipe.json'
    bfile.write_text(json.dumps(b,indent=2)+'\n')
    seo=json.loads((S.ROOT/'recipes/seo.json').read_text())
    seo['config']['Bmap_path']=str(S.INPUTS/'lattice/FD16')
    sfile=S.INPUTS/'seo_recipe.json';sfile.write_text(json.dumps(seo,indent=2)+'\n')
    rf=json.loads((S.ROOT/'recipes/rf.json').read_text())
    rf['Emap']['Bmap_fold']=str(S.INPUTS/'lattice/FD16')
    rf['Emap']['emap_save_dir']=str(S.INPUTS/'rf')
    rf['config']['filename']=str(S.INPUTS/'rf/FrequencyCurve_Lpaint_1.txt')
    rfile=S.INPUTS/'rf_recipe.json';rfile.write_text(json.dumps(rf,indent=2)+'\n')
    progress=S.INPUTS/'generation_progress.json'
    status=json.loads(progress.read_text()) if progress.exists() else dict(recipe_sha256=recipe_hash(),completed=[])
    assert status['recipe_sha256']==recipe_hash()
    stages=[('bmap',[sys.executable,str(S.REPOSITORY/'examples/main_Bmap.py'),'-j',str(bfile)]),
            ('seo',['mpirun','-np',str(S.SEO_MPI_RANKS),sys.executable,str(S.REPOSITORY/'examples/main_SEO.py'),'-j',str(sfile)]),
            ('rf',[sys.executable,str(S.REPOSITORY/'examples/main_Emap.py'),'-j',str(rfile)]),
            ('initial',[sys.executable,str(S.ROOT/'generate_initial.py')])]
    for name,command in stages:
        if name in status['completed']:continue
        print('GENERATING',name,flush=True)
        with (logs/f'{name}.log').open('w') as log:
            subprocess.run(command,cwd=S.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        status['completed'].append(name);progress.write_text(json.dumps(status,indent=2)+'\n')
        print('GENERATED',name,flush=True)
    paths=[p for folder in ('lattice','rf','initial') for p in sorted((S.INPUTS/folder).rglob('*')) if p.is_file()]
    paths.extend([S.INPUTS/'bucket_match.json',S.INPUTS/'initial_checks.json'])
    files=[dict(path=p.relative_to(S.INPUTS).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in paths]
    commit=subprocess.check_output(['git','-C',str(S.REPOSITORY),'rev-parse','HEAD'],text=True).strip()
    manifest=dict(generated_on_computing_host=True,source_commit=commit,recipe_sha256=recipe_hash(),files=files)
    (S.INPUTS/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    verify();print('ALL_INPUTS_GENERATED_AND_VERIFIED',len(files),flush=True)

if __name__=='__main__':main()
