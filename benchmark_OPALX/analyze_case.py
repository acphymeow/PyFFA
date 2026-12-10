"""Recompute first100-turn tunes and check the completed recorded sample."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import settings as S
from analysis_methods import bilinear,spectral_tune,rotation,read_particle

def main():
    assert S.TURNS>=100,'A smoke run is not a100-turn tune benchmark.'
    assert json.loads((S.CASE/'completed.json').read_text())['status']=='tracking_finished'
    cfg=json.loads((S.CASE/'config_track.json').read_text())
    seo=S.ROOT/'inputs/lattice/FD16'/cfg['BmapAndSEO']['SEO_FileName']
    tables={n:np.loadtxt(seo/n,skiprows=1) for n in ('SEO_r.txt','SEO_pr.txt','BetaFuncR.txt','AlphaFuncR.txt','BetaFuncZ.txt','AlphaFuncZ.txt')}
    files=sorted((S.CASE/'output/Tune_Dump').glob('particle_*.npz'))
    assert len(files)==S.RECORDED_PARTICLES
    blocks=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0,len(files),256):
            loaded=list(pool.map(read_particle,files[start:start+256]))
            ids=np.array([v[0] for v in loaded]);a=np.stack([v[1] for v in loaded]);phi=a[:,:,4]%(2*np.pi)
            r0=bilinear(tables['SEO_r.txt'],a[:,:,5],phi);p0=bilinear(tables['SEO_pr.txt'],a[:,:,5],phi)
            fft,hann,rot,radius,near,content=[np.empty((len(a),2)) for _ in range(6)]
            for plane,(x,p) in enumerate(((a[:,:,0]-r0,a[:,:,1]-np.arcsin(p0)),(a[:,:,2],a[:,:,3]))):
                bt=tables[('BetaFuncR.txt','BetaFuncZ.txt')[plane]];at=tables[('AlphaFuncR.txt','AlphaFuncZ.txt')[plane]]
                angle=(np.rad2deg(phi)-bt[0,1])%(bt[0,-1]-bt[0,1])+bt[0,1]
                beta=bilinear(bt,a[:,:,5],angle);alpha=bilinear(at,a[:,:,5],angle)
                signal=x/np.sqrt(beta)-1j*(alpha*x/np.sqrt(beta)+np.sqrt(beta)*p)
                fft[:,plane]=spectral_tune(signal,plane)[0]
                hann[:,plane],content[:,plane]=spectral_tune(signal,plane,hann=True)
                rot[:,plane],_,radius[:,plane],near[:,plane],_=rotation(signal,plane)
            blocks.append(np.column_stack((ids,fft,hann,rot,radius,near,content)))
    result=np.concatenate(blocks);result=result[np.argsort(result[:,0])]
    expected=cfg['DumpPara']['modules'][0]['num_particles_to_dump_global']
    assert np.array_equal(result[:,0],expected) and np.isfinite(result).all()
    header='global_id,FFT_Qx,FFT_Qz,Hann_Qx,Hann_Qz,rotation_Qx,rotation_Qz,min_radius_ratio_x,min_radius_ratio_z,near_branch_fraction_x,near_branch_fraction_z,separated_spectrum_ratio_x,separated_spectrum_ratio_z'
    np.savetxt(S.CASE/'tunes.csv',result,delimiter=',',header=header,comments='',fmt=['%d']+['%.12g']*12)
    snapshots=[]
    for folder in sorted((S.CASE/'output').glob('Bunch_Turn*')):
        parts=[]
        for path in folder.glob('*.npz'):
            with np.load(path) as f:parts.append(f['particles'])
        a=np.concatenate(parts)
        assert a.shape==(S.MACROPARTICLES,17) and np.isfinite(a).all()
        assert np.array_equal(np.sort(a[:,15]),np.arange(S.MACROPARTICLES))
        snapshots.append(dict(folder=folder.name,particles=len(a),finite=True))
    diagnostics=[json.loads(line) for line in (S.CASE/'sc_diagnostics.jsonl').read_text().splitlines()]
    assert diagnostics and all(d['finite'] and d['local_Es_max']==0 for d in diagnostics)
    report=dict(records_per_particle_used=101,turn_intervals=100,recorded_particles=len(result),
        snapshots=snapshots,SC_diagnostic_records=len(diagnostics),local_longitudinal_field_exactly_zero=True,
        no_particle_filtering=True,run_record=json.loads((S.CASE/'run_record.json').read_text()))
    (S.CASE/'analysis_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ANALYSIS_VALIDATED',S.EMITTANCE,len(result),flush=True)

if __name__=='__main__':main()
