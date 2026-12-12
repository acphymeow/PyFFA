"""Generate a fresh KV x longitudinal-2D-Gaussian bunch in memory.

Only the configured parameters and orbit/Twiss tables from main_SEO.py are
read. No saved particle distribution and no fixed random seed are used.
"""
from pathlib import Path
import argparse,json
import numpy as np

def table_value(folder,name,energy):
    table=np.loadtxt(folder/name,skiprows=1)
    assert energy.min()>=table[1,0] and energy.max()<=table[-1,0]
    # Injection is at azimuth zero for this benchmark.
    at_injection=np.array([np.interp(0.,table[0,1:],row) for row in table[1:,1:]])
    return np.interp(energy,table[1:,0],at_injection)

def generate(config):
    bunch=config['BunchPara']
    assert bunch['TransverseDistType']=='kv' and bunch['LongitudeDistType']=='gauss2d'
    rng=np.random.default_rng()  # Fresh system entropy; deliberately no seed.
    n=bunch['ParticleNum']
    energy0=config['track']['start_EkMeV']
    rest=938.2720813
    speed=299792458*np.sqrt(1-(rest/(rest+energy0))**2)
    sigma_t_ns=bunch['LongitudeSigmaS_m']/speed*1e9
    longitudinal=[]
    remaining=n
    while remaining:
        trial=rng.normal(size=(max(1024,int(remaining*1.05)),2))
        accepted=trial[np.sum(trial**2,axis=1)<=bunch['LongitudeCutSigma']**2][:remaining]
        longitudinal.append(accepted)
        remaining-=len(accepted)
    ab=np.concatenate(longitudinal)
    rho=bunch['LongitudeRhoTE']
    time_ns=bunch['InjTimeNanoSec']+sigma_t_ns*ab[:,0]
    delta_energy=bunch['LongitudeSigmaEk_MeV']*(rho*ab[:,0]+np.sqrt(1-rho**2)*ab[:,1])
    energy=energy0+delta_energy

    sphere=rng.normal(size=(n,4))
    sphere/=np.linalg.norm(sphere,axis=1)[:,None]
    emittances=(bunch['TransverseREmit'],bunch['TransverseZEmit'])
    folder=Path(config['BmapAndSEO']['maps'])/config['BmapAndSEO']['SEO_FileName']
    transverse=[]
    for plane in (0,1):
        normalized=sphere*np.sqrt(4*emittances[plane]*1e-6)
        beta=table_value(folder,('BetaFuncR.txt','BetaFuncZ.txt')[plane],energy)
        alpha=table_value(folder,('AlphaFuncR.txt','AlphaFuncZ.txt')[plane],energy)
        x=np.sqrt(beta)*normalized[:,2*plane]
        angle=(normalized[:,2*plane+1]-alpha*normalized[:,2*plane])/np.sqrt(beta)
        transverse.extend([x,angle])
    x,px,z,pz=transverse
    r0=table_value(folder,'SEO_r.txt',energy)
    p0=table_value(folder,'SEO_pr.txt',energy)
    particles=np.zeros((n,16))
    particles[:,0]=r0+x
    particles[:,1]=np.arcsin(p0)+px
    particles[:,2]=z
    particles[:,3]=pz
    particles[:,5]=energy
    particles[:,6]=time_ns
    particles=particles[np.argsort(time_ns)]
    particles[:,14]=np.arange(n)
    particles[:,15]=np.arange(n)
    assert np.isfinite(particles).all()
    report=dict(macroparticles=n,total_protons=n*bunch['ParticleDensity'],random_seed=None,
        distribution='4D KV x truncated longitudinal 2D Gaussian',
        sigma_s_m=float(time_ns.std()*speed*1e-9),sigma_E_MeV=float(energy.std()),
        rho_t_E=float(np.corrcoef(time_ns,energy)[0,1]),energy_mean_MeV=float(energy.mean()),
        geometric_rms_emittance_mm_mrad=[float(np.sqrt(np.linalg.det(np.cov(np.column_stack(pair),rowvar=False,bias=True)))*1e6) for pair in ((x,px),(z,pz))])
    return particles,report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Check fresh initial bunches; no particles are saved.')
    parser.add_argument('-j',required=True)
    config=json.loads(Path(parser.parse_args().j).read_text())
    particles,report=generate(config)
    print(json.dumps(report),flush=True)
