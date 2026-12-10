"""Generate auditable KV x longitudinal-2D-Gaussian initial files. No CLI.

Longitudinal covariance matches the linearized two-gap 100 kV stationary
bucket at the injection section. The nonlinear RF map is a separate check.
Transverse KV coordinates are placed relative to each particle's energy SEO.
"""
from pathlib import Path
import json,hashlib,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent/'output/generated_initial'
REF=Path(__file__).resolve().parent/'inputs/lattice/FD16/resultsSEO_noError'
OUT=ROOT/'initial'
SEED=20261207
CASES=(50,70,90)
MACROS=200000
TOTAL_PROTONS=2.08e13
EK_MEV=300.
REST_MEV=938.2720813
SIGMA_S_M=1.5
CUT_RADIUS_SIGMA=4.
V_GAP_MEV=.05
GAP_AZIMUTH_DEG=(20.,200.)
HARMONIC=1
TURNS=400


def table_value(name,energies,phi_deg=0.):
    a=np.loadtxt(REF/name,skiprows=1)
    row=np.array([np.interp(phi_deg,a[0,1:],r) for r in a[1:,1:]])
    assert min(energies)>=a[1,0] and max(energies)<=a[-1,0]
    return np.interp(energies,a[1:,0],row)


def match_bucket():
    a=np.loadtxt(REF/'SEO_ini.txt',skiprows=2)
    i=np.flatnonzero(a[:,1]==EK_MEV).item()
    t0_ns=1e9/a[i,4];circ=a[i,8]
    # Local quadratic derivative using the actual neighboring SEO frequencies.
    local=a[i-1:i+2];coef=np.polyfit(local[:,1]-EK_MEV,1e9/local[:,4],2)
    tprime=coef[1]
    beta_rel=np.sqrt(1-(REST_MEV/(EK_MEV+REST_MEV))**2)
    speed=299792458*beta_rel
    eta=tprime/t0_ns*beta_rel**2*(EK_MEV+REST_MEV)
    # Path fractions to the two cavities, integrated on the 300 MeV SEO.
    r=np.loadtxt(REF/'SEO_r.txt',skiprows=1)
    p=np.loadtxt(REF/'SEO_pr.txt',skiprows=1)
    phi=r[0,1:];rr=np.array([np.interp(EK_MEV,r[1:,0],r[1:,j]) for j in range(1,r.shape[1])])
    pp=np.array([np.interp(EK_MEV,p[1:,0],p[1:,j]) for j in range(1,p.shape[1])])
    ds=rr/np.sqrt(1-pp**2)
    ss=np.r_[0,np.cumsum((ds[:-1]+ds[1:])*.5*np.diff(phi))]
    sectors=round(2*np.pi/(phi[-1]-phi[0]));cell=ss[-1]
    fractions=[]
    for angle in np.deg2rad(GAP_AZIMUTH_DEG):
        n=int(angle//phi[-1]);remaining=angle-n*phi[-1]
        fractions.append((n*cell+np.interp(remaining,phi,ss))/(sectors*cell))
    drift_fractions=np.diff([0,*fractions,1.])
    omega=2*np.pi*HARMONIC/t0_ns
    kick=np.array([[1.,0.],[V_GAP_MEV*omega,1.]])
    matrix=np.eye(2)
    for j,frac in enumerate(drift_fractions):
        drift=np.array([[1.,frac*tprime],[0.,1.]])
        matrix=drift@matrix
        if j<2:matrix=kick@matrix
    c=np.trace(matrix)/2
    assert abs(c)<1 and abs(np.linalg.det(matrix)-1)<1e-12
    sinmu=np.sign(matrix[0,1])*np.sqrt(1-c*c)
    beta=matrix[0,1]/sinmu;alpha=(matrix[0,0]-matrix[1,1])/(2*sinmu)
    gamma=-matrix[1,0]/sinmu
    sigma_t=SIGMA_S_M/speed*1e9
    emit=sigma_t**2/beta
    cov=emit*np.array([[beta,-alpha],[-alpha,gamma]])
    assert np.max(abs(matrix@cov@matrix.T-cov))<1e-10
    qs=abs(np.arccos(c))/(2*np.pi)
    vtotal=2*V_GAP_MEV
    height=2*np.sqrt(vtotal*beta_rel**2*(EK_MEV+REST_MEV)/(2*np.pi*HARMONIC*abs(eta)))
    return dict(energy_MeV=EK_MEV,reference_period_ns=t0_ns,circumference_m=circ,
        beta_rel=beta_rel,speed_m_s=speed,slip_factor=eta,period_polynomial_ns=coef.tolist(),
        gap_path_fractions=fractions,drift_fractions=drift_fractions.tolist(),
        RF_kV_per_gap=50.,RF_kV_total_per_turn=100.,synchronous_phase_deg=0.,harmonic=HARMONIC,
        synchrotron_tune=qs,synchrotron_period_turns=1/qs,bucket_half_height_MeV=height,
        sigma_s_parent_m=SIGMA_S_M,sigma_t_parent_ns=sigma_t,
        sigma_E_parent_MeV=float(np.sqrt(cov[1,1])),rho_t_E=float(cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])),
        covariance_t_ns_E_MeV=cov.tolist(),linear_map=matrix.tolist(),twiss_alpha=alpha,twiss_beta_ns_per_MeV=beta,
        cut_radius_sigma=CUT_RADIUS_SIGMA,source='Actual SEO period derivative; two discrete 50 kV gaps; small-amplitude periodic covariance at phi=0')


def nonlinear_check(u,match):
    sample=u[:20000].copy();t=sample[:,0];de=sample[:,1]
    initial=np.array([t.std(),de.std()]);stats=[]
    omega=2*np.pi/match['reference_period_ns'];coef=np.asarray(match['period_polynomial_ns'])
    for turn in range(TURNS):
        for j,frac in enumerate(match['drift_fractions']):
            t+=frac*(np.polyval(coef,de)-match['reference_period_ns'])
            if j<2:de+=V_GAP_MEV*np.sin(omega*t)
        stats.append([turn+1,t.std()/initial[0],de.std()/initial[1]])
    a=np.asarray(stats)
    return a,dict(particles=len(sample),turns=TURNS,max_relative_sigma_t_change=float(np.max(abs(a[:,1]-1))),
        max_relative_sigma_E_change=float(np.max(abs(a[:,2]-1))),scope='RF-only 1D two-gap nonlinear map check; not a 3D SC tracking result')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    match=match_bucket()
    rng=np.random.RandomState(SEED)
    long=[];left=MACROS
    while left:
        z=rng.normal(size=(max(1024,int(left*1.05)),2))
        z=z[np.sum(z*z,axis=1)<=CUT_RADIUS_SIGMA**2][:left]
        long.append(z);left-=len(z)
    z=np.concatenate(long);u=z@np.linalg.cholesky(match['covariance_t_ns_E_MeV']).T
    energy=EK_MEV+u[:,1];times=u[:,0]
    phase=2*np.pi*times/match['reference_period_ns']
    bucket_ratio=(u[:,1]/match['bucket_half_height_MeV'])**2+np.sin(phase/2)**2
    assert np.max(bucket_ratio)<1
    assert abs(times.mean())<.1 and abs(energy.mean()-EK_MEV)<.01
    check,check_stats=nonlinear_check(u,match)
    assert max(check_stats['max_relative_sigma_t_change'],check_stats['max_relative_sigma_E_change'])<.05
    match['nonlinear_RF_map_check']=check_stats
    (ROOT/'bucket_match.json').write_text(json.dumps(match,indent=2)+'\n')
    np.savetxt(ROOT/'RF_only_envelope_check.csv',check,delimiter=',',header='turn,sigma_t_ratio,sigma_E_ratio',comments='')
    vrng=np.random.RandomState(SEED+1)
    sphere=vrng.normal(size=(MACROS,4));sphere/=np.linalg.norm(sphere,axis=1)[:,None]
    r0=table_value('SEO_r.txt',energy);p0=table_value('SEO_pr.txt',energy)
    all_stats={}
    for e in CASES:
        # 4D KV shell: radius sqrt(4*epsilon), giving rms epsilon per plane.
        normal=sphere*np.sqrt(4*e*1e-6)
        transverse=[]
        for plane in (0,1):
            b=table_value(('BetaFuncR.txt','BetaFuncZ.txt')[plane],energy)
            a=table_value(('AlphaFuncR.txt','AlphaFuncZ.txt')[plane],energy)
            x=np.sqrt(b)*normal[:,2*plane]
            p=(normal[:,2*plane+1]-a*normal[:,2*plane])/np.sqrt(b)
            transverse.extend([x,p])
        x,px,zz,pz=transverse
        # SEO stores P_r/P, while the tracking input stores trajectory angle.
        data=np.column_stack([r0+x,np.arcsin(p0)+px,zz,pz,np.zeros(MACROS),energy,times,np.arange(MACROS)])
        data=data[np.argsort(data[:,6])];data[:,7]=np.arange(MACROS)
        target=OUT/f'kv{e}_initial.txt'
        np.savetxt(target,data,fmt='%.12g',header='r_m pr z_m pz phi_rad Ek_MeV inj_time_ns global_id; full intensity in one batch; transverse relative to energy-dependent SEO')
        eps=[float(np.sqrt(np.linalg.det(np.cov(np.column_stack(pair),rowvar=False,bias=True)))*1e6) for pair in ((x,px),(zz,pz))]
        stats=dict(macros=MACROS,total_protons=TOTAL_PROTONS,weight=TOTAL_PROTONS/MACROS,seed=SEED,
            transverse_geometric_rms_target_um=e,transverse_geometric_rms_sample_um=eps,
            longitudinal_sigma_s_m=float(times.std()*match['speed_m_s']*1e-9),sigma_E_MeV=float(energy.std()),
            energy_mean_MeV=float(energy.mean()),rho_t_E=float(np.corrcoef(times,energy)[0,1]),
            max_bucket_normalized_invariant=float(np.max(bucket_ratio)),all_particles_inside_bucket=True,
            file=str(target.name),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        all_stats[str(e)]=stats
    (ROOT/'initial_checks.json').write_text(json.dumps(all_stats,indent=2)+'\n')
    fig,axs=plt.subplots(1,3,figsize=(16,4.5),layout='constrained')
    axs[0].hist2d(times*match['speed_m_s']*1e-9,u[:,1],bins=150,cmap='viridis',cmin=1)
    axs[0].set(xlabel='Initial longitudinal position [m]',ylabel='Energy offset [MeV]',title='Truncated 2D Gaussian (zoom)')
    s=np.linspace(-match['circumference_m']/2,match['circumference_m']/2,501);ph=2*np.pi*s/match['circumference_m']
    env=match['bucket_half_height_MeV']*np.cos(ph/2)
    axs[1].scatter(times[::10]*match['speed_m_s']*1e-9,u[::10,1],s=.3,alpha=.3)
    axs[1].plot(s,env,'r--',lw=1,label='100 kV RF separatrix');axs[1].plot(s,-env,'r--',lw=1)
    axs[1].set(xlabel='Longitudinal position [m]',ylabel='Energy offset [MeV]',title='Bucket containment');axs[1].legend()
    axs[2].plot(check[:,0],check[:,1],label='RMS bunch length');axs[2].plot(check[:,0],check[:,2],label='RMS energy spread')
    axs[2].set(xlabel='Turn',ylabel='RMS / initial RMS',title='RF-only nonlinear map check');axs[2].legend();axs[2].grid(alpha=.2)
    fig.savefig(ROOT/'initial_bucket_matching.png',dpi=180);plt.close(fig)
    print(json.dumps(dict(bucket=match,initial=all_stats),indent=2))


if __name__=='__main__':main()
