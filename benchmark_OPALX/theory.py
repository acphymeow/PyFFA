"""Fixed-input first-order KV tune-shift estimate; no CLI parameters."""
from pathlib import Path
import json, math
import numpy as np

ROOT=Path(__file__).resolve().parent
N=2.08e13
SIGMA_S_M=1.5
KINETIC_MEV=300.
EMITTANCES=(50,70,90)  # geometric RMS, micrometers; no extra pi
BARE=np.array([3.233,2.813])


def main():
    ref=ROOT/'output/inputs/lattice/FD16/resultsSEO_noError'
    br,bz=[np.loadtxt(ref/n,skiprows=1) for n in ('BetaFuncR.txt','BetaFuncZ.txt')]
    r,pr=[np.loadtxt(ref/n,skiprows=1) for n in ('SEO_r.txt','SEO_pr.txt')]
    assert all(t[2,0]==KINETIC_MEV for t in (br,bz,r,pr))
    phi=br[0,1:]; angle=np.deg2rad(phi)
    bx,bzv=br[2,1:],bz[2,1:]
    radius=np.interp(angle,r[0,1:],r[2,1:])
    radial_momentum=np.interp(angle,pr[0,1:],pr[2,1:])
    ds_dphi=radius/np.sqrt(1-radial_momentum**2)
    cells=360/(phi[-1]-phi[0])
    gamma=1+KINETIC_MEV/938.2720813; beta=np.sqrt(1-gamma**-2)
    e,eps0,mp,c=1.602176634e-19,8.8541878128e-12,1.67262192369e-27,299792458.
    rp=e*e/(4*np.pi*eps0*mp*c*c)
    density=N/(np.sqrt(2*np.pi)*SIGMA_S_M)
    # Exact center marginal of a 2D Gaussian cut at normalized radius 4.
    cut_factor=math.erf(4/np.sqrt(2))/(1-np.exp(-8))
    result=dict(scope='Frozen zero-current KV first-order center-slice estimate; no dispersion broadening or self-consistent SC matching.',
        N=N,sigma_s_parent_m=SIGMA_S_M,line_number_density_per_m=float(density),gamma=float(gamma),beta=float(beta),
        classical_proton_radius_m=float(rp),twoD_gaussian_cut_center_factor=float(cut_factor),cases={})
    for emit in EMITTANCES:
        sx,sz=np.sqrt(bx*emit*1e-6),np.sqrt(bzv*emit*1e-6)
        kx=-rp*density/(beta**2*gamma**3*sx*(sx+sz))
        kz=-rp*density/(beta**2*gamma**3*sz*(sx+sz))
        dq=cells*np.array([np.trapz(bx*kx*ds_dphi,angle),np.trapz(bzv*kz*ds_dphi,angle)])/(4*np.pi)
        result['cases'][str(emit)]=dict(delta_Q_ideal_Gaussian=dq.tolist(),delta_Q_2D_cut=(dq*cut_factor).tolist(),
            tunes_2D_cut=(BARE+dq*cut_factor).tolist())
    result['integrated_C_m']=float(cells*np.trapz(ds_dphi,angle))
    out=ROOT/'output/theory.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
