"""Plot the complete three-case result and compare with the archived baseline.

Set USE_REFERENCE=True for a quick plot without tracking. Otherwise all three
new completed cases are required; there is no silent fallback to reference data.
"""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import settings as S

USE_REFERENCE=False
CASES=(50,70,90)
XLIM=(2.70,3.28)
YLIM=(2.25,2.90)
BINS=240

def draw(use_reference=USE_REFERENCE):
    root=S.ROOT/'output'/('reference_preview' if use_reference else 'comparison')
    root.mkdir(parents=True,exist_ok=True)
    theory=json.loads((S.ROOT/('reference_results/theory.json' if use_reference else 'output/theory.json')).read_text())
    acceptance=json.loads((S.ROOT/'reference_results/provenance.json').read_text())['acceptance']
    data={};metrics=[];peaks=[]
    for emit in CASES:
        source=S.ROOT/f'reference_results/kv{emit}.csv' if use_reference else S.ROOT/f'output/kv{emit}/tunes.csv'
        a=np.genfromtxt(source,delimiter=',',names=True)
        q=np.column_stack((a['rotation_Qx'],a['rotation_Qz']))
        assert len(q)==25000 and np.isfinite(q).all()
        ref=np.genfromtxt(S.ROOT/f'reference_results/kv{emit}.csv',delimiter=',',names=True)
        assert np.array_equal(a['global_id'],ref['global_id'])
        reference=np.column_stack((ref['rotation_Qx'],ref['rotation_Qz']))
        grid=np.linspace(.01,.99,99);difference=np.quantile(q,grid,axis=0)-np.quantile(reference,grid,axis=0)
        med=abs(np.median(q,axis=0)-np.median(reference,axis=0))
        maximum=abs(difference).max(axis=0);w1=abs(difference).mean(axis=0)
        passed=bool(np.all(med<=acceptance['max_abs_median_difference']) and np.all(maximum<=acceptance['max_abs_quantile_difference']) and np.all(w1<=acceptance['max_quantile_W1']))
        metrics.append(dict(emittance=emit,median_abs_difference=med.tolist(),max_p01_p99_quantile_difference=maximum.tolist(),quantile_W1=w1.tolist(),acceptance_passed=passed))
        selected=int(np.argmin(q.sum(axis=1)));point=q[selected];th=theory['cases'][str(emit)]['tunes_2D_cut']
        peaks.append(dict(emittance=emit,global_id=int(a['global_id'][selected]),PIC_Qx=float(point[0]),PIC_Qz=float(point[1]),delta_Qx=float(point[0]-S.BARE_TUNES[0]),delta_Qz=float(point[1]-S.BARE_TUNES[1]),theory_Qx=th[0],theory_Qz=th[1]))
        data[emit]=(q,point,th)
    edges=[np.linspace(*XLIM,BINS+1),np.linspace(*YLIM,BINS+1)]
    maximum=max(np.histogram2d(*q.T,bins=edges)[0].max() for q,_,_ in data.values())
    norm=LogNorm(vmin=1,vmax=maximum)
    fig,axes=plt.subplots(1,3,figsize=(14.5,5.1),constrained_layout=True,sharex=True,sharey=True)
    for ax,emit in zip(axes,CASES):
        q,point,th=data[emit]
        im=ax.hist2d(*q.T,bins=edges,cmin=1,norm=norm,cmap='viridis')[3]
        ax.plot([S.BARE_TUNES[0],th[0]],[S.BARE_TUNES[1],th[1]],'r--',lw=1.3)
        ax.plot(*S.BARE_TUNES,'o',mfc='none',mec='#0072B2',ms=8,label='Rounded bare tune')
        ax.plot(*th,'*',color='#ed37ac',mec='black',ms=16,label='Initial KV theory: max shift')
        ax.plot(*point,'X',color='#00cfe8',mec='black',ms=10,label='PIC sample: max combined shift')
        ax.set(xlim=XLIM,ylim=YLIM,xlabel=r'$\overline{Q}_x$',ylabel=r'$\overline{Q}_z$',title=f'Geometric rms emittance {emit} mm mrad')
        ax.legend(loc='upper left',fontsize=8);ax.grid(alpha=.15)
        ax.text(.97,.08,f'PIC: ({point[0]:.4f}, {point[1]:.4f})',transform=ax.transAxes,ha='right',fontsize=9)
        ax.text(.97,.035,f'Theory: ({th[0]:.4f}, {th[1]:.4f})',transform=ax.transAxes,ha='right',fontsize=9)
    fig.colorbar(im,ax=list(axes),label='Particles / bin',shrink=.88)
    label='Archived a998c92 baseline' if use_reference else 'Current checkout: new tracking'
    fig.suptitle(f'{label}\nFirst 100-turn mean phase-advance tunes; all 25,000 recorded IDs per case',fontsize=13)
    fig.supxlabel('PIC marker: actual particle minimizing Qx + Qz. Theory: initial KV, peak line density, first-order estimate.',fontsize=10)
    fig.savefig(root/'tune_footprint.png',dpi=190);fig.savefig(root/'tune_footprint.pdf');plt.close(fig)
    with (root/'PIC_max_tune_shift.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(peaks[0]));w.writeheader();w.writerows(peaks)
    report=dict(reference_preview=use_reference,metrics=metrics,acceptance=acceptance,all_passed=all(r['acceptance_passed'] for r in metrics),
        plot_limits=[XLIM,YLIM],points_outside_plot={str(e):int(np.sum((q[:,0]<XLIM[0])|(q[:,0]>XLIM[1])|(q[:,1]<YLIM[0])|(q[:,1]>YLIM[1]))) for e,(q,_,_) in data.items()},
        note='These distribution-level regression tolerances are not a physical solver-accuracy proof; phase averages and FFT peaks are different observables.')
    (root/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not use_reference:assert report['all_passed'],'Distribution regression thresholds failed; inspect differences before claiming reproduction.'

if __name__=='__main__':draw()
