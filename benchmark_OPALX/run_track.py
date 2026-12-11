"""Run saved KV-Gaussian particles through the production RK4 or Boris chain."""
import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import sys,json,hashlib,subprocess,platform
import numpy as np
from mpi4py import MPI
import settings as S
from prepare_inputs import verify
sys.path.insert(0,str(S.REPOSITORY/'src'))
sys.path.insert(0,str(S.REPOSITORY/'examples'))
import main_track
from FFAG_Bunch import FFAG_Bunch
comm=MPI.COMM_WORLD
assert Path(main_track.__file__).resolve()==S.REPOSITORY/'examples/main_track.py'
solve_sc=FFAG_Bunch.Build_2_5D_SliceGrid_sbs_new_fixProjection
sc_calls=0
def sc_check(self,forward,inverse):
    global sc_calls
    result=solve_sc(self,forward,inverse);sc_calls+=1
    if sc_calls<=3 or sc_calls%500==0:
        active=self.Step_SurviveFlag
        finite=comm.allreduce(bool(np.isfinite(self.LocalBunch[active,10:13]).all()),op=MPI.LAND)
        es=comm.allreduce(float(np.max(abs(result[9]))),op=MPI.MAX)
        count=comm.allreduce(int(active.sum()),op=MPI.SUM)
        assert finite and es==0 and self.enable_LSC is False
        if comm.rank==0:
            with (S.CASE/'sc_diagnostics.jsonl').open('a') as f:f.write(json.dumps(dict(call=sc_calls,particles=count,finite=finite,local_Es_max=es))+'\n')
    return result
def initial(parameters):
    # Only rank0 calls this function in current main: no MPI collectives here.
    assert comm.rank==0
    a=np.loadtxt(S.INPUTS/f'initial/kv{S.EMITTANCE}_initial.txt')
    assert a.shape==(S.MACROPARTICLES,8) and np.array_equal(a[:,7],np.arange(len(a)))
    assert np.all(np.diff(a[:,6])>=0) and not parameters['PaintEnable']
    assert parameters['ParticleNum']==len(a) and parameters['ParticleDensity']*len(a)==S.TOTAL_PROTONS
    matrix=np.zeros((len(a),16));matrix[:,:7]=a[:,:7];matrix[:,14:16]=a[:,7,None]
    return matrix
def main():
    if comm.rank==0:
        manifest=verify()
        assert not S.CASE.exists(),f'Output already exists: {S.CASE}. Preserve it and choose a new output before rerunning.'
        S.CASE.mkdir(parents=True)
        cfg=json.loads((S.ROOT/'recipes/track.json').read_text())
        cfg['track']['solver_type']=S.SOLVER_TYPE
        match=json.loads((S.INPUTS/'bucket_match.json').read_text());period=match['reference_period_ns']*1e-9
        cfg['BmapAndSEO']['maps']=str(S.INPUTS/'lattice/FD16')
        cfg['Emap']['maps']=str(S.INPUTS/'rf/FrequencyCurve_Lpaint_1.txt')
        cfg['BunchPara'].update(TransverseREmit=float(S.EMITTANCE),TransverseZEmit=float(S.EMITTANCE),ParticleNum=S.MACROPARTICLES,ParticleDensity=S.TOTAL_PROTONS/S.MACROPARTICLES)
        cfg['track']['stop_condition'].update(max_turn=S.TURNS+1,max_time=(S.TURNS+.35)*period)
        ids=[round(i*(S.MACROPARTICLES-1)/(S.RECORDED_PARTICLES-1)) for i in range(S.RECORDED_PARTICLES)]
        cfg['DumpPara']['modules']=[dict(type='PositionDump',start_time=cfg['track']['time_start'],end_time=(S.TURNS+.25)*period,num_particles_to_dump_global=ids,dump_azimuth=[30.],save_folder=str(S.CASE/'output/Tune_Dump'))]
        for turn in sorted(set([0,min(10,max(0,int(S.TURNS)-1)),max(0,int(S.TURNS)-1)])):
            cfg['DumpPara']['modules'].append(dict(type='PositionDumpBunch',start_time=turn*period,end_time=min(turn+1,S.TURNS+.25)*period,dump_azimuth=[90.],save_folder=str(S.CASE/f'output/Bunch_Turn{turn}')))
        (S.CASE/'config_track.json').write_text(json.dumps(cfg,indent=2)+'\n')
        commit=subprocess.check_output(['git','-C',str(S.REPOSITORY),'rev-parse','HEAD'],text=True).strip()
        import scipy,numba,mpi4py,pyfftw
        core_imports={name:str(Path(module.__file__).resolve().relative_to(S.REPOSITORY)) for name,module in sys.modules.items() if name.startswith('FFAG_') and hasattr(module,'__file__')}
        record=dict(commit=commit,macro_particles=S.MACROPARTICLES,total_protons=S.TOTAL_PROTONS,emittance=S.EMITTANCE,analysis_turns=S.TURNS,mpi_ranks=comm.size,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,numba=numba.__version__,mpi4py=mpi4py.__version__,pyfftw=pyfftw.__version__,MPI=MPI.Get_library_version(),source_hashes={str(p.relative_to(S.REPOSITORY)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('src','examples') for p in sorted((S.REPOSITORY/folder).glob('*.py'))},input_manifest_sha256=hashlib.sha256((S.INPUTS/'manifest.json').read_bytes()).hexdigest(),initial_sha256=next(r['sha256'] for r in manifest['files'] if r['path']==f'initial/kv{S.EMITTANCE}_initial.txt'))
        record['core_imports']=core_imports
        record['solver_type']=S.SOLVER_TYPE
        record['integrator']=('RK4','Boris')[S.SOLVER_TYPE]
        record['benchmark_source_hashes']={name:hashlib.sha256((S.ROOT/name).read_bytes()).hexdigest() for name in ('settings.py','run_track.py','analyze_case.py','analysis_methods.py')}
        (S.CASE/'run_record.json').write_text(json.dumps(record,indent=2)+'\n')
        print('BENCHMARK_START',json.dumps(dict(commit=commit,case=S.EMITTANCE,turns=S.TURNS,mpi=comm.size)),flush=True)
    comm.Barrier()
    main_track.GenerateBunches=initial
    FFAG_Bunch.Build_2_5D_SliceGrid_sbs_new_fixProjection=sc_check
    main_track.main(str(S.CASE/'config_track.json'))
    comm.Barrier()
    if comm.rank==0:(S.CASE/'completed.json').write_text(json.dumps(dict(status='tracking_finished',turns=S.TURNS,mpi=comm.size))+'\n')
if __name__=='__main__':main()
