"""Generate a fresh initial bunch and call the production tracker.

This entry does not generate maps or tracking configurations.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,subprocess,sys
os.environ['MPLBACKEND']='Agg'
import numpy as np
from mpi4py import MPI

ROOT=Path(__file__).resolve().parent
REPOSITORY=ROOT.parent
sys.path.insert(0,str(REPOSITORY/'src'))
sys.path.insert(0,str(REPOSITORY/'examples'))
spec=importlib.util.spec_from_file_location('pyffa_production_main_track',REPOSITORY/'examples/main_track.py')
production=importlib.util.module_from_spec(spec)
spec.loader.exec_module(production)
from FFAG_Bunch import FFAG_Bunch

comm=MPI.COMM_WORLD
initial_spec=importlib.util.spec_from_file_location('benchmark_initial',ROOT/'main_initial.py')
initial_generator=importlib.util.module_from_spec(initial_spec)
initial_spec.loader.exec_module(initial_generator)
CONFIG=None
CASE=None
SC_CALLS=0
WRITE_STATISTICS=False
solve_sc=FFAG_Bunch.Build_2_5D_SliceGrid_sbs_new_fixProjection

def generate_initial(parameters):
    assert comm.rank==0
    assert parameters['ParticleNum']==CONFIG['BunchPara']['ParticleNum']
    assert not parameters['PaintEnable']
    particles,report=initial_generator.generate(CONFIG)
    if WRITE_STATISTICS:
        (CASE/'initial_statistics.json').write_text(json.dumps(report,indent=2)+'\n')
    return particles

def check_sc(self,forward,inverse):
    global SC_CALLS
    fields=solve_sc(self,forward,inverse)
    SC_CALLS+=1
    if SC_CALLS<=3 or SC_CALLS%500==0:
        active=self.Step_SurviveFlag
        finite=comm.allreduce(bool(np.isfinite(self.LocalBunch[active,10:13]).all()),op=MPI.LAND)
        es=comm.allreduce(float(np.max(abs(fields[9]))),op=MPI.MAX)
        count=comm.allreduce(int(active.sum()),op=MPI.SUM)
        assert finite and es==0 and self.enable_LSC is False
        if comm.rank==0:
            with (CASE/'sc_diagnostics.jsonl').open('a') as f:
                f.write(json.dumps(dict(call=SC_CALLS,particles=count,finite=finite,local_Es_max=es))+'\n')
    return fields

def main(config_file,check_inputs=False):
    global CONFIG,CASE,WRITE_STATISTICS
    CONFIG=json.loads(Path(config_file).read_text())
    CASE=Path(CONFIG['Benchmark']['case_folder'])
    solver=CONFIG['track']['solver_type']
    assert solver in (0,1)
    if check_inputs:
        if comm.rank==0:
            parameters=dict(CONFIG['BunchPara'],PaintEnable=CONFIG['Paint']['enable'])
            particles=generate_initial(parameters)
            assert np.isfinite(particles).all()
            print('INITIAL_GENERATED_AND_VALIDATED',len(particles),('RK4','Boris')[solver],flush=True)
        comm.Barrier()
        return
    if comm.rank==0:
        assert not CASE.exists(),f'Preserve existing output before rerunning: {CASE}'
        CASE.mkdir(parents=True)
        (CASE/'config_track.json').write_text(json.dumps(CONFIG,indent=2)+'\n')
        source_hashes={str(p.relative_to(REPOSITORY)):hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('src','examples') for p in sorted((REPOSITORY/folder).glob('*.py'))}
        record=dict(commit=subprocess.check_output(['git','-C',str(REPOSITORY),'rev-parse','HEAD'],text=True).strip(),
            integrator=('RK4','Boris')[solver],solver_type=solver,mpi_ranks=comm.size,
            macro_particles=CONFIG['BunchPara']['ParticleNum'],
            total_protons=CONFIG['BunchPara']['ParticleNum']*CONFIG['BunchPara']['ParticleDensity'],
            emittance=CONFIG['Benchmark']['emittance'],analysis_turns=CONFIG['Benchmark']['turns'],
            random_seed=None,bunch_config_sha256=hashlib.sha256(json.dumps(CONFIG['BunchPara'],sort_keys=True).encode()).hexdigest(),
            initial_generator_sha256=hashlib.sha256((ROOT/'main_initial.py').read_bytes()).hexdigest(),
            source_hashes=source_hashes,entry_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (CASE/'run_record.json').write_text(json.dumps(record,indent=2)+'\n')
        print('BENCHMARK_START',json.dumps(record),flush=True)
    comm.Barrier()
    WRITE_STATISTICS=True
    production.GenerateBunches=generate_initial
    FFAG_Bunch.Build_2_5D_SliceGrid_sbs_new_fixProjection=check_sc
    production.main(config_file)
    comm.Barrier()
    if comm.rank==0:
        (CASE/'completed.json').write_text(json.dumps(dict(status='tracking_finished',
            turns=CONFIG['Benchmark']['turns'],mpi=comm.size))+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('-j',required=True)
    parser.add_argument('--check-inputs',action='store_true')
    args=parser.parse_args()
    main(args.j,args.check_inputs)
