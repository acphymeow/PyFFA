import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

###############################################################################
# Case selection and output
EMITTANCE_CASES = (50, 70, 90)  # Geometric rms emittance per plane, mm mrad
TURNS = 100
OUTPUT_SUBDIR = 'rk4_scstage_20261212'
RECORDED_PARTICLES = 25000
REVOLUTION_PERIOD_NS = 365.64994991065544  # 300 MeV SEO reference
period = REVOLUTION_PERIOD_NS * 1e-9
case_folder = ROOT / 'output' / OUTPUT_SUBDIR / 'kv70'

###############################################################################
# General settings
config = dict()
config['MPI_process_num'] = 50  # Actual rank count is selected by mpirun
config['thread_num'] = 1

###############################################################################
# Tracking settings
track = dict()
track['start_EkMeV'] = 300.0  # Kinetic energy, MeV
track['time_start'] = -200e-9  # s; injection is centered at t=0
track['time_step'] = 0.02e-9  # s
track['start_azimuth'] = 0.0  # degree
track['solver_type'] = 0  # 0: RK4; 1: Boris
stop_condition = dict()
stop_condition['max_stepsN'] = 90000000
stop_condition['max_turn'] = TURNS + 1
stop_condition['max_time'] = (TURNS + 0.35) * period  # Allow detector buffers to flush
track['stop_condition'] = stop_condition

###############################################################################
# Space charge
SC = dict()
SC['enable_SC'] = True
SC['enable_LSC'] = False  # Disable the local longitudinal self-field only
SC['SC_type'] = 1  # Slice-by-slice 2.5D PIC
SC['grid_size_rfz'] = [128, 128, 128, 12]  # Slices, x nodes, z nodes, transverse sigma range
SC['step'] = 20  # Recompute SC fields every 20 integration steps
SC['slice_method'] = 'largest_gap_h1'
SC['halo_slices'] = 4  # Per side: 4 + 120 + 4 slices
SC['core_fraction'] = 0.995
SC['occupied_buckets'] = 1
SC['histogram_bins'] = 2048
SC['smooth_sigma_bins'] = 1.5
SC['gap_density_fraction'] = 0.03  # Used only by density_bins
SC['minimum_gap_bins'] = 4  # Used only by density_bins

###############################################################################
# Magnetic field and closed orbit
BmapAndSEO = dict()
BmapAndSEO['maps'] = str(ROOT / 'output/inputs/lattice/FD16')
BmapAndSEO['max_order'] = 2  # M=2: terms through fifth order
BmapAndSEO['SEO_FileName'] = 'resultsSEO_noError'

###############################################################################
# RF electric field
Emap = dict()
Emap['enable'] = True
Emap['maps'] = str(ROOT / 'output/inputs/rf/FrequencyCurve_Lpaint_1.txt')

###############################################################################
# Initial bunch: all distribution inputs are defined here
BunchPara = dict()
BunchPara['ParticleNum'] = 200000
BunchPara['ParticleDensity'] = 1.04e8  # Protons per macroparticle; total 2.08e13
BunchPara['InjTimeNanoSec'] = 0  # Mean injection time, ns
BunchPara['TransverseDistType'] = 'kv'  # Four-dimensional KV shell
BunchPara['TransverseREmit'] = 70.0  # Default case, geometric rms, mm mrad; no extra pi
BunchPara['TransverseZEmit'] = 70.0
BunchPara['LongitudeDistType'] = 'gauss2d'
BunchPara['LongitudeSigmaS_m'] = 1.5  # Parent rms bunch length, m
BunchPara['LongitudeSigmaEk_MeV'] = 0.5628751482681614  # Parent rms kinetic-energy spread, MeV
BunchPara['LongitudeRhoTE'] = -0.004549287292151523  # Input time-energy correlation
BunchPara['LongitudeCutSigma'] = 4.0
# Particles are generated in memory at startup without a fixed random seed.

###############################################################################
# Injection painting: disabled
Paint = dict()
Paint['enable'] = False
Paint['MaxBunchNum'] = 1
Paint['TimeInterval'] = 365.64994  # ns; unused when painting is disabled
Paint['Curve'] = ''

###############################################################################
# Aperture
Aperture = dict()
Aperture['enable'] = True
Aperture['Rmin'] = 10.3  # m
Aperture['Rmax'] = 12.3
Aperture['Zmin'] = -0.14
Aperture['Zmax'] = 0.14

###############################################################################
# Extraction kickers: disabled
BumpKicker = dict()
BumpKicker['enable'] = False
BumpKicker['kickers'] = []

###############################################################################
# Tune records: equally spaced particle IDs, one crossing per turn
TuneDump = dict()
TuneDump['type'] = 'PositionDump'
TuneDump['start_time'] = track['time_start']
TuneDump['end_time'] = (TURNS + 0.25) * period
TuneDump['num_particles_to_dump_global'] = [
    round(i * (BunchPara['ParticleNum'] - 1) / (RECORDED_PARTICLES - 1))
    for i in range(RECORDED_PARTICLES)
]
TuneDump['dump_azimuth'] = [30.0]  # degree
TuneDump['save_folder'] = str(case_folder / 'output/Tune_Dump')

# Full-bunch diagnostic snapshots; never used as initial input
snapshots = []
for turn in sorted(set([0, min(10, max(0, int(TURNS)-1)), max(0, int(TURNS)-1)])):
    dump = dict()
    dump['type'] = 'PositionDumpBunch'
    dump['start_time'] = turn * period
    dump['end_time'] = min(turn + 1, TURNS + 0.25) * period
    dump['dump_azimuth'] = [90.0]
    dump['save_folder'] = str(case_folder / f'output/Bunch_Turn{turn}')
    snapshots.append(dump)
DumpPara = dict()
DumpPara['modules'] = [TuneDump, *snapshots]

###############################################################################
# Initial-bunch plotting: disabled for batch tracking
check = dict()
check['CheckBunch'] = False
check['PlotRMS'] = [1.5, 1.5, 4]

# Metadata used by the benchmark entry and analysis scripts
Benchmark = dict()
Benchmark['case_folder'] = str(case_folder)
Benchmark['emittance'] = 70
Benchmark['turns'] = TURNS
Benchmark['recorded_particles'] = RECORDED_PARTICLES

###############################################################################
# Assemble the complete configuration, following examples/config_track.py
cf = dict()
cf['config'] = config
cf['track'] = track
cf['SC'] = SC
cf['BmapAndSEO'] = BmapAndSEO
cf['Emap'] = Emap
cf['BunchPara'] = BunchPara
cf['Paint'] = Paint
cf['Aperture'] = Aperture
cf['BumpKicker'] = BumpKicker
cf['DumpPara'] = DumpPara
cf['check'] = check
cf['Benchmark'] = Benchmark

if __name__ == '__main__':
    # Standard single-case input, with the values written above.
    with (ROOT / 'config_track.json').open('w') as f:
        json.dump(cf, f, indent=2)
    print('Written config_track.json')

    # Also write the three requested emittance cases. Only emittances, output
    # paths and case labels change; all other settings remain the same.
    for emit in EMITTANCE_CASES:
        case = copy.deepcopy(cf)
        folder = ROOT / 'output' / OUTPUT_SUBDIR / f'kv{emit}'
        case['BunchPara']['TransverseREmit'] = float(emit)
        case['BunchPara']['TransverseZEmit'] = float(emit)
        case['Benchmark']['emittance'] = emit
        case['Benchmark']['case_folder'] = str(folder)
        for dump in case['DumpPara']['modules']:
            dump['save_folder'] = str(folder / 'output' / Path(dump['save_folder']).name)
        with (ROOT / f'config_track_{emit}.json').open('w') as f:
            json.dump(case, f, indent=2)
        print(f'Written config_track_{emit}.json')
