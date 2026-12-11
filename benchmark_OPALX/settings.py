"""Edit these parameters for ordinary use. Environment overrides are for batch jobs."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
REPOSITORY=ROOT.parent
INPUTS=ROOT/'output/inputs'
SEO_MPI_RANKS=int(os.environ.get('OPALX_SEO_RANKS','4'))
EMITTANCE=int(os.environ.get('OPALX_EMITTANCE','70'))
TURNS=float(os.environ.get('OPALX_TURNS','100'))
SOLVER_TYPE=int(os.environ.get('OPALX_SOLVER_TYPE','1'))  # 0: RK4, 1: Boris
assert SOLVER_TYPE in (0,1)
SEED=20261207
MACROPARTICLES=200000
TOTAL_PROTONS=2.08e13
RECORDED_PARTICLES=25000
BARE_TUNES=(3.233,2.813)
OUTPUT_SUBDIR=os.environ.get('OPALX_OUTPUT_SUBDIR','')
CASE=ROOT/'output'/OUTPUT_SUBDIR/f'kv{EMITTANCE}'
