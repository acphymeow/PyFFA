import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

###############################################################################
# Output directory and field expansion order
config = dict()
config['folder'] = str(ROOT / 'output/inputs/lattice/FD16')
config['expand_order'] = 2  # M=2: terms through fifth order

###############################################################################
# Machine energy range
machine = dict()
machine['energy_inj'] = 300  # MeV
machine['energy_ext'] = 600  # MeV

###############################################################################
# Scaling FFAG field and magnet geometry
Bmap = dict()
Bmap['Type'] = 'SCALE'
Bmap['NSector'] = 16
Bmap['theta_step_rad'] = np.deg2rad(0.005)  # Azimuth step, rad
Bmap['rmin_max_step_m'] = (10.8, 12.2, 0.001)  # Start, end and nominal radial step, m
Bmap['interval_1'] = (5.625/22.5, 5.9083/22.5, 2.38755/22.5, 2.95415/22.5, 5.625/22.5)
Bmap['positive_or_negative_1'] = (0, 1.0, 0, -0.465074, 0)
Bmap['fringe_width_1'] = (0, 1.17, 0, 1.17, 0)
Bmap['SpiralAngle_deg'] = 49.973388  # Spiral angle, degree
Bmap['k_value'] = 7.630003
Bmap['B0_max_T'] = 1.65  # Peak field at the reference radius, T
Bmap['R0_m'] = 12.0  # Reference radius, m
Bmap['orbital_freq_MHz'] = 4.5  # Not used by SCALE

###############################################################################
# Enge fringe: entrance and exit rows, ordered c0..c5
Bmap['fringe_model'] = 'enge'
Bmap['enge_coefficients'] = (
    (0., 1., 0., 0., 0., 0.),
    (0., 1., 0., 0., 0., 0.),
)

###############################################################################
# Derived quantities; normally no edits are needed below
Bmap['B0_T'] = Bmap['B0_max_T'] / Bmap['R0_m']**Bmap['k_value']
Bmap['coefficients_tupel'] = [Bmap['B0_T'], Bmap['k_value']]
Bmap['Bmean'] = None
Bmap['r_axis'] = None
BzInfo = dict()
BzInfo['IsoCoef'] = None
BzInfo['IsoError'] = None

config_data = dict()
config_data['config'] = config
config_data['machine'] = machine
config_data['Bmap'] = Bmap
config_data['BzInfo'] = BzInfo

if __name__ == '__main__':
    with (ROOT / 'config_Bmap.json').open('w') as f:
        json.dump(config_data, f, indent=2)
    print('Written config_Bmap.json')
