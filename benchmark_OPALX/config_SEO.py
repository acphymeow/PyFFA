import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

###############################################################################
# Closed orbit and Twiss: energy scan, field input and output subdirectory
config = dict()
config['start_Ek'] = 280.0  # MeV
config['end_Ek'] = 600.0  # MeV
config['delta_Ek'] = 20  # MeV
config['extra_Ek'] = []
config['Bmap_path'] = str(ROOT / 'output/inputs/lattice/FD16')
config['SEO_folder'] = 'resultsSEO_noError'

###############################################################################
# Magnetic harmonic errors: disabled for this benchmark
BHarmonics = dict()
BHarmonics['enable'] = False
harmonic_1 = dict()
harmonic_1['m'] = 3
harmonic_1['amp_Gs'] = 0.1  # Gauss; inactive while errors are disabled
harmonic_1['phase_deg'] = 30.0
harmonic_1['rmin'] = 10.8
harmonic_1['rmax'] = 12.0
BHarmonics['harmonics'] = [harmonic_1]

config_data = dict()
config_data['config'] = config
config_data['BHarmonics'] = BHarmonics

if __name__ == '__main__':
    with (ROOT / 'config_SEO.json').open('w') as f:
        json.dump(config_data, f, indent=2)
    print('Written config_SEO.json')
