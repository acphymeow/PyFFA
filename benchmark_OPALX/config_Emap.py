import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

###############################################################################
# Generation switches and output file
config = dict()
config['build_frequency_curve'] = True
config['build_spiral_map'] = True
config['plot_frequency_curve'] = False
config['plot_spiral_map'] = False
config['filename'] = str(ROOT / 'output/inputs/rf/FrequencyCurve_Lpaint_1.txt')

machine = dict()
machine['energy_inj'] = 300  # MeV
machine['energy_ext'] = 600  # MeV

###############################################################################
# Field/orbit inputs and electric-field output directory
Emap = dict()
Emap['Bmap_fold'] = str(ROOT / 'output/inputs/lattice/FD16')
Emap['SEO_folder'] = 'resultsSEO_noError'
Emap['emap_save_dir'] = str(ROOT / 'output/inputs/rf')

###############################################################################
# RF voltage, synchronous phase and harmonic
Emap['harmonic'] = 1
Emap['Ngap'] = 2  # Two gaps separated by 180 degrees
Emap['acc_voltage_start'] = 50000.0  # 50 kV per gap; total crest voltage 100 kV/turn
Emap['acc_voltage_end'] = 150000.0  # The later ramp is outside the first 100 turns
Emap['voltage_ramp_start'] = 1000
Emap['voltage_ramp_end'] = 1100
Emap['acc_phase_start'] = 0.0  # degree
Emap['acc_phase_end'] = 30.0
Emap['phase_ramp_start'] = 1000
Emap['phase_ramp_end'] = 2000
Emap['t_start'] = -200e-9  # s
Emap['num_turns'] = 9000

###############################################################################
# Gap geometry; spiral_s_ref_deg sets the spiral-model gap location
Emap['gap_model'] = 'spiral'
Emap['spiral_alpha_deg'] = 0.0
Emap['spiral_r_ref'] = 8.5  # m
Emap['spiral_s_ref_deg'] = 20.0  # First gap; the second is 180 degrees away
Emap['gap_azimuth'] = [90]  # Fixed-model parameter; unused by the spiral model
Emap['gap_width'] = 1.0
Emap['rmin'] = 10.0
Emap['rmax'] = 12.5
Emap['spiral_U'] = 1.0
Emap['spiral_FWHM'] = 0.6
Emap['spiral_normal_side'] = 1

###############################################################################
# Electric-field map grid and filenames
Emap['spiral_Nphi'] = 4000
Emap['spiral_rmin_calc'] = 7.5
Emap['spiral_rmax_calc'] = 14.0
Emap['spiral_rmin_save'] = 8.5
Emap['spiral_rmax_save'] = 13.0
Emap['spiral_nr'] = 1001
Emap['spiral_nphi_full'] = 1441
Emap['spiral_pad_deg'] = 5.0
Emap['spiral_min_nphi'] = 64
Emap['spiral_newton_iter'] = 10
Emap['Er_map_file'] = 'Er_coef.txt'
Emap['Ez_map_file'] = 'Ez_coef.txt'
Emap['Ephi_map_file'] = 'Ephi_coef.txt'

###############################################################################
# Second harmonic: disabled
SecondHarmonic = dict()
SecondHarmonic['enable'] = False
SecondHarmonic['n_cells_after_main'] = 1
SecondHarmonic['spiral_FWHM'] = 0.2
SecondHarmonic['voltage_V'] = 50000.0
SecondHarmonic['phase_at_sync_deg'] = 180.0

config_data = dict()
config_data['config'] = config
config_data['machine'] = machine
config_data['Emap'] = Emap
config_data['SecondHarmonic'] = SecondHarmonic

if __name__ == '__main__':
    with (ROOT / 'config_Emap.json').open('w') as f:
        json.dump(config_data, f, indent=2)
    print('Written config_Emap.json')
