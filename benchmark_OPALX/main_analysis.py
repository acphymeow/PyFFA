"""One entry for PIC tunes, KV theory, comparison tables and footprint plots.

Edit the parameters below, then run: python main_analysis.py
No other benchmark analysis module is imported.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

###############################################################################
# Input and output
ROOT = Path(__file__).resolve().parent
CASES = (50, 70, 90)
TUNE_SOURCE = 'tracks'  # 'tracks': extract from NPZ; 'csv': use existing tune tables
RUN_DIRECTORY = ROOT / 'output/rk4_scstage_20261212'
OPTICS_DIRECTORY = ROOT / 'output/inputs/lattice/FD16/resultsSEO_noError'
TUNE_CSV_FILES = {emit: RUN_DIRECTORY / f'kv{emit}/tunes.csv' for emit in CASES}
OUTPUT_DIRECTORY = RUN_DIRECTORY / 'analysis'
DATA_LABEL = 'PyFFA KV-Gaussian benchmark'

###############################################################################
# Physical parameters for the initial peak-density KV estimate
KINETIC_MEV = 300.0
TOTAL_PROTONS = 2.08e13
SIGMA_S_M = 1.5  # Parent rms bunch length, m
CUT_SIGMA = 4.0
BARE_TUNES = np.array([3.233, 2.813])

###############################################################################
# Tune extraction and plotting
TURNS = 100
EXPECTED_PARTICLES = 25000  # Recorded tune sample, not the full 200,000-particle bunch
TUNE_METHOD = 'phase'  # 'phase': mean phase advance; 'fft': dominant unwindowed FFT peak
READ_WORKERS = 8
BATCH_SIZE = 256
BINS = 240
XLIM = (2.70, 3.28)
YLIM = (2.25, 2.90)


###############################################################################
# 1. Read optics and normalize the particle coordinates
def load_optics():
    names = ('SEO_r.txt', 'SEO_pr.txt', 'BetaFuncR.txt', 'AlphaFuncR.txt',
             'BetaFuncZ.txt', 'AlphaFuncZ.txt')
    return {name: np.loadtxt(OPTICS_DIRECTORY / name, skiprows=1) for name in names}


def interpolate_table(table, energy, angle):
    # Tables have energy labels in column 0 and angle labels in row 0.
    de = table[2, 0] - table[1, 0]
    da = table[0, 2] - table[0, 1]
    i = np.floor((energy - table[1, 0]) / de).astype(int)
    j = np.floor((angle - table[0, 1]) / da).astype(int)
    values = table[1:, 1:]
    assert np.all((i >= 0) & (i < values.shape[0]-1))
    assert np.all((j >= 0) & (j < values.shape[1]-1))
    x = (energy - (table[1, 0] + i*de)) / de
    y = (angle - (table[0, 1] + j*da)) / da
    return ((1-x)*(1-y)*values[i,j] + (1-x)*y*values[i,j+1]
            + x*(1-y)*values[i+1,j] + x*y*values[i+1,j+1])


def read_particle(path):
    pid = int(path.name.split('_')[1])
    with np.load(path) as saved:
        records = saved['particles']
    records = records[np.argsort(records[:, -1])][:TURNS+1]
    assert records.shape == (TURNS+1, 17) and np.isfinite(records).all(), path
    assert np.all(records[:, 15] == pid), path
    assert np.all(abs(np.diff(records[:, 4])/(2*np.pi) - 1) < .01), path
    return pid, records


###############################################################################
# 2. Extract tunes from the first TURNS intervals
def tune_from_signal(signal, plane):
    if TUNE_METHOD == 'phase':
        phase = np.angle(signal[:, 1:] * signal[:, :-1].conj()) / (2*np.pi)
        lower = (-.5, -.75)[plane]
        phase = (phase - lower) % 1 + lower
        return 3 + phase.mean(axis=1)
    if TUNE_METHOD == 'fft':
        nfft = 8 * signal.shape[1]
        amplitude = abs(np.fft.fft(signal-signal.mean(axis=1, keepdims=True), n=nfft, axis=1))
        amplitude[:, 0] = 0
        k = amplitude.argmax(axis=1)
        rows = np.arange(len(signal))
        left = amplitude[rows, (k-1) % nfft]
        peak = amplitude[rows, k]
        right = amplitude[rows, (k+1) % nfft]
        denominator = left - 2*peak + right
        shift = np.divide(.5*(left-right), denominator,
                          out=np.zeros_like(peak), where=denominator != 0)
        frequency = ((k+shift)/nfft + .5) % 1 - .5
        q = 3 + frequency
        if plane == 1:
            q = np.where(q > 3.25, q-1, q)
        return q
    raise ValueError('TUNE_METHOD must be phase or fft')


def extract_tunes(folder, tables):
    files = sorted((folder / 'output/Tune_Dump').glob('particle_*.npz'))
    assert files, f'No particle tracks in {folder}'
    results = []
    with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        for start in range(0, len(files), BATCH_SIZE):
            loaded = list(pool.map(read_particle, files[start:start+BATCH_SIZE]))
            ids = np.array([row[0] for row in loaded])
            data = np.stack([row[1] for row in loaded])
            energy = data[:, :, 5]
            phi = data[:, :, 4] % (2*np.pi)
            r0 = interpolate_table(tables['SEO_r.txt'], energy, phi)
            p0 = interpolate_table(tables['SEO_pr.txt'], energy, phi)
            coordinates = ((data[:, :, 0]-r0, data[:, :, 1]-np.arcsin(p0)),
                           (data[:, :, 2], data[:, :, 3]))
            q = np.empty((len(ids), 2))
            for plane, (x, p) in enumerate(coordinates):
                bt = tables[('BetaFuncR.txt', 'BetaFuncZ.txt')[plane]]
                at = tables[('AlphaFuncR.txt', 'AlphaFuncZ.txt')[plane]]
                angle = (np.rad2deg(phi)-bt[0, 1]) % (bt[0, -1]-bt[0, 1]) + bt[0, 1]
                beta = interpolate_table(bt, energy, angle)
                alpha = interpolate_table(at, energy, angle)
                signal = x/np.sqrt(beta) - 1j*(alpha*x/np.sqrt(beta) + np.sqrt(beta)*p)
                q[:, plane] = tune_from_signal(signal, plane)
            results.append(np.column_stack([ids, q]))
    result = np.concatenate(results)
    return result[np.argsort(result[:, 0])]


def read_tune_csv(path):
    table = np.genfromtxt(path, delimiter=',', names=True)
    prefix = {'phase': 'rotation', 'fft': 'FFT'}[TUNE_METHOD]
    return np.column_stack([table['global_id'], table[f'{prefix}_Qx'], table[f'{prefix}_Qz']])


def check_tracking_outputs(folder, values):
    cfg = json.loads((folder/'config_track.json').read_text())
    done = json.loads((folder/'completed.json').read_text())
    assert done['status']=='tracking_finished' and done['turns']>=TURNS
    assert np.array_equal(values[:,0],cfg['DumpPara']['modules'][0]['num_particles_to_dump_global'])
    for dump in cfg['DumpPara']['modules']:
        if dump['type'] != 'PositionDumpBunch':
            continue
        snapshots = []
        for path in (folder/'output'/Path(dump['save_folder']).name).glob('*.npz'):
            with np.load(path) as saved: snapshots.append(saved['particles'])
        snapshot = np.concatenate(snapshots)
        n = cfg['BunchPara']['ParticleNum']
        assert snapshot.shape==(n,17) and np.isfinite(snapshot).all()
        assert np.array_equal(np.sort(snapshot[:,15]),np.arange(n))
    diagnostics = [json.loads(line) for line in (folder/'sc_diagnostics.jsonl').read_text().splitlines()]
    assert diagnostics and all(row['finite'] and row['local_Es_max']==0 for row in diagnostics)


###############################################################################
# 3. Calculate the initial peak-line-density KV tune-shift estimate
def theory_tunes(emit, tables):
    def at_energy(table):
        return np.array([np.interp(KINETIC_MEV, table[1:, 0], table[1:, j])
                         for j in range(1, table.shape[1])])

    br, bz = tables['BetaFuncR.txt'], tables['BetaFuncZ.txt']
    assert br[1, 0] <= KINETIC_MEV <= br[-1, 0]
    angle = np.deg2rad(br[0, 1:])
    beta_x, beta_z = at_energy(br), at_energy(bz)
    radius = np.interp(angle, tables['SEO_r.txt'][0, 1:], at_energy(tables['SEO_r.txt']))
    pr = np.interp(angle, tables['SEO_pr.txt'][0, 1:], at_energy(tables['SEO_pr.txt']))
    ds_dphi = radius / np.sqrt(1-pr**2)
    cells = 2*np.pi / (angle[-1]-angle[0])
    gamma = 1 + KINETIC_MEV/938.2720813
    beta_rel = np.sqrt(1-gamma**-2)
    charge, eps0, mass, speed = 1.602176634e-19, 8.8541878128e-12, 1.67262192369e-27, 299792458.
    proton_radius = charge**2/(4*np.pi*eps0*mass*speed**2)
    density = TOTAL_PROTONS/(np.sqrt(2*np.pi)*SIGMA_S_M)
    density *= math.erf(CUT_SIGMA/np.sqrt(2))/(1-np.exp(-CUT_SIGMA**2/2))
    sx, sz = np.sqrt(beta_x*emit*1e-6), np.sqrt(beta_z*emit*1e-6)
    kx = -proton_radius*density/(beta_rel**2*gamma**3*sx*(sx+sz))
    kz = -proton_radius*density/(beta_rel**2*gamma**3*sz*(sx+sz))
    integrands = (beta_x*kx*ds_dphi, beta_z*kz*ds_dphi)
    dq = np.array([cells*np.sum(.5*(v[1:]+v[:-1])*np.diff(angle))/(4*np.pi)
                   for v in integrands])
    return BARE_TUNES + dq


###############################################################################
# 4. Report one actual PIC particle and the theoretical point for each case
def main():
    assert TUNE_SOURCE in ('tracks', 'csv')
    assert TUNE_METHOD in ('phase', 'fft')
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    tables = load_optics()
    footprints, rows = {}, []
    for emit in CASES:
        if TUNE_SOURCE == 'tracks':
            folder = RUN_DIRECTORY / f'kv{emit}'
            assert json.loads((folder/'completed.json').read_text())['status'] == 'tracking_finished'
            values = extract_tunes(folder, tables)
            check_tracking_outputs(folder, values)
        else:
            values = read_tune_csv(TUNE_CSV_FILES[emit])
        assert values.shape == (EXPECTED_PARTICLES, 3) and np.isfinite(values).all()
        assert len(np.unique(values[:, 0])) == len(values)
        np.savetxt(OUTPUT_DIRECTORY/f'tunes_{emit}.csv', values, delimiter=',',
                   header='global_id,Qx,Qz', comments='', fmt=['%d','%.12g','%.12g'])
        q = values[:, 1:]
        index = np.argmin(q.sum(axis=1))  # One actual particle, not separate plane minima.
        pic = q[index]
        theory = theory_tunes(emit, tables)
        dp, dt = pic-BARE_TUNES, theory-BARE_TUNES
        rows.append(dict(emittance=emit,particle_id=int(values[index, 0]),
            PIC_Qx=pic[0],PIC_Qz=pic[1],theory_Qx=theory[0],theory_Qz=theory[1],
            PIC_delta_Qx=dp[0],PIC_delta_Qz=dp[1],theory_delta_Qx=dt[0],theory_delta_Qz=dt[1],
            shift_magnitude_difference_x_percent=100*(abs(dp[0])/abs(dt[0])-1),
            shift_magnitude_difference_z_percent=100*(abs(dp[1])/abs(dt[1])-1)))
        footprints[emit] = q

    with (OUTPUT_DIRECTORY/'PIC_vs_theory.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print('\nEmit   PIC Qx    PIC Qz    Theory Qx  Theory Qz   PIC dQx    PIC dQz', flush=True)
    for row in rows:
        print(f"{row['emittance']:4d}  {row['PIC_Qx']:.6f}  {row['PIC_Qz']:.6f}  "
              f"{row['theory_Qx']:.6f}   {row['theory_Qz']:.6f}   "
              f"{row['PIC_delta_Qx']:.6f}  {row['PIC_delta_Qz']:.6f}", flush=True)

    plot_footprints(footprints, rows)
    write_markdown(rows)
    report = dict(data_label=DATA_LABEL,tune_source=TUNE_SOURCE,tune_method=TUNE_METHOD,
        turns=TURNS,recorded_particles_per_case=EXPECTED_PARTICLES,results=rows,
        optics_directory=str(OPTICS_DIRECTORY),
        theory_inputs=dict(kinetic_energy_MeV=KINETIC_MEV,total_protons=TOTAL_PROTONS,
                           sigma_s_m=SIGMA_S_M,cut_sigma=CUT_SIGMA,bare_tunes=BARE_TUNES.tolist()),
        source_paths={str(e):str(TUNE_CSV_FILES[e] if TUNE_SOURCE=='csv' else RUN_DIRECTORY/f'kv{e}') for e in CASES},
        note='PIC point minimizes Qx+Qz. Theory is an initial peak-density first-order KV estimate, without envelope evolution or dispersion broadening.')
    (OUTPUT_DIRECTORY/'analysis_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print('\nSaved table and figures to', OUTPUT_DIRECTORY, flush=True)


def write_markdown(rows):
    method = 'mean phase advance' if TUNE_METHOD=='phase' else 'dominant FFT peak'
    lines = ['# Tune footprint and PIC–theory comparison', '', DATA_LABEL, '',
             f'First {TURNS} turns; {method}; {EXPECTED_PARTICLES:,} particles per case.', '',
             '| Emittance [mm mrad] | PIC Qx | PIC Qz | Theory Qx | Theory Qz |',
             '|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['emittance']} | {row['PIC_Qx']:.5f} | {row['PIC_Qz']:.5f} | "
                     f"{row['theory_Qx']:.5f} | {row['theory_Qz']:.5f} |")
    lines += ['', '![Tune footprint](tune_footprint.png)', '',
              'PIC points are actual particles minimizing Qx+Qz. Theory uses the initial peak-density KV estimate.', '',
              '[Full tune-shift table](PIC_vs_theory.csv)', '']
    (OUTPUT_DIRECTORY/'analysis_results.md').write_text('\n'.join(lines), encoding='utf-8')


###############################################################################
# 5. Plot all three hist2d footprints with identical axes and color scale
def plot_footprints(footprints, rows):
    # Expand common limits when necessary so no recorded point is hidden.
    all_q = np.concatenate(list(footprints.values()))
    xlim = (min(XLIM[0],all_q[:,0].min()-.01), max(XLIM[1],all_q[:,0].max()+.01))
    ylim = (min(YLIM[0],all_q[:,1].min()-.01), max(YLIM[1],all_q[:,1].max()+.01))
    edges = [np.linspace(*xlim, BINS+1), np.linspace(*ylim, BINS+1)]
    peak = max(np.histogram2d(*q.T, bins=edges)[0].max() for q in footprints.values())
    norm = LogNorm(vmin=1, vmax=max(2, peak))
    fig, axes = plt.subplots(1, len(CASES), figsize=(15, 5.4), sharex=True, sharey=True,
                             constrained_layout=True, squeeze=False)
    for ax, row in zip(axes[0], rows):
        q = footprints[row['emittance']]
        image = ax.hist2d(*q.T, bins=edges, cmin=1, norm=norm, cmap='viridis')[3]
        theory = (row['theory_Qx'], row['theory_Qz'])
        pic = (row['PIC_Qx'], row['PIC_Qz'])
        ax.plot([BARE_TUNES[0],theory[0]], [BARE_TUNES[1],theory[1]], 'r--', lw=1.2)
        ax.plot(*BARE_TUNES, 'o', mfc='none', mec='blue', ms=8, label='Bare tune')
        ax.plot(*theory, '*', color='magenta', mec='black', ms=15, label='Initial KV theory')
        ax.plot(*pic, 'X', color='cyan', mec='black', ms=9, label='PIC min(Qx+Qz)')
        ax.set(xlim=xlim,ylim=ylim,xlabel=r'$Q_x$',ylabel=r'$Q_z$',
               title=f"{row['emittance']} mm mrad (geometric rms)")
        ax.legend(loc='upper left', fontsize=8); ax.grid(alpha=.15)
        ax.text(.97,.07,f'PIC: ({pic[0]:.4f}, {pic[1]:.4f})\nTheory: ({theory[0]:.4f}, {theory[1]:.4f})',
                transform=ax.transAxes,ha='right',fontsize=9)
        outside = np.sum((q[:,0]<xlim[0])|(q[:,0]>xlim[1])|(q[:,1]<ylim[0])|(q[:,1]>ylim[1]))
        if outside: print('Points outside plot limits:', row['emittance'], int(outside))
    fig.colorbar(image, ax=list(axes[0]), label='Particles / bin', shrink=.88)
    method = 'mean phase advance' if TUNE_METHOD=='phase' else 'dominant FFT peak'
    fig.suptitle(f'{DATA_LABEL}\nFirst {TURNS} turns; {method}; {EXPECTED_PARTICLES:,} particles per case', fontsize=13)
    fig.savefig(OUTPUT_DIRECTORY/'tune_footprint.png', dpi=190)
    fig.savefig(OUTPUT_DIRECTORY/'tune_footprint.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
