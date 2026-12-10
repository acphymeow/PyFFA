"""FFT and phase-advance estimators; no theoretical-line constraint."""
import numpy as np

def bilinear(t, e, phi):
    dx = t[2, 0]-t[1, 0]
    dy = t[0, 2]-t[0, 1]
    i = np.floor((e-t[1, 0])/dx).astype(int)
    j = np.floor((phi-t[0, 1])/dy).astype(int)
    v = t[1:, 1:]
    assert np.all((i >= 0) & (i < v.shape[0]-1) & (j >= 0) & (j < v.shape[1]-1))
    x = (e-(t[1, 0]+i*dx))/dx
    y = (phi-(t[0, 1]+j*dy))/dy
    return (1-x)*(1-y)*v[i, j]+(1-x)*y*v[i, j+1]+x*(1-y)*v[i+1, j]+x*y*v[i+1, j+1]

def spectral_tune(s, plane, hann=False):
    centered = s-s.mean(axis=-1, keepdims=True)
    if hann:
        centered = centered*np.hanning(s.shape[-1])
    nfft = 8*s.shape[-1]
    amp = abs(np.fft.fft(centered, n=nfft, axis=-1))
    amp[:, 0] = 0
    k = amp.argmax(axis=-1)
    ii = np.arange(len(s))
    left, peak, right = amp[ii, (k-1) % nfft], amp[ii, k], amp[ii, (k+1) % nfft]
    den = left-2*peak+right
    shift = np.divide(.5*(left-right), den, out=np.zeros_like(peak), where=den != 0)
    f = ((k+shift)/nfft+.5) % 1-.5
    q = 3+f
    if plane == 1:
        q = np.where(q > 3.25, q-1, q)
    distance = abs((np.arange(nfft)[None, :]-k[:, None]+nfft/2) % nfft-nfft/2)/nfft
    competing = np.where(distance >= 2.5/(s.shape[-1]-1), amp, 0).max(axis=-1)/peak
    return q, competing

def rotation(s, plane):
    increments = np.angle(s[:, 1:]*s[:, :-1].conj())/(2*np.pi)
    lower = (-.5, -.75)[plane]
    increments = (increments-lower) % 1+lower
    # Equal turn weights in both planes; no amplitude weighting or peak choice.
    q = 3+increments.mean(axis=-1)
    radius = abs(s)**2
    radius_ratio = radius.min(axis=-1)/np.median(radius, axis=-1)
    branch_distance = np.minimum(increments-lower, lower+1-increments)
    near_branch = (branch_distance < .01).mean(axis=-1)
    halves = np.column_stack((3+increments[:, :50].mean(axis=-1), 3+increments[:, 50:].mean(axis=-1)))
    return q, increments.std(axis=-1), radius_ratio, near_branch, halves

def synthetic_checks():
    n = np.arange(101)
    cases = []
    # Known mean phases with opposite amplitude weighting in the two planes:
    # independent dominant peaks need not represent the common-time average.
    fx = np.r_[np.full(50, .08), np.full(50, -.12)]
    fz = np.r_[np.full(50, -.18), np.full(50, -.48)]
    sx = np.r_[np.full(51, 5.), np.ones(50)]*np.exp(2j*np.pi*np.r_[0, np.cumsum(fx)])
    sz = np.r_[np.ones(51), np.full(50, 5.)]*np.exp(2j*np.pi*np.r_[0, np.cumsum(fz)])
    for plane, signal, expected in [(0, sx, 3+fx.mean()), (1, sz, 3+fz.mean())]:
        actual = rotation(signal[None], plane)[0][0]
        assert abs(actual-expected) < 1e-12
        cases.append(dict(test='opposite amplitude weighting', plane=plane, expected=float(expected), rotation=float(actual), FFT=float(spectral_tune(signal[None], plane)[0][0])))
    fz = -.53+.08*np.sin(2*np.pi*(np.arange(100)+.5)/100)
    signal = np.exp(2j*np.pi*np.r_[0, np.cumsum(fz)])
    actual = rotation(signal[None], 1)[0][0]
    assert abs(actual-(3+fz.mean())) < 1e-12
    cases.append(dict(test='vertical crossing of conventional Nyquist branch', expected=float(3+fz.mean()), rotation=float(actual)))
    for plane, frequency in [(0, .233), (1, -.187), (1, -.53)]:
        # A modest ellipse distortion models use of bare rather than depressed
        # Twiss. Endpoint geometric phase produces finite-window error.
        signal = 1.2*np.cos(2*np.pi*frequency*n)+1j*np.sin(2*np.pi*frequency*n)
        actual = rotation(signal[None], plane)[0][0]
        assert abs(actual-(3+frequency)) < .001
        cases.append(dict(test='stationary elliptical phase orbit', plane=plane, expected=3+frequency, rotation=float(actual)))
    return cases

def read_particle(p):
    pid = int(p.name.split('_')[1])
    with np.load(p) as f:
        a = f['particles']
    a = a[np.argsort(a[:, -1])][:101]
    assert a.shape == (101, 17) and np.isfinite(a).all()
    assert np.all(a[:, 15] == pid) and np.all(abs(np.diff(a[:, 4])/(2*np.pi)-1) < .01)
    return pid, a
