"""Simulated noisy webcam gaze for tuning the pointer filter.

True gaze = fixations (0.5-1.5 s) on random points joined by instant saccades. The tracker reading adds
white noise + slow wander + occasional spikes (landmark glitches). Metrics describe how the POINTER feels:
  jitter   RMS wobble of the pointer while the user keeps looking at one place   (lower = steadier)
  lag      time after a saccade until the pointer is within 60 px of the new target (lower = more responsive)
  spike    largest pointer jump caused by a single bad frame
"""
import numpy as np

FPS = 30.0


def make_trace(seconds=120, seed=0, noise=35.0, wander=15.0, spike_p=0.02, screen=(1920, 1080)):
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS)
    true = np.zeros((n, 2))
    fix_id = np.zeros(n, int)
    i, k, cur = 0, 0, rng.uniform([0.1, 0.1], [0.9, 0.9], 2) * screen
    while i < n:
        dur = int(rng.uniform(0.5, 1.5) * FPS)
        true[i:i + dur] = cur
        fix_id[i:i + dur] = k
        i, k = i + dur, k + 1
        cur = rng.uniform([0.08, 0.08], [0.92, 0.92], 2) * screen
    w = np.zeros((n, 2))
    for j in range(1, n):
        w[j] = 0.9 * w[j - 1] + rng.normal(0, wander * 0.44, 2)         # slow, correlated wander
    meas = true + w + rng.normal(0, noise, (n, 2))
    for j in np.where(rng.random(n) < spike_p)[0]:                       # glitch frames
        meas[j:j + rng.integers(1, 3)] += rng.choice([-1, 1], 2) * rng.uniform(150, 400, 2)
    return true, meas, fix_id


def evaluate(make_filter, seeds=(0, 1, 2), **trace_kw):
    jit, lag, spike, bias = [], [], [], []
    for s in seeds:
        true, meas, fid = make_trace(seed=s, **trace_kw)
        f = make_filter()
        out = np.array([f(x, y, i / FPS) for i, (x, y) in enumerate(meas)])
        for k in np.unique(fid):
            idx = np.where(fid == k)[0]
            if len(idx) < 0.9 * FPS:
                continue
            stable = idx[int(0.5 * FPS):]                                  # skip the first 0.5 s (settling)
            o = out[stable]
            jit.append(np.sqrt(np.mean(np.sum((o - o.mean(axis=0)) ** 2, axis=1)) / 2))
            bias.append(np.linalg.norm(o.mean(axis=0) - true[idx[0]]))
            reached = np.where(np.linalg.norm(out[idx] - true[idx[0]], axis=1) < 60)[0]
            if k > 0:
                lag.append((reached[0] / FPS) if len(reached) else len(idx) / FPS)
        worst = []
        for k in np.unique(fid):                                         # worst wobble while looking at one spot
            idx = np.where(fid == k)[0]
            if len(idx) >= 0.9 * FPS:
                o = out[idx[int(0.5 * FPS):]]
                worst.append(np.max(np.linalg.norm(o - o.mean(axis=0), axis=1)))
        spike.append(float(np.percentile(worst, 95)))
    return dict(jitter=float(np.mean(jit)), lag=float(np.mean(lag)), worst=float(np.mean(spike)), bias=float(np.mean(bias)))


def raw_stats(**kw):
    jit = []
    for s in (0, 1, 2):
        true, meas, fid = make_trace(seed=s, **kw)
        for k in np.unique(fid):
            idx = np.where(fid == k)[0]
            if len(idx) >= 0.9 * FPS:
                o = meas[idx[int(0.5 * FPS):]]
                jit.append(np.sqrt(np.mean(np.sum((o - o.mean(axis=0)) ** 2, axis=1)) / 2))
    return float(np.mean(jit))
