"""A crude simulated eye: screen position -> gaze features, with the nonlinearities that make real gaze hard
(saturation, and the upper eyelid pushing the iris reading down when looking up) plus sensor noise."""
import numpy as np


def sim_vec(nx, ny, rng, noise=1.0, head=None):
    u, v = (ny - 0.5) * 2.0, (nx - 0.5) * 2.0               # -1 = top / left
    up = max(0.0, -u)
    hr = 0.115 * np.tanh(1.9 * v)
    vr = 0.045 * np.tanh(1.5 * u) + 0.028 * up ** 3          # lid occlusion biases the reading downwards at the top
    ear = 0.29 - 0.045 * u + 0.01 * v * v
    vl = 0.75 * vr - 0.012 * u
    h = np.zeros(4) if head is None else np.asarray(head, dtype=float)    # yaw, pitch, fx, fy offsets
    return np.array([hr + rng.normal(0, 0.0025 * noise), vr + rng.normal(0, 0.003 * noise),
                     ear + rng.normal(0, 0.004 * noise), h[0] + rng.normal(0, 0.0015),
                     h[1] + rng.normal(0, 0.0015), 0.5 + h[2] + rng.normal(0, 0.0015),
                     0.5 + h[3] + rng.normal(0, 0.0015), vl + rng.normal(0, 0.003 * noise),
                     0.08 + rng.normal(0, 0.0005)])


def collect(session, rng, per_dot=40, **kw):
    """Run a CalibrationSession to the end with simulated eyes (virtual time)."""
    t = 0.0
    dt = (session.settle_s + session.collect_s) / (per_dot * 1.5)
    for _ in range(200000):
        if session.done:
            break
        session.add_sample(t, sim_vec(*session.target, rng, **kw))
        t += dt
    assert session.done
    return session
