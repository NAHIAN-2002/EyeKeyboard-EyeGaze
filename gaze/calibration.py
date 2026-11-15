"""Calibration: map gaze features -> screen position with ridge-regularised polynomial regression.

CalibrationSession  - UI-independent state machine: walks through the calibration dots, then a short
                      validation pass (extra dots, many near the edges) that measures the REAL accuracy.
Calibration         - the fitted model (predict, save/load, drift correction). It picks its own
                      polynomial degree and regularisation by leave-one-dot-out cross-validation.
"""
import json
from pathlib import Path

import numpy as np

VECTOR_SIZE = 9
FORMAT_VERSION = 2
DEGREES = (2, 3)
ALPHAS = (0.01, 0.05, 0.2, 0.8)
DEFAULT_COLS = 5
DEFAULT_ROWS_Y = (0.06, 0.21, 0.40, 0.60, 0.78, 0.94)      # denser at the top, where gaze is hardest to measure
# extra dots used only to MEASURE accuracy (positions between the calibration dots, several near the edges)
VALIDATION_TARGETS = [(0.16, 0.08), (0.84, 0.08), (0.39, 0.13), (0.61, 0.13), (0.16, 0.31), (0.84, 0.31),
                      (0.50, 0.50), (0.16, 0.70), (0.84, 0.70), (0.50, 0.87)]

# feature order: hr, vr, ear, yaw, pitch, fx, fy, vl, ew  (see features.py)
_LIN_FLOOR = [0.004, 0.004, 0.003, 0.004, 0.004, 0.004, 0.004, 0.003, 0.003]


def _design(F, degree):
    F = np.atleast_2d(np.asarray(F, dtype=float))
    hr, vr, ear, yaw, pitch, fx, fy, vl, ew = F.T[:VECTOR_SIZE]
    cols = [hr, vr, ear, yaw, pitch, fx, fy, vl, ew, hr * vr, hr ** 2, vr ** 2]
    if degree >= 3:
        cols += [hr ** 3, hr ** 2 * vr, hr * vr ** 2, vr ** 3]
    return np.column_stack(cols)


def _floors(degree):
    f = list(_LIN_FLOOR) + [4e-4, 4e-4, 4e-4]
    if degree >= 3:
        f += [5e-5] * 4
    return np.array(f)


def _ridge(X, Y, alpha, degree):
    """Ridge regression on standardised columns (scale floors stop noise-only columns being amplified)."""
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), _floors(degree))
    Z = (X - mu) / sd
    ymean = Y.mean(axis=0)
    lam = alpha * len(Z)
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Y - ymean))
    return mu, sd, W, ymean


def _groups(Y):
    _, g = np.unique(np.round(Y, 6), axis=0, return_inverse=True)
    return np.asarray(g).ravel()


def _lopo(F, Y, groups, degree, alpha, scale):
    """Leave-one-dot-out error in pixels (RMS). Pessimistic: edge dots must be extrapolated."""
    X = _design(F, degree)
    total, n = 0.0, 0
    for g in range(groups.max() + 1):
        tr, te = groups != g, groups == g
        mu, sd, W, ym = _ridge(X[tr], Y[tr], alpha, degree)
        p = ((X[te] - mu) / sd) @ W + ym
        total += float(np.sum(np.sum(((p - Y[te]) * scale) ** 2, axis=1)))
        n += int(te.sum())
    return float(np.sqrt(total / max(n, 1)))


def region_of(x, y):
    """Where on the screen a normalised point is (for the accuracy report)."""
    if y < 0.25:
        return "top"
    if y > 0.75:
        return "bottom"
    if x < 0.25:
        return "left"
    if x > 0.75:
        return "right"
    return "center"


class Calibration:
    def __init__(self, mu, sd, W, ymean, screen_w, screen_h, degree=2, alpha=0.05, train_rmse_px=0.0,
                 cv_rmse_px=0.0):
        self.mu, self.sd, self.W, self.ymean = (np.asarray(a, dtype=float) for a in (mu, sd, W, ymean))
        self.screen_w, self.screen_h = int(screen_w), int(screen_h)
        self.degree, self.alpha = int(degree), float(alpha)
        self.offset = np.zeros(2)            # drift correction (normalised units)
        self.train_rmse_px = float(train_rmse_px)
        self.cv_rmse_px = float(cv_rmse_px)
        self.val_rmse_px = None              # accuracy on dots the model was NOT fitted to (honest estimate)
        self.region_errors = {}              # region name -> mean error in px
        self.val_points = []                 # [(x, y, error_px), ...]

    # ---------- fitting ----------
    @classmethod
    def fit(cls, F, Y, screen_w, screen_h, alpha=None, degree=None):
        F, Y = np.asarray(F, dtype=float), np.asarray(Y, dtype=float)
        if len(F) < 12 or len(F) != len(Y) or F.shape[1] < VECTOR_SIZE:
            raise ValueError("Not enough calibration samples")
        scale = np.array([screen_w, screen_h], dtype=float)
        groups = _groups(Y)
        degrees = (degree,) if degree else DEGREES
        alphas = (alpha,) if alpha else ALPHAS
        best = None
        if groups.max() >= 5 and (len(degrees) * len(alphas) > 1 or True):
            for d in degrees:
                for a in alphas:
                    err = _lopo(F, Y, groups, d, a, scale) if groups.max() >= 5 else 0.0
                    if best is None or err < best[0]:
                        best = (err, d, a)
        else:
            best = (0.0, degrees[0], alphas[min(1, len(alphas) - 1)])
        cv, d, a = best
        mu, sd, W, ym = _ridge(_design(F, d), Y, a, d)
        cal = cls(mu, sd, W, ym, screen_w, screen_h, d, a)
        pred = cal.predict_many(F, use_offset=False)
        cal.train_rmse_px = float(np.sqrt(np.mean(np.sum(((pred - Y) * scale) ** 2, axis=1))))
        cal.cv_rmse_px = float(cv) if groups.max() >= 5 else cal.train_rmse_px
        return cal

    @classmethod
    def fit_validated(cls, F, Y, Fv, Yv, screen_w, screen_h):
        """Fit on the calibration dots, MEASURE accuracy on the validation dots, then refit on everything."""
        first = cls.fit(F, Y, screen_w, screen_h)
        Fv, Yv = np.asarray(Fv, dtype=float), np.asarray(Yv, dtype=float)
        if len(Fv) < 4:
            return first
        scale = np.array([screen_w, screen_h], dtype=float)
        err = np.linalg.norm((first.predict_many(Fv, use_offset=False) - Yv) * scale, axis=1)
        points, regions = [], {}
        for g in range(_groups(Yv).max() + 1):
            idx = _groups(Yv) == g
            x, y = Yv[idx][0]
            e = float(err[idx].mean())
            points.append((float(x), float(y), e))
            regions.setdefault(region_of(x, y), []).append(e)
        final = cls.fit(np.vstack([F, Fv]), np.vstack([Y, Yv]), screen_w, screen_h)
        final.val_rmse_px = float(np.sqrt(np.mean(err ** 2)))
        final.region_errors = {k: float(np.mean(v)) for k, v in regions.items()}
        final.val_points = points
        return final

    # ---------- prediction ----------
    def predict_many(self, F, use_offset=True):
        Z = (_design(F, self.degree) - self.mu) / self.sd
        out = Z @ self.W + self.ymean
        return out + self.offset if use_offset else out

    def predict(self, vec, use_offset=True):
        """Normalised (0-1) screen position, NOT clipped."""
        return self.predict_many(vec, use_offset)[0]

    # ---------- drift correction ----------
    def recenter(self, vectors, target_norm):
        """One-point recalibration: user looked at target_norm while we recorded `vectors`."""
        pred = np.median(self.predict_many(np.asarray(vectors), use_offset=False), axis=0)
        self.offset = np.asarray(target_norm, dtype=float) - pred

    def nudge(self, vec, target_norm, rate=0.05):
        """Silent drift correction: after a confirmed selection, move the offset slightly."""
        err = np.asarray(target_norm, dtype=float) - self.predict(vec)
        self.offset = self.offset + rate * err

    # ---------- persistence ----------
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(version=FORMAT_VERSION, degree=self.degree, alpha=self.alpha, mu=self.mu.tolist(),
                    sd=self.sd.tolist(), W=self.W.tolist(), ymean=self.ymean.tolist(), offset=self.offset.tolist(),
                    screen_w=self.screen_w, screen_h=self.screen_h, train_rmse_px=self.train_rmse_px,
                    cv_rmse_px=self.cv_rmse_px, val_rmse_px=self.val_rmse_px, region_errors=self.region_errors)
        path.write_text(json.dumps(data))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        if d.get("version") != FORMAT_VERSION:
            raise ValueError("calibration file is from an older version")
        cal = cls(d["mu"], d["sd"], d["W"], d["ymean"], d["screen_w"], d["screen_h"], d["degree"], d["alpha"],
                  d.get("train_rmse_px", 0.0), d.get("cv_rmse_px", 0.0))
        if len(cal.mu) != len(_floors(cal.degree)) or cal.W.shape != (len(cal.mu), 2):
            raise ValueError("calibration file does not match this version")
        cal.offset = np.asarray(d.get("offset", [0.0, 0.0]), dtype=float)
        cal.val_rmse_px = d.get("val_rmse_px")
        cal.region_errors = d.get("region_errors", {})
        return cal


class CalibrationSession:
    """Walks through the dots. The UI shows `target` and calls add_sample() with every good frame."""

    def __init__(self, grid=None, margin=0.06, settle_s=0.8, collect_s=1.8, min_samples=12,
                 cols=DEFAULT_COLS, rows_y=DEFAULT_ROWS_Y, n_validation=len(VALIDATION_TARGETS), x_margin=0.05):
        if grid:                                            # a plain uniform grid, e.g. 3x3 for a quick calibration
            cols, rows = grid
            ys = np.linspace(margin, 1 - margin, rows)
            xs = np.linspace(max(margin, x_margin), 1 - max(margin, x_margin), cols)
        else:
            ys = np.asarray(rows_y, dtype=float)
            xs = np.linspace(x_margin, 1 - x_margin, cols)
        cal = []
        for r, y in enumerate(ys):                          # snake order keeps eye jumps short
            for x in (xs if r % 2 == 0 else xs[::-1]):
                cal.append((float(x), float(y)))
        self.n_cal = len(cal)
        self.targets = cal + list(VALIDATION_TARGETS[: max(0, n_validation)])
        self.settle_s, self.collect_s, self.min_samples = settle_s, collect_s, min_samples
        self._idx = 0
        self._t0 = None
        self._buf = []
        self._X, self._Y, self._VX, self._VY = [], [], [], []
        self._interim = None

    @property
    def done(self):
        return self._idx >= len(self.targets)

    @property
    def target(self):
        return None if self.done else self.targets[self._idx]

    @property
    def stage(self):
        """'calibrate' for the main dots, 'validate' for the accuracy-check dots."""
        return "calibrate" if self._idx < self.n_cal else "validate"

    @property
    def progress(self):
        return self._idx, len(self.targets)

    def phase(self, t):
        """('settling' | 'collecting', fraction of the whole target time elapsed)."""
        if self._t0 is None:
            return "settling", 0.0
        el = t - self._t0
        frac = min(max(el / (self.settle_s + self.collect_s), 0.0), 1.0)
        return ("settling" if el < self.settle_s else "collecting"), frac

    def add_sample(self, t, vec):
        if self.done:
            return
        if self._t0 is None:
            self._t0 = t
        el = t - self._t0
        if el < self.settle_s:
            return
        if el <= self.settle_s + self.collect_s:
            self._buf.append(np.asarray(vec, dtype=float))
            return
        self._finish_target()

    def _finish_target(self):
        buf = self._buf
        self._buf, self._t0 = [], None
        if len(buf) < self.min_samples:
            return                                        # repeat this target
        arr = np.array(buf)
        med = np.median(arr, axis=0)
        mad = np.median(np.abs(arr - med), axis=0) * 1.4826 + 1e-6
        keep = np.all(np.abs(arr[:, :2] - med[:2]) / mad[:2] < 3.5, axis=1)   # drop gaze outliers
        arr = arr[keep]
        if len(arr) < self.min_samples:
            return
        tx, ty = self.target
        dest_x, dest_y = (self._X, self._Y) if self._idx < self.n_cal else (self._VX, self._VY)
        dest_x.extend(arr)
        dest_y.extend([(tx, ty)] * len(arr))
        self._idx += 1

    def interim_fit(self, screen_w, screen_h):
        """Model from the calibration dots only (used to show live feedback during the validation dots)."""
        if self._interim is None:
            self._interim = Calibration.fit(np.array(self._X), np.array(self._Y), screen_w, screen_h)
        return self._interim

    def fit(self, screen_w, screen_h, alpha=None):
        if not self.done:
            raise RuntimeError("Calibration not finished")
        if self._VX:
            return Calibration.fit_validated(np.array(self._X), np.array(self._Y), np.array(self._VX),
                                             np.array(self._VY), screen_w, screen_h)
        return Calibration.fit(np.array(self._X), np.array(self._Y), screen_w, screen_h)
