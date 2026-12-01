"""Calibration: map gaze features -> screen position.

Base model     'classic' (default): quadratic regression on the iris position plus the head-position features,
               fitted on a few calibration dots (the simple model that proved most robust on real webcams).
               'auto': experimental - picks a richer model by leave-one-dot-out cross-validation.
Correction     The ACCURACY TEST after the calibration dots measures the base model's real error on extra dots
               and fits a small correction (shift / per-axis gain / vertical curve) that removes the drift that
               happened since calibration and the typical top-of-screen compression. Which correction is used is
               decided by leave-one-dot-out cross-validation, so it is only applied when it really helps.
CalibrationSession  walks through the dots (calibration dots, then accuracy-check dots).
"""
import json
from pathlib import Path

import numpy as np

VECTOR_SIZE = 9
FORMAT_VERSION = 3
DEGREES = (2, 3)
ALPHAS = (0.01, 0.05, 0.2, 0.8)
CLASSIC_ALPHA = 0.05
DEFAULT_COLS = 3
DEFAULT_ROWS_Y = (0.07, 0.27, 0.50, 0.93)          # the usual 3 rows plus one in the upper part, where gaze is hardest
# accuracy-check dots: placed BETWEEN the calibration dots, most of them in the upper half
VALIDATION_TARGETS = [(0.22, 0.13), (0.50, 0.13), (0.78, 0.13), (0.36, 0.38), (0.64, 0.38), (0.50, 0.60),
                      (0.20, 0.68), (0.80, 0.68), (0.50, 0.85)]


def _design(F, model="classic", degree=2):
    F = np.atleast_2d(np.asarray(F, dtype=float))
    if model == "classic":
        hr, vr, ear, yaw, pitch, fx, fy = F.T[:7]
        return np.column_stack([hr, vr, hr * vr, hr ** 2, vr ** 2, ear, yaw, pitch, fx, fy])
    hr, vr, ear, yaw, pitch, fx, fy, vl, ew = F.T[:VECTOR_SIZE]
    cols = [hr, vr, ear, yaw, pitch, fx, fy, vl, ew, hr * vr, hr ** 2, vr ** 2]
    if degree >= 3:
        cols += [hr ** 3, hr ** 2 * vr, hr * vr ** 2, vr ** 3]
    return np.column_stack(cols)


_LIN_FLOOR = [0.004, 0.004, 0.003, 0.004, 0.004, 0.004, 0.004, 0.003, 0.003]


def _floors(model, degree):
    if model == "classic":              # head/eye-openness columns get a floor: a small head shift after calibration
        return np.array([1e-3, 1e-3, 1e-4, 1e-4, 1e-4, 0.01, 0.02, 0.02, 0.02, 0.02])   # must not move the pointer
    f = list(_LIN_FLOOR) + [4e-4, 4e-4, 4e-4]
    return np.array(f + ([5e-5] * 4 if degree >= 3 else []))


def _ridge(X, Y, alpha, floors):
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), floors)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    ymean = Y.mean(axis=0)
    lam = alpha * len(Z)
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Y - ymean))
    return mu, sd, W, ymean


def _groups(Y):
    _, g = np.unique(np.round(Y, 6), axis=0, return_inverse=True)
    return np.asarray(g).ravel()


def _lopo(F, Y, groups, model, degree, alpha, scale):
    X = _design(F, model, degree)
    fl = _floors(model, degree)
    total, n = 0.0, 0
    for g in range(groups.max() + 1):
        tr, te = groups != g, groups == g
        mu, sd, W, ym = _ridge(X[tr], Y[tr], alpha, fl)
        p = ((X[te] - mu) / sd) @ W + ym
        total += float(np.sum(np.sum(((p - Y[te]) * scale) ** 2, axis=1)))
        n += int(te.sum())
    return float(np.sqrt(total / max(n, 1)))


def region_of(x, y):
    if y < 0.25:
        return "top"
    if y > 0.75:
        return "bottom"
    if x < 0.25:
        return "left"
    if x > 0.75:
        return "right"
    return "center"


# ====================================================================================== correction
class Correction:
    """Small correction applied to the base model's normalised (0-1) screen position."""

    KINDS = ("none", "offset", "gain", "vquad")

    def __init__(self, kind="none", params=()):
        self.kind, self.params = kind, np.asarray(params, dtype=float)

    def apply(self, P):
        P = np.atleast_2d(np.asarray(P, dtype=float))
        a = self.params
        if self.kind == "offset":
            return P + a[:2]
        out = P.copy()
        if self.kind == "gain":
            out[:, 0] = a[0] * P[:, 0] + a[1]
            out[:, 1] = a[2] * P[:, 1] + a[3]
        elif self.kind == "vquad":
            out[:, 0] = a[0] * P[:, 0] + a[1]
            out[:, 1] = a[2] + a[3] * P[:, 1] + a[4] * P[:, 1] ** 2
        return out

    @staticmethod
    def _fit_kind(kind, P, T):
        """Least-squares fit of one correction kind (shrunk towards 'no change' so it cannot go wild)."""
        n = len(P)
        lam = 0.05 * n

        def line(p, t):                       # t ~ a*p + b, a shrunk towards 1
            A = np.column_stack([p, np.ones(n)])
            M = A.T @ A + lam * np.diag([1.0, 0.0])
            a, b = np.linalg.solve(M, A.T @ t + lam * np.array([1.0, 0.0]))
            return float(np.clip(a, 0.6, 1.6)), float(b)

        if kind == "none":
            return Correction("none")
        if kind == "offset":
            return Correction("offset", (T - P).mean(axis=0))
        ax, bx = line(P[:, 0], T[:, 0])
        if kind == "gain":
            ay, by = line(P[:, 1], T[:, 1])
            return Correction("gain", (ax, bx, ay, by))
        p = P[:, 1]                           # vquad: y' = c0 + c1*p + c2*p^2, c1 shrunk to 1 and c2 to 0
        A = np.column_stack([np.ones(n), p, p ** 2])
        M = A.T @ A + lam * np.diag([0.0, 1.0, 4.0])
        c = np.linalg.solve(M, A.T @ T[:, 1] + lam * np.array([0.0, 1.0, 0.0]))
        c[2] = float(np.clip(c[2], -1.0, 1.0))
        return Correction("vquad", (ax, bx, *c))

    @classmethod
    def fit(cls, P, T, scale):
        """Choose the simplest correction whose leave-one-dot-out error is (nearly) the best.

        P, T: (n_dots, 2) mean predicted / true positions. Returns (Correction, info dict)."""
        P, T, scale = np.asarray(P, float), np.asarray(T, float), np.asarray(scale, float)
        n = len(P)
        kinds = cls.KINDS if n >= 6 else cls.KINDS[:2]
        loo = {}
        for k in kinds:
            err = []
            for i in range(n):
                keep = np.arange(n) != i
                c = cls._fit_kind(k, P[keep], T[keep]) if n > 2 else Correction("none")
                err.append(np.sum(((c.apply(P[i]) - T[i]) * scale) ** 2))
            loo[k] = float(np.sqrt(np.mean(err)))
        best = min(loo.values())
        chosen = next(k for k in kinds if loo[k] <= best * 1.05)         # simplest that is nearly the best
        if chosen != "none" and loo[chosen] > 0.92 * loo["none"]:          # must help by at least 8%, else leave alone
            chosen = "none"
        corr = cls._fit_kind(chosen, P, T)
        before = np.linalg.norm((P - T) * scale, axis=1)
        after = np.array([np.linalg.norm((cls._fit_kind(chosen, P[np.arange(n) != i], T[np.arange(n) != i])
                                          .apply(P[i])[0] - T[i]) * scale) if n > 2 else before[i] for i in range(n)])
        return corr, {"kind": chosen, "loo": loo, "before": before, "after": after}

    def to_dict(self):
        return {"kind": self.kind, "params": self.params.tolist()}

    @classmethod
    def from_dict(cls, d):
        kind = d.get("kind", "none")
        if kind not in cls.KINDS:
            raise ValueError("unknown correction")
        return cls(kind, d.get("params", []))


# ====================================================================================== calibration
class Calibration:
    def __init__(self, mu, sd, W, ymean, screen_w, screen_h, degree=2, alpha=CLASSIC_ALPHA, train_rmse_px=0.0,
                 cv_rmse_px=0.0, model="classic"):
        self.mu, self.sd, self.W, self.ymean = (np.asarray(a, dtype=float) for a in (mu, sd, W, ymean))
        self.screen_w, self.screen_h = int(screen_w), int(screen_h)
        self.model, self.degree, self.alpha = model, int(degree), float(alpha)
        self.correction = Correction()       # fitted by the accuracy test
        self.offset = np.zeros(2)            # manual drift fix (the 'd' key), normalised units
        self.train_rmse_px = float(train_rmse_px)
        self.cv_rmse_px = float(cv_rmse_px)
        self.val_before_px = None            # accuracy-test error before / after the correction (after = cross-validated)
        self.val_after_px = None
        self.region_before, self.region_after = {}, {}
        self.val_points = []                 # [(x, y, before_px, after_px)]

    # compatibility names used by the UI
    @property
    def val_rmse_px(self):
        return self.val_after_px

    @property
    def region_errors(self):
        return self.region_after

    # ---------- fitting ----------
    @classmethod
    def fit(cls, F, Y, screen_w, screen_h, alpha=None, degree=None, model="classic"):
        F, Y = np.asarray(F, dtype=float), np.asarray(Y, dtype=float)
        if len(F) < 9 or len(F) != len(Y) or F.shape[1] < 7:
            raise ValueError("Not enough calibration samples")
        scale = np.array([screen_w, screen_h], dtype=float)
        groups = _groups(Y)
        if model == "classic":
            d, a, cv = 2, alpha or CLASSIC_ALPHA, None
        else:                                              # experimental automatic model choice
            best = None
            for dd in ((degree,) if degree else DEGREES):
                for aa in ((alpha,) if alpha else ALPHAS):
                    err = _lopo(F, Y, groups, model, dd, aa, scale) if groups.max() >= 5 else 0.0
                    if best is None or err < best[0]:
                        best = (err, dd, aa)
            cv, d, a = best
        mu, sd, W, ym = _ridge(_design(F, model, d), Y, a, _floors(model, d))
        cal = cls(mu, sd, W, ym, screen_w, screen_h, d, a, model=model)
        pred = cal.predict_base(F)
        cal.train_rmse_px = float(np.sqrt(np.mean(np.sum(((pred - Y) * scale) ** 2, axis=1))))
        if cv is None:
            cv = _lopo(F, Y, groups, model, d, a, scale) if groups.max() >= 4 else cal.train_rmse_px
        cal.cv_rmse_px = float(cv)
        return cal

    @classmethod
    def fit_validated(cls, F, Y, Fv, Yv, screen_w, screen_h, model="classic"):
        """Fit on the calibration dots, then use the accuracy-test dots to measure and correct the remaining error."""
        cal = cls.fit(F, Y, screen_w, screen_h, model=model)
        if len(Fv) >= 4:
            cal.update_correction(Fv, Yv)
        return cal

    def update_correction(self, Fv, Yv):
        """(Re)build the correction from fresh accuracy-test samples; replaces any earlier correction and drift fix."""
        Fv, Yv = np.asarray(Fv, dtype=float), np.asarray(Yv, dtype=float)
        scale = np.array([self.screen_w, self.screen_h], dtype=float)
        base = self.predict_base(Fv)
        g = _groups(Yv)
        n = g.max() + 1
        P = np.array([base[g == i].mean(axis=0) for i in range(n)])
        T = np.array([Yv[g == i][0] for i in range(n)])
        corr, info = Correction.fit(P, T, scale)
        self.correction, self.offset = corr, np.zeros(2)
        before, after = info["before"], info["after"]
        self.val_before_px = float(np.sqrt(np.mean(before ** 2)))
        self.val_after_px = float(np.sqrt(np.mean(after ** 2)))
        rb, ra = {}, {}
        for (x, y), b, a in zip(T, before, after):
            rb.setdefault(region_of(x, y), []).append(b)
            ra.setdefault(region_of(x, y), []).append(a)
        self.region_before = {k: float(np.mean(v)) for k, v in rb.items()}
        self.region_after = {k: float(np.mean(v)) for k, v in ra.items()}
        self.val_points = [(float(x), float(y), float(b), float(a)) for (x, y), b, a in zip(T, before, after)]
        return info

    # ---------- prediction ----------
    def predict_base(self, F):
        Z = (_design(F, self.model, self.degree) - self.mu) / self.sd
        return Z @ self.W + self.ymean

    def predict_many(self, F, use_offset=True):
        out = self.correction.apply(self.predict_base(F))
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
        err = np.asarray(target_norm, dtype=float) - self.predict(vec)
        self.offset = self.offset + rate * err

    # ---------- persistence ----------
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(version=FORMAT_VERSION, model=self.model, degree=self.degree, alpha=self.alpha,
                    mu=self.mu.tolist(), sd=self.sd.tolist(), W=self.W.tolist(), ymean=self.ymean.tolist(),
                    offset=self.offset.tolist(), screen_w=self.screen_w, screen_h=self.screen_h,
                    train_rmse_px=self.train_rmse_px, cv_rmse_px=self.cv_rmse_px, correction=self.correction.to_dict(),
                    val_before_px=self.val_before_px, val_after_px=self.val_after_px,
                    region_before=self.region_before, region_after=self.region_after)
        path.write_text(json.dumps(data))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        if d.get("version") != FORMAT_VERSION:
            raise ValueError("calibration file is from an older version")
        cal = cls(d["mu"], d["sd"], d["W"], d["ymean"], d["screen_w"], d["screen_h"], d["degree"], d["alpha"],
                  d.get("train_rmse_px", 0.0), d.get("cv_rmse_px", 0.0), d.get("model", "classic"))
        if len(cal.mu) != len(_floors(cal.model, cal.degree)) or cal.W.shape != (len(cal.mu), 2):
            raise ValueError("calibration file does not match this version")
        cal.offset = np.asarray(d.get("offset", [0.0, 0.0]), dtype=float)
        cal.correction = Correction.from_dict(d.get("correction", {}))
        cal.val_before_px, cal.val_after_px = d.get("val_before_px"), d.get("val_after_px")
        cal.region_before, cal.region_after = d.get("region_before", {}), d.get("region_after", {})
        return cal


# ====================================================================================== sessions
class CalibrationSession:
    """Walks through the dots. The UI shows `target` and calls add_sample() with every good frame.

    Normal session : calibration dots, then the accuracy-check dots.
    only_check=True: just the accuracy-check dots (used to re-correct drift later without recalibrating)."""

    def __init__(self, grid=None, margin=0.08, settle_s=0.7, collect_s=1.5, min_samples=10,
                 cols=DEFAULT_COLS, rows_y=DEFAULT_ROWS_Y, n_validation=len(VALIDATION_TARGETS), x_margin=0.08,
                 check_settle_s=0.6, check_collect_s=1.2, only_check=False):
        cal = []
        if not only_check:
            if grid:                                        # plain uniform grid, e.g. (3, 3) = the classic 9 dots
                cols, rows = grid
                ys = np.linspace(margin, 1 - margin, rows)
                xs = np.linspace(margin, 1 - margin, cols)
            else:
                ys = np.asarray(rows_y, dtype=float)
                xs = np.linspace(x_margin, 1 - x_margin, cols)
            for r, y in enumerate(ys):                      # snake order keeps eye jumps short
                for x in (xs if r % 2 == 0 else xs[::-1]):
                    cal.append((float(x), float(y)))
        self.n_cal = len(cal)
        self.targets = cal + list(VALIDATION_TARGETS[: max(0, n_validation)])
        self.settle_s, self.collect_s, self.min_samples = settle_s, collect_s, min_samples
        self.check_settle_s, self.check_collect_s = check_settle_s, check_collect_s
        self.only_check = only_check
        self._idx = 0
        self._t0 = None
        self._buf = []
        self._X, self._Y, self._VX, self._VY = [], [], [], []
        self._interim = None

    @classmethod
    def from_config(cls, cfg, only_check=False):
        """Build a session from GazeConfig (calib_points / calib_grid / timings)."""
        kw = dict(settle_s=cfg.calib_settle_s, collect_s=cfg.calib_collect_s, min_samples=cfg.calib_min_samples,
                  margin=cfg.calib_margin, only_check=only_check,
                  n_validation=len(VALIDATION_TARGETS) if only_check else cfg.calib_validation)
        if cfg.calib_grid:
            return cls(grid=tuple(cfg.calib_grid), **kw)
        pts = cfg.calib_points
        if pts <= 9:
            return cls(grid=(3, 3), **kw)
        if pts <= 12:
            return cls(**kw)
        if pts <= 20:
            return cls(grid=(5, 4), **kw)
        return cls(cols=5, rows_y=(0.06, 0.21, 0.40, 0.60, 0.78, 0.94), x_margin=0.05, **kw)

    # timing differs between the two stages
    @property
    def _settle(self):
        return self.settle_s if self.stage == "calibrate" else self.check_settle_s

    @property
    def _collect(self):
        return self.collect_s if self.stage == "calibrate" else self.check_collect_s

    @property
    def done(self):
        return self._idx >= len(self.targets)

    @property
    def target(self):
        return None if self.done else self.targets[self._idx]

    @property
    def stage(self):
        """'calibrate' for the calibration dots, 'validate' for the accuracy-check dots."""
        return "calibrate" if self._idx < self.n_cal else "validate"

    @property
    def progress(self):
        return self._idx, len(self.targets)

    def phase(self, t):
        if self._t0 is None:
            return "settling", 0.0
        el = t - self._t0
        frac = min(max(el / (self._settle + self._collect), 0.0), 1.0)
        return ("settling" if el < self._settle else "collecting"), frac

    def add_sample(self, t, vec):
        if self.done:
            return
        if self._t0 is None:
            self._t0 = t
        el = t - self._t0
        if el < self._settle:
            return
        if el <= self._settle + self._collect:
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
        """Base model from the calibration dots only (gives live feedback during the accuracy-check dots)."""
        if self._interim is None:
            self._interim = Calibration.fit(np.array(self._X), np.array(self._Y), screen_w, screen_h)
        return self._interim

    def fit(self, screen_w, screen_h, alpha=None, model="classic"):
        if not self.done:
            raise RuntimeError("Calibration not finished")
        if self.only_check:
            raise RuntimeError("an accuracy-only session has no calibration dots; use correct()")
        if self._VX:
            return Calibration.fit_validated(np.array(self._X), np.array(self._Y), np.array(self._VX),
                                             np.array(self._VY), screen_w, screen_h, model=model)
        return Calibration.fit(np.array(self._X), np.array(self._Y), screen_w, screen_h, model=model)

    def correct(self, calibration):
        """Accuracy-only session: rebuild the correction of an existing calibration from the check dots."""
        if not self.done:
            raise RuntimeError("Accuracy test not finished")
        if len(self._VX) < 4:
            raise ValueError("not enough accuracy-test samples")
        return calibration.update_correction(np.array(self._VX), np.array(self._VY))
