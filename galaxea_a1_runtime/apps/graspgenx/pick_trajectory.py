"""Bounded, shape-preserving joint splines through precomputed waypoints."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator


@dataclass(frozen=True)
class JointTrajectory:
    times: np.ndarray
    spline: CubicHermiteSpline
    peak_velocity: float

    @classmethod
    def build(cls, waypoints, *, max_velocity, min_duration):
        q = np.asarray(waypoints, dtype=float)
        if q.ndim != 2 or len(q) < 2 or not np.isfinite(q).all():
            raise ValueError("Trajectory requires finite complete joint waypoints")
        if (
            not np.isfinite([max_velocity, min_duration]).all()
            or min(max_velocity, min_duration) <= 0
        ):
            raise ValueError("Invalid trajectory timing")
        durations = np.maximum(
            min_duration,
            1.5 * np.max(np.abs(np.diff(q, axis=0)), axis=1) / max_velocity,
        )
        times = np.r_[0.0, np.cumsum(durations)]
        slopes = PchipInterpolator(times, q).derivative()(times)
        slopes[0] = slopes[-1] = 0.0
        spline = CubicHermiteSpline(times, q, slopes)
        # Exact extrema of each quadratic velocity polynomial, not a sampled cap.
        peak = 0.0
        for i, duration in enumerate(durations):
            for joint in range(q.shape[1]):
                a, b, c = (
                    3 * spline.c[0, i, joint],
                    2 * spline.c[1, i, joint],
                    spline.c[2, i, joint],
                )
                ts = [0.0, duration]
                if a != 0 and 0 < -b / (2 * a) < duration:
                    ts.append(-b / (2 * a))
                peak = max(peak, *(abs(a * t * t + b * t + c) for t in ts))
        scale = max(1.0, peak / max_velocity)
        times *= scale
        spline = CubicHermiteSpline(times, q, slopes / scale)
        return cls(times, spline, peak / scale)

    @property
    def duration(self):
        return float(self.times[-1])

    def samples(self, count_per_segment):
        return np.concatenate(
            [
                self.spline(np.linspace(a, b, count_per_segment))
                for a, b in zip(self.times[:-1], self.times[1:])
            ]
        )
