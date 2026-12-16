"""Lead-vehicle track: Kalman filter + track management ("object persistence").

One `LeadTracker` per run. Every frame call `step(dt, camera, radar, ego_accel)` with the
GapMeasurements of that frame (None when a sensor has nothing) and the ego acceleration (used
as a known input of the prediction), and read the TrackEstimate.

Modes, all on the same filter so the comparison is fair:
- "camera": camera updates only (closing speed must be inferred from successive gaps);
- "radar":  radar updates only (range + Doppler range-rate);
- "fused":  both, radar first (it carries the rate), then camera.
Plus two baselines without any filter: "camera_raw", "radar_raw" (RawEstimator).

Track life cycle:
    none --measurement--> tentative --M of N updates--> confirmed
    confirmed --no update--> coasting (prediction only) --too long / too uncertain--> none
A measurement far from the prediction (NIS above the chi-square gate) is rejected: it is
probably another object (ghost, adjacent car). Many consecutive rejections mean the lead
itself changed (cut-in, lead left the lane): the track restarts from the new measurements.
A *closer* vehicle that keeps being rejected (a stopped car revealed after a bend, a cut-in)
takes over sooner, after reinit_closer_after consistent frames (at once for a tentative track).

Fused confirmation needs the camera (a radar ghost must never warn), except in an emergency:
a vehicle-like radar track closing in fast at short range (TTC < urgent_ttc_s) is confirmed
radar-only, flagged `radar_only`, so a blind camera (lead around a bend) does not leave the
driver without a warning (issue 3).

Physical limits: the gap never goes below 0. A coasting track cannot integrate the last
closing speed through the lead (at contact both sensors lose it): the gap stops at 0 and
the closing speed is zeroed.
"""

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from svs.fusion.kalman import H_CAMERA, H_RADAR, ConstantVelocityKF

MODES = ("camera_raw", "radar_raw", "camera", "radar", "fused")


@dataclass(frozen=True)
class TrackEstimate:
    status: str                              # "none", "tentative", "confirmed", "coasting", "raw"
    gap_m: Optional[float] = None
    gap_rate_mps: Optional[float] = None     # negative = closing in
    sigma_gap_m: Optional[float] = None
    sigma_rate_mps: Optional[float] = None
    updated_by: tuple = ()                   # sources accepted this frame
    rejected: tuple = ()                     # sources gated out this frame
    nis: dict = field(default_factory=dict)  # source -> NIS of the accepted update
    radar_only: bool = False                 # fused track confirmed by the radar alone (emergency rule)

    @property
    def valid(self):
        return self.gap_m is not None

    @property
    def confirmed(self):
        """True when downstream logic (warning, controller) may act on the estimate."""
        return self.status in ("confirmed", "coasting", "raw") and self.valid

    @property
    def closing_speed_mps(self):
        return None if self.gap_rate_mps is None else -self.gap_rate_mps


def _model(m):
    """(z, H, R) of a GapMeasurement for the Kalman filter."""
    if m.rate_mps is not None:
        return (np.array([m.gap_m, m.rate_mps]), H_RADAR,
                np.diag([m.sigma_gap_m ** 2, m.sigma_rate_mps ** 2]))
    return np.array([m.gap_m]), H_CAMERA, np.array([[m.sigma_gap_m ** 2]])


class Estimator(ABC):
    """What the pipeline needs from any lead estimator: one estimate per frame, and a guess of
    the next gap. Both implementations share it, so the pipeline never checks what it holds."""

    @abstractmethod
    def step(self, dt, camera=None, radar=None, ego_accel=0.0):
        """Take this frame's GapMeasurements (None when a sensor has nothing); return a TrackEstimate."""

    @abstractmethod
    def predicted_gap(self, dt):
        """Gap expected `dt` seconds ahead, or None when the estimator cannot predict."""


class LeadTracker(Estimator):
    def __init__(self, cfg, mode="fused"):
        if mode not in ("camera", "radar", "fused"):
            raise ValueError(f"LeadTracker mode must be camera, radar or fused, not {mode!r}")
        self.cfg = cfg
        self.mode = mode
        self.history = deque(maxlen=cfg.confirm_window)
        self.reset()

    def reset(self):
        self.kf = None
        self.status = "none"
        self.history.clear()
        self.since_update_s = 0.0
        self.consecutive_rejects = 0
        self.camera_hits = 0
        self.vehicle_hits = 0          # consecutive accepted vehicle-like radar updates
        self.radar_only = False
        self._closer = None            # (gap, rate, frames) of a closer object being gated out

    # --- public ------------------------------------------------------------------------

    def step(self, dt, camera=None, radar=None, ego_accel=0.0):
        camera = camera if self.mode in ("camera", "fused") else None
        radar = radar if self.mode in ("radar", "fused") else None

        if self.kf is None:
            used = self._initialize(camera, radar)
            return self._estimate(used, (), {})

        self.kf.predict(dt, -ego_accel if self.cfg.use_ego_accel else 0.0)
        self._enforce_physical()
        accepted, rejected, nis = [], [], {}
        for m in (radar, camera):
            if m is None:
                continue
            z, H, R = _model(m)
            _, _, value = self.kf.innovation(z, H, R)
            gate = self.cfg.gate_chi2_2d if len(z) == 2 else self.cfg.gate_chi2_1d
            if value <= gate:
                self.kf.update(z, H, R)
                accepted.append(m)
                nis[m.source] = value
            else:
                rejected.append(m)
        self._enforce_physical()
        accepted_src = tuple(m.source for m in accepted)
        rejected_src = tuple(m.source for m in rejected)

        self._bookkeeping(dt, accepted, rejected, camera)

        closer = self._closer_object(dt, rejected, accepted_src)
        if closer is not None:
            # A nearer vehicle keeps disagreeing with the track: it is the new lead.
            self.reset()
            used = self._start_from(closer, camera, radar)
            return self._estimate(used, rejected_src, {})

        if self.consecutive_rejects >= self.cfg.reinit_after:
            # The measurements keep disagreeing with the track: the lead has changed.
            self.reset()
            used = self._initialize(camera, radar)
            return self._estimate(used, rejected_src, {})

        if self._should_drop():
            self.reset()
        return self._estimate(accepted_src, rejected_src, nis)

    def predicted_gap(self, dt):
        """Gap the track expects at the next step (None without a confirmed track)."""
        if self.kf is None or self.status not in ("confirmed", "coasting"):
            return None
        return self.kf.gap + self.kf.gap_rate * dt

    # --- internals ---------------------------------------------------------------------

    def _agree(self, camera, radar):
        cfg = self.cfg
        return (abs(camera.lateral_m - radar.lateral_m) <= cfg.max_lateral_disagreement_m
                and abs(camera.gap_m - radar.gap_m) <= 3.0 * np.hypot(camera.sigma_gap_m, radar.sigma_gap_m))

    def _initialize(self, camera, radar):
        """Start a tentative track; returns the sources used."""
        if camera is not None and radar is not None:
            if self._agree(camera, radar):
                self._start(radar)
                self._add_camera(camera)
                return ("radar", "camera")
            # Disagreement: trust the camera, which knows the object is a vehicle in our lane.
            self._start(camera)
            return ("camera",)
        if radar is not None:
            self._start(radar)
            return ("radar",)
        if camera is not None:
            self._start(camera)
            return ("camera",)
        return ()

    def _start_from(self, m, camera, radar):
        """Start a tentative track on measurement m, adding the other sensor if it agrees."""
        self._start(m)
        if m.source == "radar" and camera is not None and self._agree(camera, m):
            self._add_camera(camera)
            return ("radar", "camera")
        if m.source == "camera" and radar is not None and self._agree(m, radar):
            z, H, R = _model(radar)
            self.kf.update(z, H, R)
            self.vehicle_hits = int(radar.vehicle_like)
            return ("camera", "radar")
        return (m.source,)

    def _add_camera(self, camera):
        z, H, R = _model(camera)
        self.kf.update(z, H, R)
        self.camera_hits = 1

    def _start(self, m):
        if m.rate_mps is not None:
            x0 = [m.gap_m, m.rate_mps]
            P0 = np.diag([m.sigma_gap_m ** 2, m.sigma_rate_mps ** 2])
        else:
            x0 = [m.gap_m, 0.0]
            P0 = np.diag([m.sigma_gap_m ** 2, self.cfg.init_rate_sigma_mps ** 2])
        self.kf = ConstantVelocityKF(x0, P0, self.cfg.sigma_accel_mps2)
        self.status = "tentative"
        self.history.clear()
        self.history.append(True)
        self.since_update_s = 0.0
        self.consecutive_rejects = 0
        self.camera_hits = int(m.source == "camera")
        self.vehicle_hits = int(m.source == "radar" and m.vehicle_like)
        self._enforce_physical()

    def _enforce_physical(self):
        """The gap cannot be negative: stop at contact instead of integrating through the lead."""
        if self.kf.x[0] < 0.0:
            self.kf.x[0] = 0.0
            self.kf.x[1] = max(self.kf.x[1], 0.0)

    def _bookkeeping(self, dt, accepted, rejected, camera):
        sources = [m.source for m in accepted]
        self.history.append(bool(accepted))
        if "camera" in sources:
            self.camera_hits += 1
            self.radar_only = False
        radar = next((m for m in accepted if m.source == "radar"), None)
        if radar is not None:
            self.vehicle_hits = self.vehicle_hits + 1 if radar.vehicle_like else 0
        if accepted:
            self.since_update_s = 0.0
            self.consecutive_rejects = 0
        else:
            self.since_update_s += dt
            self.consecutive_rejects = self.consecutive_rejects + 1 if rejected else 0

        if self.status == "tentative":
            needs_camera = self.mode == "fused" and self.cfg.fused_confirm_requires_camera
            if sum(self.history) >= self.cfg.confirm_hits:
                if self.camera_hits > 0 or not needs_camera:
                    self.status = "confirmed"
                elif self._urgent(radar, camera):
                    self.status = "confirmed"
                    self.radar_only = True
        elif self.status in ("confirmed", "coasting"):
            self.status = "confirmed" if accepted else "coasting"

    def _urgent(self, radar, camera):
        """Emergency radar-only confirmation of a fused track (see the module docstring)."""
        cfg = self.cfg
        if not cfg.urgent_confirm or radar is None or self.vehicle_hits < 2:
            return False
        if camera is not None:
            # The camera sees a vehicle in our lane that is not this target: not our lead.
            return False
        gap, rate = self.kf.gap, self.kf.gap_rate
        return gap <= cfg.urgent_max_gap_m and rate < -0.5 and gap / -rate < cfg.urgent_ttc_s

    def _closer_object(self, dt, rejected, accepted_src):
        """A rejected vehicle-like measurement well in front of the track, consistent over
        reinit_closer_after frames (1 for a tentative track). Returns it when it should take over."""
        cfg = self.cfg
        if self.mode == "fused" and "camera" in accepted_src:
            self._closer = None          # the camera vouches for the current track
            return None
        closer = [m for m in rejected if m.vehicle_like and m.gap_m < self.kf.gap - cfg.reinit_closer_margin_m]
        if not closer:
            self._closer = None
            return None
        m = min(closer, key=lambda m: m.gap_m)
        frames = 1
        if self._closer is not None:
            gap, rate, n = self._closer
            if abs(m.gap_m - (gap + rate * dt)) <= 3.0 * m.sigma_gap_m + 0.5:
                frames = n + 1
        rate = m.rate_mps if m.rate_mps is not None else (self._closer[1] if self._closer else self.kf.gap_rate)
        self._closer = (m.gap_m, rate, frames)
        needed = 1 if self.status == "tentative" else cfg.reinit_closer_after
        return m if frames >= needed else None

    def _should_drop(self):
        cfg = self.cfg
        if self.since_update_s > cfg.max_coast_s or self.kf.sigma_gap > cfg.max_gap_sigma_m:
            return True
        # A tentative track that can no longer reach M hits in its window is noise.
        if self.status == "tentative" and len(self.history) == self.history.maxlen:
            return sum(self.history) < cfg.confirm_hits
        return False

    def _estimate(self, updated_by, rejected, nis):
        if self.kf is None:
            return TrackEstimate("none", rejected=rejected)
        return TrackEstimate(
            status=self.status,
            gap_m=self.kf.gap,
            gap_rate_mps=self.kf.gap_rate,
            sigma_gap_m=self.kf.sigma_gap,
            sigma_rate_mps=self.kf.sigma_rate,
            updated_by=updated_by,
            rejected=rejected,
            nis=nis,
            radar_only=self.radar_only,
        )


class RawEstimator(Estimator):
    """Baseline without a filter: the latest measurement as is.

    camera_raw infers the closing speed by differencing two consecutive camera gaps, which
    is what a naive camera-only system would do (and why its TTC is so noisy).
    """

    def __init__(self, source):
        if source not in ("camera", "radar"):
            raise ValueError(source)
        self.source = source
        self._previous = None   # (gap, seconds since)

    def predicted_gap(self, dt):
        """Always None: with no motion model there is nothing to predict."""
        return None

    def step(self, dt, camera=None, radar=None, ego_accel=0.0):
        m = camera if self.source == "camera" else radar
        if m is None:
            if self._previous is not None:
                gap, age = self._previous
                self._previous = (gap, age + dt) if age + dt < 0.2 else None
            return TrackEstimate("none")

        rate = m.rate_mps
        if self.source == "camera":
            rate = None
            if self._previous is not None:
                prev_gap, age = self._previous
                rate = (m.gap_m - prev_gap) / (age + dt)
            self._previous = (m.gap_m, 0.0)
        return TrackEstimate("raw", gap_m=m.gap_m, gap_rate_mps=rate, sigma_gap_m=m.sigma_gap_m,
                             sigma_rate_mps=m.sigma_rate_mps, updated_by=(m.source,))


def make_estimator(mode, cfg) -> Estimator:
    if mode == "camera_raw":
        return RawEstimator("camera")
    if mode == "radar_raw":
        return RawEstimator("radar")
    return LeadTracker(cfg, mode)
