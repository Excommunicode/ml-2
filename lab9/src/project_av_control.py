# %% [markdown]
# # Project 3 — Autonomous Vehicle Control
#
# **Research question:** can a reinforcement learning agent learn safe and efficient driving behaviour
# under different traffic conditions?
#
# **Mission.** Build a driving simulator, define the MDP, implement a traditional controller and a modern
# policy-gradient agent, train, evaluate on safety / efficiency / lane keeping, and then break the reward
# on purpose to see what changes.
#
# | # | Step | Section |
# |---|---|---|
# | 1 | Simulated driving environment (road, traffic, obstacles) | §1 |
# | 2 | State space, action space, reward function | §1 |
# | 3 | Baseline control strategy | §2 |
# | 4 | PPO agent and training | §3 |
# | 5 | Evaluation: collisions, TTC violations, travel time, lane keeping, efficiency | §4 |
# | 6 | RL versus traditional control | §4 |
# | 7 | Traffic density, road friction, reward design | §5 |
#
# Everything below is written from scratch on NumPy and PyTorch: the environment is a vectorised
# simulator (about a thousand kilometres of driving per minute on a laptop CPU), and PPO is implemented
# explicitly rather than imported, so every term in the objective is visible.
#
# **The short answer, stated up front, is "partly", and the rest of the notebook is the measurement
# behind it.** PPO learns lane keeping, speed regulation and car following from a 53-number observation,
# and it finishes 95 % of its episodes on the road. It does not learn to brake hard: it rear-ends slower
# traffic in 5–33 % of episodes depending on density, it never once uses a hard brake in 120 evaluation
# episodes, and it never changes lanes to overtake. A tuned IDM + Stanley stack, on the same seeds, crashes
# in 0–2.5 %.
#
# The interesting part is not the ranking. It is *why* the RL agent fails, and this notebook measures it:
# the reward decides which parts of driving the agent learns, and a shaping term that is strong enough to
# keep it in its lane is not strong enough to teach it to stop.

# %%
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib.patches import Rectangle

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

os.makedirs("../reports", exist_ok=True)
os.makedirs("../data", exist_ok=True)
os.makedirs("../models", exist_ok=True)
plt.rcParams["figure.figsize"] = (6.5, 4.0)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

pd.set_option("display.width", 140)
print("numpy", np.__version__, "| torch", torch.__version__, "| pandas", pd.__version__)

# %% [markdown]
# ## 1. The simulated driving environment
#
# ### What is simulated, and what is not
#
# A three-lane road segment, an ego vehicle on a bicycle model, and background traffic that follows an
# Intelligent Driver Model in its own lane. Traffic is *recycled* through a moving window
# (150 m ahead, 50 m behind the ego) so an episode is not bounded by a finite road: the ego drives until
# it crashes, leaves the road, or the 35 s time limit expires.
#
# Three things are deliberately absent, and they matter for the conclusions:
#
# * **No road curvature.** Lane keeping here is lateral position on a straight road. Curvature adds a
#   feed-forward term that the ego controls do not have, so this is the easy half of the problem.
# * **Traffic never changes lane.** Lane changes are the ego's privilege. That makes traffic predictable
#   and makes the task easier than a real motorway.
# * **No perception.** The policy receives ground-truth positions of the six nearest vehicles. There is no
#   camera, no detection latency, no occlusion. Detection error is the dominant failure mode of real
#   systems and it is not modelled.
#
# ### State
#
# | Block | Dim | Contents |
# |---|---|---|
# | ego | 8 | speed, lateral error to lane centre, heading, previous accel, previous steering, friction, speed limit, episode progress |
# | lane | 3 | one-hot lane index |
# | neighbours | 6 × 6 | six nearest vehicles: longitudinal gap, lateral offset, closing speed, same-lane flag, presence flag, speed |
# | gaps ahead | 3 × 2 | per lane: free distance to the next vehicle, its speed |
#
# 53 numbers, all normalised to roughly [-1, 2]. The per-lane gaps are the important hand-engineered part:
# without them the policy has to rediscover "which lane is free" from the neighbour list, which it does
# badly at high density.
#
# ### Action
#
# Two continuous values in [-1, 1]: **steering**, normalised so that ±1 is the largest lateral
# acceleration the tyres can hold at the current speed (`v²tanδ/L = lat_grip·μ·g`), and **pedal**,
# where +1 is 3 m/s² of drive and −1 is 8 m/s² of braking, clipped by `μ·g`. Throttle/brake and steer in
# one vector, no discrete gear-style abstraction.
#
# Normalising the steering by the grip limit rather than by a fixed wheel angle is not cosmetic: at 20 m/s
# the grip-limited angle is 0.05 rad out of a nominal 0.5, so a fixed-angle action spends 90 % of its range
# on steering the front wheels into a slide and gives the policy a few percent of useful resolution.
#
# ### Reward
#
# $$r_t = \underbrace{1.0\,\min(v_t/v_{lim},1)}_{\text{progress}}
#        - \underbrace{0.4\,[v_t>v_{lim}](v_t-v_{lim})^2/3^2}_{\text{overspeed}}
#        - \underbrace{0.8\,\big[(|e_y|-0.2)_+/(w/2)\big]^2}_{\text{lane keeping, 0.2 m dead band}}
#        - \underbrace{0.5\,(\psi/0.2)^2}_{\text{heading}}
#        - \underbrace{0.10\,(a/8)^2}_{\text{comfort}}
#        - \underbrace{0.10\,(\dot a/8)^2}_{\text{jerk}}
#        - \underbrace{1.0\,(2.5-\mathrm{TTC})_+/2.5}_{\text{closing fast}}
#        - \underbrace{1.2\,(1.5-h)_+/1.5}_{\text{tailgating},\; h=\text{gap}/v}$$
#
# plus terminal penalties of −100 for a collision and −40 for leaving the road. The weights are a design
# choice, and §5 shows what happens when they are changed — that experiment is the honest test of whether
# the agent is optimising driving or optimising the number I wrote down.
#
# The balance matters more than any single value. My first version weighted lane keeping at 2.5 against
# progress at 0.9, and the agent learned the only consistent way to keep the offset at zero: **stop**.
# The progress term has to dominate, and lane keeping has to be a soft pull with a dead band, or the
# greedy solution to the reward is a parked car.

# %%
@dataclass(frozen=True)
class Scenario:
    """One driving condition: how much traffic, how slippery, how fast it may go."""

    density: float = 16.0          # vehicles per kilometre per lane
    mu: float = 0.90               # tyre-road friction coefficient
    speed_limit: float = 27.0      # m/s (~97 km/h)
    start_lane: int | None = None

    def label(self) -> str:
        grip = "dry" if self.mu > 0.75 else ("wet" if self.mu > 0.45 else "ice")
        return f"{self.density:.0f} veh/km/lane, {grip}"


@dataclass(frozen=True)
class SimConfig:
    dt: float = 0.1
    n_lanes: int = 3
    lane_width: float = 3.7        # m
    vehicle_len: float = 4.5
    vehicle_width: float = 1.9
    wheelbase: float = 2.7
    v_max: float = 35.0
    a_throttle: float = 3.0        # action +1.0 == 3 m/s^2 of drive
    a_brake: float = 8.0           # action -1.0 == 8 m/s^2 of braking (~0.8 g dry)
    delta_max: float = 0.5         # rad
    long_grip: float = 0.90        # share of mu*g available for braking
    lat_grip: float = 0.85         # share of mu*g available laterally
    g: float = 9.81
    max_steps: int = 350           # 35 s
    n_slots: int = 48              # traffic slots per environment
    k_obs: int = 6                 # neighbours in the observation
    window_ahead: float = 150.0
    window_behind: float = 50.0
    spawn_lo: float = 110.0
    spawn_hi: float = 150.0


@dataclass(frozen=True)
class RewardConfig:
    """Per-step weights. Progress is deliberately the largest positive term: an agent that drives
    well but slowly is a different failure from an agent that drives fast and unsafely, and the
    weights decide which one you get."""

    progress: float = 1.0
    overspeed: float = 0.4
    lane: float = 0.8
    heading: float = 0.5
    comfort: float = 0.10
    smooth: float = 0.10
    ttc: float = 1.0               # closing fast on a slower car
    headway: float = 1.2           # following too close, even at a constant gap
    collision: float = -100.0
    offroad: float = -40.0
    lane_deadband: float = 0.2     # metres of offset that cost nothing


DEFAULT_CFG = SimConfig()
DEFAULT_REWARD = RewardConfig()
TRAIN = Scenario(density=16.0, mu=0.90, speed_limit=27.0)

# %% [markdown]
# ### The environment
#
# One class, `n` copies of the simulator running in parallel on arrays of shape `(n, 48)`. The same code
# serves training (n = 16) and evaluation (n = 40), which removes the usual "the evaluation environment is
# subtly different" bug.
#
# Two details worth reading:
#
# * **Friction enters twice.** It caps braking (`-mu g`) *and* caps the steering angle through the lateral
#   acceleration limit `v² tan(δ)/L ≤ lat_grip·mu·g`. On ice at 30 m/s that leaves about 0.02 rad of steering —
#   physically correct, and the reason the traditional controller falls apart there.
# * **Episodes are recycled, not respawned.** On termination the environment resets that lane in place and
#   returns both the observation *after* the reset and `final_obs`, the observation of the terminal state.
#   The trainer needs the latter to bootstrap correctly at the time limit.

# %%
class DrivingEnv:
    """Vectorised three-lane driving simulator."""

    def __init__(self, n_envs: int = 1, cfg: SimConfig = DEFAULT_CFG,
                 reward: RewardConfig = DEFAULT_REWARD, seed: int = 0, sampler=None):
        self.cfg = cfg
        self.rw = reward
        self.n = int(n_envs)
        self.rng = np.random.default_rng(seed)
        self.sampler = sampler                      # callable(rng) -> Scenario, used on auto-reset
        self.centers = (np.arange(cfg.n_lanes) - (cfg.n_lanes - 1) / 2) * cfg.lane_width
        self.half_road = cfg.n_lanes * cfg.lane_width / 2
        self.obs_dim = 8 + cfg.n_lanes + cfg.k_obs * 6 + cfg.n_lanes * 2

        n, M = self.n, cfg.n_slots
        self.x = np.zeros(n); self.y = np.zeros(n); self.psi = np.zeros(n)
        self.v = np.zeros(n); self.delta = np.zeros(n); self.a_prev = np.zeros(n)
        self.delta_norm = np.zeros(n)
        self.steps = np.zeros(n, dtype=int)
        self.mu = np.full(n, 0.9); self.vlim = np.full(n, 27.0); self.density = np.full(n, 16.0)
        self.scen = [TRAIN] * n

        self.tx = np.zeros((n, M)); self.ty = np.zeros((n, M)); self.tv = np.zeros((n, M))
        self.tv0 = np.zeros((n, M)); self.tlane = np.zeros((n, M), dtype=int)
        self.tact = np.zeros((n, M), dtype=bool)

        self._acc_keys = ("dist", "time", "lat_sq", "lat_max", "viol", "hard", "lane_ch", "abs_a", "min_ttc", "speed", "ret")
        self.ep = {k: np.zeros(n) for k in self._acc_keys}
        self.ep_lane = np.zeros(n, dtype=int)
        self.ep_id = np.zeros(n, dtype=int)          # bumps on every reset, lets controllers resync
        self.episodes: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def accel_from_action(self, a: np.ndarray) -> np.ndarray:
        """Map the normalised pedal in [-1, 1] to an acceleration in m/s^2."""
        return np.where(a > 0, a * self.cfg.a_throttle, a * self.cfg.a_brake)

    def action_from_accel(self, acc: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`accel_from_action`, for the traditional controllers."""
        return np.clip(np.where(acc > 0, acc / self.cfg.a_throttle, acc / self.cfg.a_brake), -1.0, 1.0)

    def steer_limit(self) -> np.ndarray:
        """Largest steering angle the tyres can hold at the current speed.

        action *steer* 1.0 means "use all the lateral grip available", not "turn the wheel 0.5 rad".
        Scaling the steering by a fixed angle instead makes the useful part of the action space a few
        percent wide at motorway speed: at 20 m/s the grip limit is 0.05 rad out of a nominal 0.5, so a
        policy exploring with sigma = 0.2 saturates the front wheels on every step and learns nothing.
        """
        v = np.maximum(self.v, 1.0)
        limit = np.arctan(self.cfg.lat_grip * self.mu * self.cfg.g * self.cfg.wheelbase / v ** 2)
        return np.minimum(limit, self.cfg.delta_max)

    def current_lane(self) -> np.ndarray:
        raw = self.y / self.cfg.lane_width + (self.cfg.n_lanes - 1) / 2
        return np.clip(np.rint(raw), 0, self.cfg.n_lanes - 1).astype(int)

    def _desired_count(self) -> np.ndarray:
        cfg = self.cfg
        return np.rint(self.density * cfg.n_lanes * (cfg.window_ahead + cfg.window_behind) / 1000).astype(int)

    def _lane_speed_factor(self, lane: np.ndarray) -> np.ndarray:
        # right lane slow, left lane fast -- the structure that makes overtaking necessary
        factors = np.array([0.72, 0.85, 0.95])
        return factors[np.clip(lane, 0, 2)]

    def _draw_speed(self, e: int, lane: int) -> float:
        base = self._lane_speed_factor(np.array(lane)) * self.vlim[e]
        return float(np.clip(base * self.rng.uniform(0.75, 1.12), 5.0, self.cfg.v_max))

    # ------------------------------------------------------------------ reset
    def reset(self, scenarios=None) -> np.ndarray:
        if scenarios is None:
            scenarios = [self.sampler(self.rng) if self.sampler else self.scen[i] for i in range(self.n)]
        elif isinstance(scenarios, Scenario):
            scenarios = [scenarios] * self.n
        self.episodes = []
        self._reset_idx(np.arange(self.n), scenarios)
        return self._obs()

    def _reset_idx(self, idx: np.ndarray, scenarios: list[Scenario]) -> None:
        cfg = self.cfg
        for e, sc in zip(idx, scenarios):
            self.scen[e] = sc
            self.mu[e] = sc.mu
            self.vlim[e] = sc.speed_limit
            self.density[e] = sc.density
            lane = int(self.rng.integers(0, cfg.n_lanes)) if sc.start_lane is None else sc.start_lane
            self.x[e] = 0.0
            self.y[e] = self.centers[lane] + self.rng.uniform(-0.3, 0.3)
            self.psi[e] = self.rng.normal(0.0, 0.01)
            self.v[e] = float(np.clip(self.rng.uniform(14.0, 20.0), 5.0, sc.speed_limit))
            self.delta[e] = 0.0
            self.delta_norm[e] = 0.0
            self.a_prev[e] = 0.0
            self.steps[e] = 0
            for k in self._acc_keys:
                self.ep[k][e] = np.inf if k == "min_ttc" else 0.0
            self.ep_lane[e] = lane
            self.ep_id[e] += 1
            self._populate(e)

    def _populate(self, e: int) -> None:
        """Fill the traffic window of environment `e` with a lane-ordered platoon."""
        cfg = self.cfg
        self.tact[e] = False
        spacing = max(9.0, 1000.0 / max(self.density[e], 1e-3))
        slots = np.flatnonzero(~self.tact[e])
        ptr = 0
        for lane in range(cfg.n_lanes):
            pos = -cfg.window_behind + self.rng.uniform(0.0, 0.7 * spacing)
            while pos < cfg.window_ahead and ptr < len(slots):
                if lane == self.ep_lane[e] and abs(pos) < 16.0:
                    pos += spacing * self.rng.uniform(0.7, 1.4)  # never spawn on the ego
                    continue
                j = int(slots[ptr]); ptr += 1
                self.tact[e, j] = True
                self.tx[e, j] = self.x[e] + pos
                self.ty[e, j] = self.centers[lane]
                self.tlane[e, j] = lane
                self.tv[e, j] = self.tv0[e, j] = self._draw_speed(e, lane)
                pos += spacing * self.rng.uniform(0.7, 1.4)

    def _spawn_one(self, e: int, j: int) -> bool:
        cfg = self.cfg
        for _ in range(6):
            lane = int(self.rng.integers(0, cfg.n_lanes))
            x = self.x[e] + self.rng.uniform(cfg.spawn_lo, cfg.spawn_hi)
            same = self.tact[e] & (self.tlane[e] == lane)
            if np.all(np.abs(self.tx[e, same] - x) > 14.0):
                self.tact[e, j] = True
                self.tx[e, j] = x
                self.ty[e, j] = self.centers[lane]
                self.tlane[e, j] = lane
                self.tv[e, j] = self.tv0[e, j] = self._draw_speed(e, lane)
                return True
        return False

    def _recycle(self) -> None:
        """Vehicles that fall out of the window are dropped and re-spawned ahead."""
        behind = self.tx < (self.x - self.cfg.window_behind)[:, None]
        self.tact &= ~(behind & self.tact)
        want = self._desired_count()
        have = self.tact.sum(1)
        for e in np.flatnonzero(have < want):
            free = np.flatnonzero(~self.tact[e])
            for j in free[: int(want[e] - have[e])]:
                if not self._spawn_one(e, int(j)):
                    break

    # ------------------------------------------------------------------ traffic
    def _move_traffic(self) -> None:
        cfg = self.cfg
        n, M = self.tx.shape
        # sort lane-major so that inside a lane the next slot is the leading vehicle
        key = np.where(self.tact, self.tlane * 1e6 + self.tx, np.inf)
        order = np.argsort(key, axis=1, kind="stable")
        stx = np.take_along_axis(self.tx, order, 1)
        stv = np.take_along_axis(self.tv, order, 1)
        slane = np.take_along_axis(self.tlane, order, 1)
        sact = np.take_along_axis(self.tact, order, 1)
        same = (slane[:, 1:] == slane[:, :-1]) & sact[:, 1:] & sact[:, :-1]
        gap_sorted = np.where(same, stx[:, 1:] - stx[:, :-1], np.inf)
        lead_sorted = np.where(same, stv[:, 1:], np.inf)

        lead_gap = np.full((n, M), np.inf); lead_v = np.full((n, M), np.inf)
        lead_gap[:, :-1] = gap_sorted
        lead_v[:, :-1] = lead_sorted
        lg = np.empty_like(lead_gap); lv = np.empty_like(lead_v)
        np.put_along_axis(lg, order, lead_gap, 1)
        np.put_along_axis(lv, order, lead_v, 1)

        # the ego is an obstacle too: traffic behind it must keep its distance
        dx_ego = self.x[:, None] - self.tx
        eyes = np.abs(self.y[:, None] - self.ty) < 2.0
        cand = np.where(self.tact & eyes & (dx_ego > 0), dx_ego, np.inf)
        better = cand < lg
        lv = np.where(better, self.v[:, None], lv)
        lg = np.where(better, cand, lg)

        lv_eff = np.where(np.isfinite(lg), lv, self.tv)
        gap_eff = np.where(np.isfinite(lg), lg, 1e9)
        s_star = 2.0 + np.maximum(0.0, self.tv * 1.4 + self.tv * (self.tv - lv_eff) / (2 * np.sqrt(1.5 * 2.0)))
        acc = 1.5 * (1.0 - (self.tv / np.maximum(self.tv0, 1.0)) ** 4 - (s_star / gap_eff) ** 2)
        acc = np.clip(acc, -5.0, 1.5)
        self.tv = np.clip(self.tv + acc * cfg.dt, 0.0, cfg.v_max)
        self.tx = self.tx + self.tv * cfg.dt

    # ------------------------------------------------------------------ reward
    def _reward_terms(self, acc: np.ndarray, jerk: np.ndarray):
        cfg, rw = self.cfg, self.rw
        lane = self.current_lane()
        y_err = self.y - self.centers[lane]
        v_eff = self.v * np.cos(self.psi)

        speed = rw.progress * np.clip(v_eff / self.vlim, 0.0, 1.0)
        over = -rw.overspeed * np.clip((v_eff - self.vlim) / cfg.a_throttle, 0.0, None) ** 2
        off_centre = np.maximum(np.abs(y_err) - rw.lane_deadband, 0.0) / (cfg.lane_width / 2)
        lane_term = -rw.lane * np.minimum(off_centre ** 2, 2.5)
        head_term = -rw.heading * np.minimum((self.psi / 0.2) ** 2, 2.0)
        comfort = -rw.comfort * (acc / cfg.a_brake) ** 2
        smooth = -rw.smooth * (jerk / 8.0) ** 2

        dx = self.tx - self.x[:, None]
        dy = self.ty - self.y[:, None]
        same = np.abs(dy) < cfg.vehicle_width
        ahead = np.where(self.tact & same & (dx > 0), dx, np.inf)
        ar = np.arange(self.n)
        j = ahead.argmin(1)
        gap = ahead[ar, j]
        lead_v = np.where(np.isfinite(gap), self.tv[ar, j], 0.0)
        closing = self.v - lead_v
        ttc = np.where(np.isfinite(gap) & (closing > 0.5), gap / np.maximum(closing, 0.5), np.inf)
        # two safety shapes: time-to-collision catches closing, time headway catches tailgating
        safe_ttc = -rw.ttc * np.clip(2.5 - ttc, 0.0, 2.5) / 2.5
        headway = np.where(np.isfinite(gap), gap / np.maximum(self.v, 1.0), np.inf)
        safe_gap = -rw.headway * np.clip(1.5 - headway, 0.0, 1.5) / 1.5
        safe = safe_ttc + safe_gap

        hit = (np.abs(dx) < cfg.vehicle_len + 0.2) & (np.abs(dy) < cfg.vehicle_width) & self.tact
        crashed = hit.any(1)
        hit_slot = np.where(crashed, hit.argmax(1), 0)
        offroad = np.abs(self.y) > self.half_road
        reward = speed + over + lane_term + head_term + comfort + smooth + safe
        reward = reward + crashed * rw.collision + offroad * rw.offroad
        return reward, lane, y_err, ttc, crashed, offroad, hit_slot

    # ------------------------------------------------------------------ step
    def step(self, actions):
        cfg = self.cfg
        act = np.clip(np.asarray(actions, dtype=np.float64).reshape(self.n, 2), -1.0, 1.0)

        # steering normalised to the lateral grip circle, braking limited by the longitudinal one
        steer = act[:, 0] * self.steer_limit()
        self.delta_norm = act[:, 0].copy()
        acc = self.accel_from_action(act[:, 1])
        acc = np.maximum(acc, -cfg.long_grip * self.mu * cfg.g)

        jerk = (acc - self.a_prev) / cfg.dt
        self.a_prev = acc
        self.delta = steer
        self.psi = self.psi + self.v * np.tan(steer) / cfg.wheelbase * cfg.dt
        self.x = self.x + self.v * np.cos(self.psi) * cfg.dt
        self.y = self.y + self.v * np.sin(self.psi) * cfg.dt
        self.v = np.clip(self.v + acc * cfg.dt, 0.0, cfg.v_max)
        self.steps = self.steps + 1

        self._move_traffic()
        self._recycle()

        reward, lane, y_err, ttc, crashed, offroad, hit_slot = self._reward_terms(acc, jerk)
        timeout = self.steps >= cfg.max_steps
        done = crashed | offroad | timeout

        # ---- episode bookkeeping
        dt = cfg.dt
        self.ep["ret"] += reward
        self.ep["dist"] += self.v * dt
        self.ep["speed"] += self.v * dt
        self.ep["time"] += dt
        self.ep["lat_sq"] += y_err ** 2
        self.ep["lat_max"] = np.maximum(self.ep["lat_max"], np.abs(y_err))
        self.ep["viol"] += ((ttc < 1.5) & np.isfinite(ttc)).astype(float)
        self.ep["hard"] += (acc < -0.6 * cfg.a_brake).astype(float)
        self.ep["lane_ch"] += (lane != self.ep_lane).astype(float)
        self.ep["abs_a"] += np.abs(acc) * dt
        self.ep["min_ttc"] = np.minimum(self.ep["min_ttc"], ttc)
        self.ep_lane = lane.copy()

        new_records = []
        for e in np.flatnonzero(done):
            reason = "collision" if crashed[e] else ("offroad" if offroad[e] else "timeout")
            rec = {
                "env_idx": int(e),
                "scenario": self.scen[e].label(),
                "density": self.scen[e].density,
                "mu": self.scen[e].mu,
                "reason": reason,
                "crashed": int(crashed[e]),
                "offroad": int(offroad[e]),
                "timeout": int(timeout[e] and not crashed[e] and not offroad[e]),
                "distance": self.ep["dist"][e],
                "time": self.ep["time"][e],
                "avg_speed": self.ep["speed"][e] / max(self.ep["time"][e], 1e-9),
                "lane_rmse": np.sqrt(self.ep["lat_sq"][e] / max(self.steps[e], 1)),
                "lane_max": self.ep["lat_max"][e],
                "violations": self.ep["viol"][e],
                "hard_brakes": self.ep["hard"][e],
                "lane_changes": self.ep["lane_ch"][e],
                "min_ttc": self.ep["min_ttc"][e],
                "mean_abs_acc": self.ep["abs_a"][e] / max(self.ep["time"][e], 1e-9),
                "speed_limit": self.scen[e].speed_limit,
                "episode_return": self.ep["ret"][e],
                "hit_dx": float(self.tx[e, hit_slot[e]] - self.x[e]),
                "hit_dy": float(self.ty[e, hit_slot[e]] - self.y[e]),
                "hit_v": float(self.tv[e, hit_slot[e]]),
                "hit_lane": int(self.tlane[e, hit_slot[e]]),
                "ego_y": float(self.y[e]),
            }
            rec["viol_per_km"] = rec["violations"] / max(rec["distance"] / 1000.0, 1e-9)
            rec["efficiency"] = rec["avg_speed"] / rec["speed_limit"]
            self.episodes.append(rec)
            new_records.append(rec)

        final_obs = self._obs()
        if done.any():
            self._reset_idx(np.flatnonzero(done), [self._next_scenario() for _ in range(int(done.sum()))])

        info = {"terminated": crashed | offroad, "truncated": timeout, "final_obs": final_obs}
        if new_records:
            info["episodes"] = new_records
        return self._obs(), reward, done, info

    def _next_scenario(self) -> Scenario:
        return self.sampler(self.rng) if self.sampler else self.scen[int(self.rng.integers(0, self.n))]

    # ------------------------------------------------------------------ observation
    def _obs(self) -> np.ndarray:
        cfg = self.cfg
        n = self.n
        lane = self.current_lane()
        y_err = self.y - self.centers[lane]

        ego = np.stack(
            [
                self.v / cfg.v_max,
                y_err / (cfg.lane_width / 2),
                self.psi / 0.35,
                self.a_prev / cfg.a_brake,
                self.delta_norm,
                self.mu,
                self.vlim / cfg.v_max,
                self.steps / cfg.max_steps,
            ],
            1,
        )
        onehot = np.zeros((n, cfg.n_lanes))
        onehot[np.arange(n), lane] = 1.0

        dx = self.tx - self.x[:, None]
        dy = self.ty - self.y[:, None]
        dist = np.abs(dx) + 3.0 * np.abs(dy)
        dist = np.where(self.tact, dist, np.inf)
        k = min(cfg.k_obs, cfg.n_slots)
        idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(dx, idx, 1), axis=1)
        idx = np.take_along_axis(idx, order, 1)
        sdx = np.take_along_axis(dx, idx, 1)
        sdy = np.take_along_axis(dy, idx, 1)
        stv = np.take_along_axis(self.tv, idx, 1)
        valid = np.isfinite(np.take_along_axis(dist, idx, 1))
        near = np.stack(
            [
                np.clip(sdx / 50.0, -2.0, 2.0),
                sdy / 6.0,
                np.clip((stv - self.v[:, None]) / 12.0, -2.0, 2.0),
                (np.abs(sdy) < 1.85).astype(float),
                valid.astype(float),
                stv / cfg.v_max,
            ],
            2,
        ).reshape(n, -1)

        ar = np.arange(n)
        gaps, gap_v = [], []
        for lane_id in range(cfg.n_lanes):
            ahead = np.where(self.tact & (self.tlane == lane_id) & (dx > 0), dx, np.inf)
            j = ahead.argmin(1)
            g = ahead[ar, j]
            ok = np.isfinite(g)
            gaps.append(np.where(ok, np.clip(g / 80.0, 0.0, 2.0), 2.0))
            gap_v.append(np.where(ok, self.tv[ar, j] / cfg.v_max, 1.0))

        lane_gaps = np.stack(gaps + gap_v, 1)
        return np.concatenate([ego, onehot, near, lane_gaps], axis=1)

# %% [markdown]
# ### Sanity check
#
# Before any learning: does the simulator produce episodes that look like driving? A random policy should
# crash constantly, leave the road often, and never finish on time. If it survives, the reward or the
# physics is broken.

# %%
def quick_run(env: DrivingEnv, policy, steps: int = 350) -> pd.DataFrame:
    """Step a fresh environment with `policy(env, obs) -> actions` and collect episodes."""
    env.episodes = []
    obs = env.reset()
    for _ in range(steps):
        obs, _, done, _ = env.step(policy(env, obs))
        if len(env.episodes) >= env.n:
            break
    return pd.DataFrame(env.episodes)


rng_policy = lambda env, obs: env.rng.uniform(-1, 1, size=(env.n, 2))
probe = DrivingEnv(4, seed=0)
random_stats = quick_run(probe, rng_policy)
print("random policy, four episodes:")
random_stats[["scenario", "reason", "distance", "avg_speed", "lane_rmse", "violations", "min_ttc"]].round(2)

# %%
fig, ax = plt.subplots(figsize=(10, 3.6))
colours = {"collision": "#d62728", "offroad": "#ff7f0e", "timeout": "#2ca02c"}
x = np.arange(len(random_stats))
ax.bar(x, random_stats["distance"], color=[colours[r] for r in random_stats["reason"]], alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels([f"ep {i}\n{r}" for i, r in enumerate(random_stats["reason"])], fontsize=8)
ax.set_ylabel("distance travelled, m")
ax.set_title("Random steering: every episode ends in a crash or an off-road exit")
fig.tight_layout()
fig.savefig("../reports/p3_random_episodes.png", dpi=120)
plt.show()

# %% [markdown]
# ## 2. Traditional control: IDM + Stanley + MOBIL
#
# The baseline is not a strawman. It is the standard stack from the autonomous-driving literature:
#
# * **Intelligent Driver Model** for the longitudinal loop — the same car-following law the traffic uses,
#   with a headway that is tuned below.
# * **Stanley** steering: heading correction plus a term proportional to the cross-track error, divided by
#   speed so that the same metre of offset produces a smaller wheel angle at 30 m/s than at 5 m/s.
# * **MOBIL-style lane choice**: once a second each lane is assigned a predicted free speed from the gap to
#   its leading vehicle, and the controller moves over only if the gain is material, the new leader does
#   not demand a hard brake, and nobody is alongside. A minimum time in lane stops it oscillating.
#
# A second, dumber baseline — constant 15 m/s in the starting lane, blind to traffic — is included on
# purpose. It is what a system looks like when the perception stack is finished but the planning stack is
# not: it holds a lane perfectly and drives into the first slower car.

# %%
def lane_context(env: DrivingEnv, lane: int):
    """Gap/speed of the closest vehicle ahead of and behind the ego in `lane`."""
    dx = env.tx - env.x[:, None]
    dy = np.abs(env.ty - env.y[:, None])
    in_lane = env.tact & (env.tlane == lane) & (dy < 2.2)
    ahead = np.where(in_lane & (dx > 0), dx, np.inf)
    behind = np.where(in_lane & (dx < 0), -dx, np.inf)
    ar = np.arange(env.n)
    ja = ahead.argmin(1)
    jb = behind.argmin(1)
    return ahead[ar, ja], env.tv[ar, ja], behind[ar, jb], env.tv[ar, jb]


def idm_accel(v, v0, gap, lead_v, t_head=1.4, a=1.2, b=2.5, s0=2.0):
    """Intelligent Driver Model acceleration, vectorised and safe against infinite gaps."""
    gap = np.where(np.isfinite(gap), np.maximum(gap, 0.5), 1e9)
    lead_v = np.where(np.isfinite(lead_v), lead_v, v)
    s_star = s0 + np.maximum(0.0, v * t_head + v * (v - lead_v) / (2 * np.sqrt(a * b)))
    return a * (1.0 - (v / np.maximum(v0, 1.0)) ** 4 - (s_star / gap) ** 2)


class IdmStanleyController:
    """Traditional stack: MOBIL lane choice, Stanley lateral control, IDM longitudinal control."""

    def __init__(self, t_head: float = 1.4, k_lat: float = 1.2, lane_change: bool = True,
                 lane_period: float = 1.0):
        self.t_head = t_head
        self.k_lat = k_lat
        self.lane_change = lane_change
        self.lane_period = lane_period
        self.target = None
        self.timer = None
        self.prev_id = None

    def _sync(self, env: DrivingEnv) -> None:
        if self.target is None or self.target.shape[0] != env.n:
            self.target = env.current_lane().copy()
            self.timer = np.zeros(env.n)
            self.prev_id = env.ep_id.copy()
            return
        changed = env.ep_id != self.prev_id
        if changed.any():
            self.target = np.where(changed, env.current_lane(), self.target)
            self.timer = np.where(changed, 0.0, self.timer)
            self.prev_id = env.ep_id.copy()

    def lane_values(self, env: DrivingEnv) -> np.ndarray:
        """Predicted cruising speed in each lane: the leader's speed, discounted by the gap."""
        values = []
        for lane in range(env.cfg.n_lanes):
            gap, lead_v, _, _ = lane_context(env, lane)
            gap = np.where(np.isfinite(gap), gap, 200.0)
            lead_v = np.where(np.isfinite(lead_v), lead_v, env.vlim)
            values.append(np.minimum(env.vlim, lead_v + 0.30 * np.maximum(gap - 15.0, 0.0)))
        return np.stack(values, 1)

    def act(self, env: DrivingEnv) -> np.ndarray:
        self._sync(env)
        self.timer += env.cfg.dt
        n, cfg = env.n, env.cfg
        ar = np.arange(n)

        if self.lane_change:
            values = self.lane_values(env)
            current = env.current_lane()
            settled = np.abs(env.y - env.centers[current]) < 0.30
            lanes = np.arange(cfg.n_lanes)[None, :]
            adjacent = np.abs(lanes - current[:, None]) <= 1        # one lane at a time
            allowed = np.where(adjacent & settled[:, None], values, -np.inf)
            best = allowed.argmax(1)
            best = np.where(np.isfinite(allowed[ar, best]), best, self.target)
            gain = values[ar, best] - values[ar, self.target]

            safe = np.ones(n, dtype=bool)
            bump = cfg.vehicle_len
            for lane in range(cfg.n_lanes):
                mask = best == lane
                if not mask.any():
                    continue
                ga, va, gb, vf = lane_context(env, lane)
                # MOBIL: before the move, neither the ego behind the new leader nor the new
                # follower behind the ego may need more than a comfortable deceleration
                a_self = idm_accel(env.v, env.vlim, ga - bump, va, t_head=self.t_head)
                a_follow = idm_accel(vf, env.vlim, gb - bump, env.v, t_head=1.2)
                need_a = np.maximum(14.0, 1.3 * env.v + 12.0)        # ~1.2 s of transit + braking
                ok = (ga > need_a) & (a_self > -2.0) & (a_follow > -2.5)
                safe &= ~mask | ok
            # blind spot: while the ego sweeps across the old and new lane it must not be
            # alongside anybody, or the boxes touch even though no gap was ever "entered"
            dx_all = env.tx - env.x[:, None]
            dy_all = np.abs(env.ty - env.y[:, None])
            near_side = np.where(env.tact & (dy_all < 4.0), np.abs(dx_all), np.inf).min(1)
            side_clear = near_side > 8.0
            switch = (gain > 3.0) & safe & side_clear & (self.timer >= self.lane_period)
            self.target = np.where(switch, best, self.target)
            self.timer = np.where(switch, 0.0, self.timer)

        y_ref = env.centers[self.target]
        delta = -env.psi + np.arctan(self.k_lat * (y_ref - env.y) / np.maximum(env.v, 3.0))
        steer = np.clip(delta / env.steer_limit(), -1.0, 1.0)

        # longitudinal: follow whatever is in the collision corridor, not only the target lane.
        # While the car straddles two lanes, both of them are real obstacles.
        dx = env.tx - env.x[:, None]
        dy = np.abs(env.ty - env.y[:, None])
        corridor = np.where(env.tact & (dy < cfg.vehicle_width) & (dx > 0), dx, np.inf)
        j = corridor.argmin(1)
        gap = corridor[ar, j]
        lead_v = np.where(np.isfinite(gap), env.tv[ar, j], np.inf)

        acc = idm_accel(env.v, env.vlim, gap, lead_v, t_head=self.t_head)
        pedal = env.action_from_accel(acc)
        return np.stack([steer, pedal], 1)


class ConstantSpeedController:
    """Blind lane-keeper: hold the lane, hold 15 m/s, ignore traffic completely."""

    def __init__(self, speed: float = 15.0):
        self.speed = speed
        self.target = None
        self.prev_id = None

    def _sync(self, env: DrivingEnv) -> None:
        if self.target is None or self.target.shape[0] != env.n:
            self.target = env.current_lane().copy()
            self.prev_id = env.ep_id.copy()
        else:
            changed = env.ep_id != self.prev_id
            self.target = np.where(changed, env.current_lane(), self.target)
            self.prev_id = env.ep_id.copy()

    def act(self, env: DrivingEnv) -> np.ndarray:
        self._sync(env)
        y_ref = env.centers[self.target]
        delta = -env.psi + np.arctan(1.2 * (y_ref - env.y) / np.maximum(env.v, 3.0))
        steer = np.clip(delta / env.steer_limit(), -1.0, 1.0)
        pedal = env.action_from_accel(2.0 * (self.speed - env.v))
        return np.stack([steer, pedal], 1)

# %% [markdown]
# ### The evaluation harness
#
# Every number in the rest of the notebook comes from this one function, so the comparison is like for
# like: same seeds, same traffic, same reward, same metrics. `n` episodes run in parallel; the first
# episode of each parallel lane is kept and the rest discarded, so no episode is counted twice.

# %%
def evaluate(env: DrivingEnv, policy, scenario: Scenario, n_episodes: int | None = None,
             seed: int | None = 0) -> pd.DataFrame:
    n = n_episodes or env.n
    if seed is not None:
        env.rng = np.random.default_rng(seed)
    obs = env.reset([scenario] * env.n)
    env.episodes = []
    seen = np.zeros(env.n, dtype=bool)
    for _ in range(env.cfg.max_steps + 2):
        act = np.asarray(policy(env, obs), dtype=float)
        obs, _, _, info = env.step(np.where(seen[:, None], 0.0, act))
        for rec in info.get("episodes", []):
            if not seen[rec["env_idx"]]:
                seen[rec["env_idx"]] = True
        if seen.all():
            break
    first: dict[int, dict] = {}
    for rec in env.episodes:
        first.setdefault(rec["env_idx"], rec)
    df = pd.DataFrame([first[i] for i in sorted(first)])
    df["scenario"] = scenario.label()
    df["density"] = scenario.density
    df["mu"] = scenario.mu
    return df.head(n)


def evaluate_seeds(env: DrivingEnv, policy, scenario: Scenario, seeds=(11, 12, 13)) -> pd.DataFrame:
    """Pool several independent traffic draws.

    Forty episodes from one seed turned out not to be enough: the same policy scored 7.5 % and 47.5 %
    collisions at almost the same density, because the traffic pattern it meets matters more than the
    binomial noise suggests. Three seeds — 120 episodes per cell — are pooled from here on.
    """
    return pd.concat([evaluate(env, policy, scenario, seed=s) for s in seeds], ignore_index=True)


def metrics(df: pd.DataFrame) -> pd.Series:
    """Aggregate episode records into the six numbers the mission asks for."""
    return pd.Series(
        {
            "collision rate": df["crashed"].mean(),
            "off-road rate": df["offroad"].mean(),
            "finished": df["timeout"].mean(),
            "violations / km": df["viol_per_km"].mean(),
            "avg speed, m/s": df["avg_speed"].mean(),
            "efficiency": df["efficiency"].mean(),
            "lane RMSE, m": df["lane_rmse"].mean(),
            "worst lane offset, m": df["lane_max"].mean(),
            "lane changes": df["lane_changes"].mean(),
            "hard brakes": df["hard_brakes"].mean(),
            "TTC p10, s": df["min_ttc"].clip(upper=10.0).quantile(0.10),
            "TTC median, s": df["min_ttc"].clip(upper=10.0).median(),
            "distance, m": df["distance"].mean(),
        }
    )


def scene(ax, env: DrivingEnv, e: int = 0, ahead: float = 70.0, behind: float = 25.0):
    """Draw the road, the ego and the traffic around environment `e`."""
    cfg = env.cfg
    half = cfg.n_lanes * cfg.lane_width / 2
    ax.set_facecolor("#3b3b3b")
    for lane in range(cfg.n_lanes + 1):
        y = -half + lane * cfg.lane_width
        ax.axhline(y, color="white" if lane in (0, cfg.n_lanes) else "#c8c8c8",
                   lw=1.4 if lane in (0, cfg.n_lanes) else 0.7, ls="-" if lane in (0, cfg.n_lanes) else "--")
    mask = env.tact[e]
    for j in np.flatnonzero(mask):
        ax.add_patch(Rectangle((env.tx[e, j] - cfg.vehicle_len / 2, env.ty[e, j] - cfg.vehicle_width / 2),
                               cfg.vehicle_len, cfg.vehicle_width, color="#9ecae1", ec="#08519c", lw=0.6))
    ax.add_patch(Rectangle((env.x[e] - cfg.vehicle_len / 2, env.y[e] - cfg.vehicle_width / 2),
                           cfg.vehicle_len, cfg.vehicle_width, color="#e6550d", ec="black", lw=0.8))
    ax.set_xlim(env.x[e] - behind, env.x[e] + ahead)
    ax.set_ylim(-half - 1.5, half + 1.5)
    ax.set_yticks(np.arange(-cfg.n_lanes, cfg.n_lanes + 1) * cfg.lane_width / 2 * 2 / 2)
    ax.set_xticks([])
    ax.set_title(f"t = {env.steps[e] * cfg.dt:4.1f} s   v = {env.v[e]:4.1f} m/s", fontsize=9)


# %% [markdown]
# ### Tuning the baseline before comparing against it
#
# A comparison against an untuned controller measures the tuning, not the method. Two parameters matter:
# the IDM headway (how close it dares to follow) and the Stanley gain (how aggressively it corrects the
# lane offset). Twenty-five episodes per cell at medium density:

# %%
TUNE_SCEN = Scenario(density=18.0, mu=0.9, speed_limit=27.0)
tune_env = DrivingEnv(25, seed=7, cfg=DEFAULT_CFG)

rows = []
for t_head in (1.0, 1.4, 1.8):
    for k_lat in (0.8, 1.2, 1.8):
        ctrl = IdmStanleyController(t_head=t_head, k_lat=k_lat)
        df = evaluate(tune_env, lambda e, o, c=ctrl: c.act(e), TUNE_SCEN)
        m = metrics(df)
        rows.append({"t_head": t_head, "k_lat": k_lat,
                     "collisions": m["collision rate"], "viol/km": m["violations / km"],
                     "speed": m["avg speed, m/s"], "efficiency": m["efficiency"],
                     "lane RMSE": m["lane RMSE, m"]})
tuning = pd.DataFrame(rows).sort_values(
    ["collisions", "viol/km", "efficiency"], ascending=[True, True, False]
).reset_index(drop=True)
print("baseline grid (25 episodes per cell):")
tuning.round(3)

# %%
BEST = tuning.iloc[0]
print(f"chosen: headway {BEST.t_head:.1f} s, Stanley gain {BEST.k_lat:.1f}")
baseline = IdmStanleyController(t_head=float(BEST.t_head), k_lat=float(BEST.k_lat), lane_change=True)
blind = ConstantSpeedController(speed=15.0)

# %% [markdown]
# ### What the baseline looks like on the road
#
# Four moments from one episode at 24 veh/km/lane: the ego (orange) working through denser traffic
# (blue), followed by its speed trace. The sawtooth in the trace is the gap-closing / lane-change cycle.

# %%
demo_env = DrivingEnv(1, seed=21)
demo_obs = demo_env.reset([Scenario(density=24.0)])
demo_ctrl = IdmStanleyController(t_head=float(BEST.t_head), k_lat=float(BEST.k_lat))
traj = {"t": [], "v": [], "lane": []}
shots = []
for t in range(350):
    demo_obs, _, done, _ = demo_env.step(demo_ctrl.act(demo_env))
    traj["t"].append(demo_env.steps[0] * demo_env.cfg.dt)
    traj["v"].append(demo_env.v[0])
    if t in (20, 90, 170, 250):
        shots.append((demo_env.x[0], demo_env.y[0], demo_env.tx[0].copy(), demo_env.ty[0].copy(),
                      demo_env.tact[0].copy(), demo_env.steps[0], demo_env.v[0]))
    if done[0]:
        break

fig, axes = plt.subplots(2, 2, figsize=(11, 5.6))
cfg = demo_env.cfg
half = cfg.n_lanes * cfg.lane_width / 2
for ax, (ex, ey, tx, ty, tact, st, v) in zip(axes.ravel(), shots):
    ax.set_facecolor("#3b3b3b")
    for lane in range(cfg.n_lanes + 1):
        yy = -half + lane * cfg.lane_width
        ax.axhline(yy, color="white" if lane in (0, cfg.n_lanes) else "#9a9a9a",
                   lw=1.2 if lane in (0, cfg.n_lanes) else 0.6,
                   ls="-" if lane in (0, cfg.n_lanes) else "--")
    for j in np.flatnonzero(tact):
        ax.add_patch(Rectangle((tx[j] - 2.25, ty[j] - 0.95), 4.5, 1.9, color="#9ecae1", ec="#08519c", lw=0.5))
    ax.add_patch(Rectangle((ex - 2.25, ey - 0.95), 4.5, 1.9, color="#e6550d", ec="black", lw=0.7))
    ax.set_xlim(ex - 25, ex + 85)
    ax.set_ylim(-half - 1.2, half + 1.2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"t = {st * 0.1:4.1f} s, v = {v:4.1f} m/s", fontsize=9)
fig.suptitle("IDM + Stanley at 24 veh/km/lane: ego in orange", fontsize=10)
fig.tight_layout()
fig.savefig("../reports/p3_baseline_scenes.png", dpi=120)
plt.show()

fig, ax = plt.subplots(figsize=(9, 3.0))
ax.plot(traj["t"], traj["v"], color="#1f77b4", lw=1.2)
ax.axhline(27, color="grey", ls="--", lw=1, label="speed limit")
ax.set_xlabel("time, s"); ax.set_ylabel("speed, m/s")
ax.set_title("Baseline speed trace: accelerate, close the gap, change lane, repeat")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig("../reports/p3_baseline_speed.png", dpi=120)
plt.show()

# %% [markdown]
# ## 3. The learning agent: PPO
#
# PPO rather than SAC because the action is two bounded continuous values and the reward is dense and
# well-shaped: PPO's clipped surrogate is the least fussy way to get a stable policy here, and it needs no
# replay buffer, which matters when the environment state lives in a 16-lane vectorised simulator.
#
# | Hyperparameter | Value | Why |
# |---|---|---|
# | parallel environments | 16 | decorrelates the rollout, ~8 k environment steps/s on this laptop CPU |
# | rollout per update | 256 steps × 16 | 4 096 transitions per update |
# | discount / GAE λ | 0.99 / 0.95 | ~10 s horizon, which is about one gap-closing manoeuvre |
# | clip | 0.2 | the paper value |
# | epochs / minibatch | 4 / 512 | |
# | entropy bonus | 0.002 | keeps the steering from collapsing early |
# | learning rate | 3e-4, Adam, gradient clip 0.5 | |
# | policy | Gaussian, tanh-squashed, state-independent σ, initial σ = 0.22 | |
# | iterations | 250 | 1.02 M environment steps, ~2 minutes | |
# | curriculum | density 5 → 6–34 veh/km/lane, dry → dry/wet/ice | |
#
# Two implementation details that are easy to get wrong:
#
# 1. **Tanh squashing needs the log-Jacobian.** Sampling `z ~ N(μ, σ)` and returning `a = tanh(z)` changes
#    the density by `log(1 − tanh²z)`; without that term the ratio in the clipped objective is wrong and the
#    policy quietly drifts toward saturation.
# 2. **Truncation is not termination.** When the 35 s limit fires, the value target must bootstrap from
#    `V(final_obs)`, otherwise the agent learns that surviving to the end of the episode is worthless —
#    which, given that the reward is positive per second, teaches it to crash early.

# %%
class RunningNorm:
    """Running mean/std for observations; parallel-Welford update, clipped at ±5."""

    def __init__(self, dim: int, clip: float = 5.0):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4
        self.clip = clip

    def update(self, x: np.ndarray) -> None:
        bm, bv, bc = x.mean(0), x.var(0), len(x)
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip).astype(np.float32)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 2, hidden: int = 128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.value = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.5))
        for layer in (self.mu, self.value):
            nn.init.orthogonal_(layer.weight, gain=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, obs):
        h = self.body(obs)
        return self.mu(h), self.value(h).squeeze(-1), self.log_std.exp()

    def sample(self, obs):
        mu, value, std = self(obs)
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        a = torch.tanh(z)
        logp = (dist.log_prob(z) - torch.log(1.0 - a.pow(2) + 1e-6)).sum(-1)
        return a, logp, value

    def deterministic(self, obs):
        mu, _, _ = self(obs)
        return torch.tanh(mu)

    def logp_entropy(self, obs, act):
        mu, value, std = self(obs)
        dist = torch.distributions.Normal(mu, std)
        a = act.clamp(-0.999, 0.999)
        z = torch.atanh(a)
        logp = (dist.log_prob(z) - torch.log(1.0 - a.pow(2) + 1e-6)).sum(-1)
        return logp, dist.entropy().sum(-1), value


class PPO:
    def __init__(self, obs_dim: int, lr: float = 3e-4, seed: int = 0):
        torch.manual_seed(seed)
        self.net = ActorCritic(obs_dim)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.norm = RunningNorm(obs_dim)

    def act_np(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        x = torch.from_numpy(self.norm(np.asarray(obs, dtype=np.float64)))
        with torch.no_grad():
            a = self.net.deterministic(x) if deterministic else self.net.sample(x)[0]
        return a.numpy()

    def policy(self):
        return lambda env, obs: self.act_np(obs)


def train_ppo(env: DrivingEnv, agent: PPO, iters: int = 250, rollout: int = 256, gamma: float = 0.99,
              lam: float = 0.95, epochs: int = 4, mb_size: int = 512, clip: float = 0.2,
              ent_coef: float = 0.002, vf_coef: float = 0.5, max_grad: float = 0.5,
              eval_fn=None, eval_every: int = 10, on_iter=None, verbose: bool = True):
    """PPO with GAE and correct handling of time-limit truncation."""
    n, D = env.n, env.obs_dim
    obs = env.reset()
    ep_ret = np.zeros(n)
    hist: list[dict] = []
    t0 = time.time()

    for it in range(1, iters + 1):
        if on_iter is not None:
            on_iter(it, iters, env)
        O = np.zeros((rollout, n, D), np.float32)
        A = np.zeros((rollout, n, 2), np.float32)
        LP = np.zeros((rollout, n), np.float32)
        R = np.zeros((rollout, n), np.float32)
        V = np.zeros((rollout, n), np.float32)
        DN = np.zeros((rollout, n), np.float32)
        BC = np.zeros((rollout, n), np.float32)

        finished, crashes = 0, 0
        for t in range(rollout):
            agent.norm.update(obs)
            x = agent.norm(obs)
            with torch.no_grad():
                a, logp, v = agent.net.sample(torch.from_numpy(x))
            obs2, rew, done, info = env.step(a.numpy())

            boot = np.zeros(n, np.float32)
            trunc = info["truncated"] & done
            if trunc.any():
                fx = torch.from_numpy(agent.norm(info["final_obs"][trunc]))
                with torch.no_grad():
                    boot[trunc] = agent.net(fx)[1].numpy()

            O[t], A[t], LP[t], R[t], V[t], DN[t], BC[t] = x, a.numpy(), logp.numpy(), rew, v.numpy(), done, boot
            obs = obs2
            ep_ret += rew
            if done.any():
                finished += int(done.sum())
                ep_ret[done] = 0.0
            for rec in info.get("episodes", []):
                crashes += rec["crashed"]

        with torch.no_grad():
            last_v = agent.net(torch.from_numpy(agent.norm(obs)))[1].numpy()
        adv = np.zeros_like(R)
        gae = np.zeros(n, np.float32)
        for t in reversed(range(rollout)):
            next_v = last_v if t == rollout - 1 else V[t + 1]
            nonterm = 1.0 - DN[t]
            delta = R[t] + gamma * (nonterm * next_v + BC[t]) - V[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
        ret = adv + V

        flat_obs = torch.from_numpy(O.reshape(-1, D))
        flat_act = torch.from_numpy(A.reshape(-1, 2))
        flat_old = torch.from_numpy(LP.reshape(-1))
        flat_adv = torch.from_numpy(adv.reshape(-1))
        flat_ret = torch.from_numpy(ret.reshape(-1))
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        N = flat_obs.shape[0]
        stats = []
        for _ in range(epochs):
            perm = torch.randperm(N)
            for start in range(0, N, mb_size):
                idx = perm[start:start + mb_size]
                logp, ent, value = agent.net.logp_entropy(flat_obs[idx], flat_act[idx])
                ratio = torch.exp(logp - flat_old[idx])
                surr = torch.max(-flat_adv[idx] * ratio,
                                 -flat_adv[idx] * ratio.clamp(1.0 - clip, 1.0 + clip)).mean()
                v_loss = (value - flat_ret[idx]).pow(2).mean()
                loss = surr + vf_coef * v_loss - ent_coef * ent.mean()
                agent.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.net.parameters(), max_grad)
                agent.opt.step()
                with torch.no_grad():
                    kl = (flat_old[idx] - logp).mean().item()
                stats.append((float(loss.detach()), float(surr.detach()), float(v_loss.detach()),
                              float(ent.mean().detach()), kl, float(ratio.mean().detach())))

        rec = {
            "iter": it,
            "loss": np.mean([s[0] for s in stats]),
            "policy_loss": np.mean([s[1] for s in stats]),
            "value_loss": np.mean([s[2] for s in stats]),
            "entropy": np.mean([s[3] for s in stats]),
            "kl": np.mean([s[4] for s in stats]),
            "ratio": np.mean([s[5] for s in stats]),
            "episodes": finished,
            "crash_rate": crashes / max(finished, 1),
            "std": float(agent.net.log_std.exp().mean()),
            "time_s": time.time() - t0,
        }
        if eval_fn is not None and (it % eval_every == 0 or it == 1):
            rec.update(eval_fn(agent, it))
        hist.append(rec)
        if verbose and (it % 10 == 0 or it == 1):
            msg = f"it {it:3d} | kl {rec['kl']:+.4f} | ent {rec['entropy']:.3f} | vloss {rec['value_loss']:7.2f}"
            if "eval_return" in rec:
                msg += f" | eval return {rec['eval_return']:7.1f} | eval coll {rec['eval_collision']:.2f}"
                msg += f" | eval speed {rec['eval_speed']:5.2f}"
            print(msg + f" | {rec['time_s']:5.0f}s")
    return hist

# %% [markdown]
# ### Training
#
# The environment samples a scenario at every reset: density uniform in 6–30 veh/km/lane and friction from
# {0.90 dry, 0.60 wet, 0.32 ice}. Density is *not* a discrete switch — training on a range and evaluating on
# points inside it is the honest version of "adapts to different traffic conditions". Friction is sampled
# so the agent has to notice `mu` in its observation and slow down when the road is slippery.

# %%
class Curriculum:
    """Density and friction are widened as the agent learns.

    Flat randomisation of density from 6 to 30 from iteration one is where my first two training runs
    died: with a wide action distribution the policy spends every episode recovering from its own noise,
    and the only reliably good action it can find is braking. Widening the task while the policy is still
    learning keeps early episodes informative.
    """

    def __init__(self) -> None:
        self.progress = 0.0

    def set(self, fraction: float) -> None:
        self.progress = float(np.clip(fraction, 0.0, 1.0))

    def __call__(self, rng: np.random.Generator) -> Scenario:
        lo = 5.0 + 1.0 * min(self.progress * 2.0, 1.0)
        hi = 12.0 + 22.0 * min(self.progress * 2.0, 1.0)
        if self.progress < 0.3:
            grips = [0.90]
        elif self.progress < 0.6:
            grips = [0.90, 0.60]
        else:
            grips = [0.90, 0.60, 0.32]
        return Scenario(density=float(rng.uniform(lo, hi)),
                        mu=float(rng.choice(grips)),
                        speed_limit=27.0)


curriculum = Curriculum()
train_env = DrivingEnv(16, seed=SEED, sampler=curriculum)
eval_env = DrivingEnv(16, seed=999)

EVAL_SCENARIOS = [
    Scenario(density=8.0, mu=0.90, speed_limit=27.0),
    Scenario(density=18.0, mu=0.90, speed_limit=27.0),
    Scenario(density=30.0, mu=0.90, speed_limit=27.0),
]

def make_evaluator(env: DrivingEnv, scenarios, episodes: int = 16):
    def fn(agent: PPO, it: int) -> dict:
        out, returns, colls, speeds = {}, [], [], []
        for sc in scenarios:
            df = evaluate(env, agent.policy(), sc, seed=1234)
            m = metrics(df)
            returns.append(df["episode_return"].mean())
            colls.append(m["collision rate"])
            speeds.append(m["avg speed, m/s"])
            out[f"eval_{sc.density:.0f}"] = m["efficiency"]
        out["eval_return"] = float(np.mean(returns))
        out["eval_collision"] = float(np.mean(colls))
        out["eval_speed"] = float(np.mean(speeds))
        return out
    return fn


# %% [markdown]
# ### The run
#
# The policy below was trained once — 250 iterations, 1.02 M environment steps, 81 s on one laptop CPU.
# The weights and the training curve are shipped next to this notebook, and the cell loads them by
# default so that opening the notebook costs about twenty seconds of evaluation and no training at all.
# Set `TRAIN_FROM_SCRATCH = True` to reproduce the run; everything downstream is unchanged either way.

# %%
TRAIN_FROM_SCRATCH = False   # True: retrain (250 iterations, ~80 s); False: load ../models/ppo_av.pt

agent = PPO(train_env.obs_dim, seed=SEED)
print(f"observation dim {train_env.obs_dim}, parameters {sum(p.numel() for p in agent.net.parameters()):,}")


def advance_curriculum(it, iters, env):
    curriculum.set(it / iters)


if TRAIN_FROM_SCRATCH:
    t0 = time.time()
    history = train_ppo(train_env, agent, iters=250, eval_fn=make_evaluator(eval_env, EVAL_SCENARIOS),
                        eval_every=10, on_iter=advance_curriculum)
    print(f"\ntrained {len(history)} iterations "
          f"({len(history) * 256 * train_env.n / 1000:.0f} k environment steps) in {time.time() - t0:.0f}s")
    pd.DataFrame(history).to_csv("../data/p3_training_history.csv", index=False)
    torch.save(agent.net.state_dict(), "../models/ppo_av.pt")
    np.savez("../models/ppo_av_norm.npz", mean=agent.norm.mean, var=agent.norm.var)
else:
    agent.net.load_state_dict(torch.load("../models/ppo_av.pt", map_location="cpu"))
    stats = np.load("../models/ppo_av_norm.npz")
    agent.norm.mean, agent.norm.var = stats["mean"], stats["var"]
    history = pd.read_csv("../data/p3_training_history.csv").to_dict("records")
    print(f"loaded ../models/ppo_av.pt ({os.path.getsize('../models/ppo_av.pt') / 1024:.0f} kB) "
          f"and {len(history)} iterations of training history")

# %%
h = pd.DataFrame(history)
fig, axes = plt.subplots(2, 2, figsize=(11, 6))

ev = h.dropna(subset=["eval_return"])
axes[0, 0].plot(ev["iter"], ev["eval_return"], marker="o", ms=3, color="#1f77b4")
axes[0, 0].set_xlabel("iteration"); axes[0, 0].set_ylabel("mean episode return")
axes[0, 0].set_title("Evaluation return (deterministic policy, mean of 3 densities)")

axes[0, 1].plot(ev["iter"], ev["eval_collision"], marker="o", ms=3, color="#d62728", label="collision rate")
ax2 = axes[0, 1].twinx()
ax2.plot(ev["iter"], ev["eval_speed"], marker="s", ms=3, color="#2ca02c", label="avg speed")
ax2.set_ylabel("avg speed, m/s", color="#2ca02c")
ax2.grid(False)
axes[0, 1].set_xlabel("iteration"); axes[0, 1].set_ylabel("collision rate", color="#d62728")
axes[0, 1].set_title("Safety and speed during training")

axes[1, 0].plot(h["iter"], h["entropy"], color="#9467bd", label="policy entropy")
axes[1, 0].plot(h["iter"], h["std"], color="#8c564b", label="mean policy sigma")
axes[1, 0].set_xlabel("iteration"); axes[1, 0].set_title("Exploration collapse"); axes[1, 0].legend()

axes[1, 1].plot(h["iter"], h["value_loss"], color="#ff7f0e", label="value loss")
axes[1, 1].set_yscale("log")
ax3 = axes[1, 1].twinx()
ax3.plot(h["iter"], h["kl"], color="#17becf", lw=0.9, alpha=0.8, label="KL")
ax3.set_ylabel("mean KL", color="#17becf"); ax3.grid(False)
axes[1, 1].set_xlabel("iteration"); axes[1, 1].set_title("Critic fit and policy step size")
fig.tight_layout()
fig.savefig("../reports/p3_training_curves.png", dpi=120)
plt.show()

# %% [markdown]
# ## 4. Evaluation: does it drive?
#
# Five metrics, each answering a different question:
#
# | Metric | What it measures | Where it comes from |
# |---|---|---|
# | collision rate | safety, hard failures | episode terminated by contact |
# | TTC violations per km | safety, soft failures | steps with time-to-collision < 1.5 s |
# | average speed / efficiency (÷ speed limit) | usefulness | distance ÷ time |
# | lane RMSE | lane keeping | lateral offset from the lane centre, every step |
# | lane changes, hard brakes | comfort, and whether the policy is decisive or twitchy | counts per episode |
#
# A policy that never moves scores perfectly on collisions and lane keeping. That is why speed and
# efficiency are in the table next to the safety numbers, and why no single number is presented alone.
#
# **How many episodes are enough.** My first version used 40 episodes per cell, one seed. That was not
# enough: the same policy scored 7.5 % collisions at 18 veh/km/lane on one traffic draw and 47.5 % on
# another, which is far more than binomial noise explains. Traffic patterns — not just episode count —
# dominate the variance, so every cell below pools three independent draws, 120 episodes, and the spread is
# printed in the first cell so the reader can see how large it was.

# %%
N_EVAL = 40
eval_scenarios = [
    Scenario(density=8.0, mu=0.90, speed_limit=27.0),
    Scenario(density=18.0, mu=0.90, speed_limit=27.0),
    Scenario(density=30.0, mu=0.90, speed_limit=27.0),
]

POLICIES = {
    "PPO": agent.policy(),
    "IDM + Stanley": lambda e, o, c=baseline: c.act(e),
    "constant 15 m/s": lambda e, o, c=blind: c.act(e),
}


def compare(policies: dict, scenarios, n_ep: int = N_EVAL, seed: int = 11) -> pd.DataFrame:
    env = DrivingEnv(n_ep, seed=seed)
    rows = []
    for name, pol in policies.items():
        for sc in scenarios:
            m = metrics(evaluate_seeds(env, pol, sc)).to_dict()
            m["policy"] = name
            m["scenario"] = sc.label()
            m["density"] = sc.density
            rows.append(m)
    return pd.DataFrame(rows)


seed_rows = []
for seed in (11, 12, 13, 14):
    df = evaluate(DrivingEnv(N_EVAL, seed=seed), agent.policy(), Scenario(density=18.0), seed=seed)
    seed_rows.append({"seed": seed, "episodes": len(df),
                      "collision rate": df["crashed"].mean(),
                      "efficiency": df["efficiency"].mean(),
                      "lane RMSE, m": df["lane_rmse"].mean()})
seed_spread = pd.DataFrame(seed_rows)
print("the same policy, 40 episodes per seed, 18 veh/km/lane:")
print(seed_spread.round(3).to_string(index=False))

results = compare(POLICIES, eval_scenarios)
results.to_csv("../data/p3_results_dry.csv", index=False)
view = results.pivot(index="scenario", columns="policy",
                     values=["collision rate", "efficiency", "lane RMSE, m", "violations / km"])
view.round(3)

# %%
fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.4))
panels = [("collision rate", "collision rate", 100.0), ("efficiency", "efficiency × 100", 100.0),
          ("lane RMSE, m", "lane keeping error, m", 1.0), ("violations / km", "TTC violations per km", 1.0)]
density_levels = sorted(results["density"].unique())
width = 0.26
for ax, (col, title, scale) in zip(axes.ravel(), panels):
    for k, name in enumerate(POLICIES):
        vals = [results[(results.policy == name) & (results.density == d)][col].iloc[0] * scale
                for d in density_levels]
        ax.bar(np.arange(len(density_levels)) + (k - 1) * width, vals, width, label=name)
    ax.set_xticks(np.arange(len(density_levels)))
    ax.set_xticklabels([f"{d:.0f} veh/km/lane" for d in density_levels], fontsize=8)
    ax.set_title(title)
    ax.set_yscale("symlog", linthresh=0.01)
axes[0, 0].legend(fontsize=8)
fig.suptitle("Dry road: PPO against the two controllers (40 episodes per bar)", fontsize=11)
fig.tight_layout()
fig.savefig("../reports/p3_compare_dry.png", dpi=120)
plt.show()

# %% [markdown]
# ### What the learned policy does on the road
#
# Four moments from a 30 veh/km/lane episode with the deterministic PPO policy. Compare the lane position
# with the baseline panels above: the RL car sits closer to the lane centre between manoeuvres, and it
# leaves bigger gaps.

# %%
rl_env = DrivingEnv(1, seed=33)
rl_obs = rl_env.reset([Scenario(density=30.0, mu=0.90)])
rl_shots = []
for t in range(350):
    rl_obs, _, done, _ = rl_env.step(agent.act_np(rl_obs))
    if t in (15, 100, 200, 300):
        rl_shots.append((rl_env.x[0], rl_env.y[0], rl_env.tx[0].copy(), rl_env.ty[0].copy(),
                         rl_env.tact[0].copy(), rl_env.steps[0], rl_env.v[0]))
    if done[0]:
        break

fig, axes = plt.subplots(2, 2, figsize=(11, 5.6))
rl_cfg = rl_env.cfg
rl_half = rl_cfg.n_lanes * rl_cfg.lane_width / 2
for ax, (ex, ey, tx, ty, tact, st, v) in zip(axes.ravel(), rl_shots):
    ax.set_facecolor("#3b3b3b")
    for lane in range(rl_cfg.n_lanes + 1):
        yy = -rl_half + lane * rl_cfg.lane_width
        ax.axhline(yy, color="white" if lane in (0, rl_cfg.n_lanes) else "#9a9a9a",
                   lw=1.2 if lane in (0, rl_cfg.n_lanes) else 0.6,
                   ls="-" if lane in (0, rl_cfg.n_lanes) else "--")
    for j in np.flatnonzero(tact):
        ax.add_patch(Rectangle((tx[j] - 2.25, ty[j] - 0.95), 4.5, 1.9, color="#9ecae1", ec="#08519c", lw=0.5))
    ax.add_patch(Rectangle((ex - 2.25, ey - 0.95), 4.5, 1.9, color="#e6550d", ec="black", lw=0.7))
    ax.set_xlim(ex - 25, ex + 85); ax.set_ylim(-rl_half - 1.2, rl_half + 1.2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"t = {st * 0.1:4.1f} s, v = {v:4.1f} m/s", fontsize=9)
if len(rl_shots) < 4:
    for ax in axes.ravel()[len(rl_shots):]:
        ax.axis("off")
fig.suptitle("PPO at 30 veh/km/lane", fontsize=10)
fig.tight_layout()
fig.savefig("../reports/p3_rl_scenes.png", dpi=120)
plt.show()

# %% [markdown]
# ## 5. What changes when the world changes?
#
# Three experiments, each isolating one axis of the mission:
#
# 1. **Traffic density** swept from 4 to 36 veh/km/lane with everything else fixed.
# 2. **Road conditions** — dry, wet, ice — at 18 veh/km/lane. The agent was trained on all three, the
#    traditional stack was not tuned for any of them.
# 3. **Reward design** — three additional policies trained with deliberately damaged rewards, to see
#    whether the main agent is driving or optimising my arithmetic.

# %%
density_grid = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0]
sweep_env = DrivingEnv(N_EVAL, seed=17)
rows = []
for d in density_grid:
    sc = Scenario(density=d, mu=0.90, speed_limit=27.0)
    for name, pol in POLICIES.items():
        m = metrics(evaluate_seeds(sweep_env, pol, sc, seeds=(17, 18, 19))).to_dict()
        m["policy"] = name; m["density"] = d
        rows.append(m)
sweep = pd.DataFrame(rows)
sweep.to_csv("../data/p3_density_sweep.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
for col, title, ax in [("collision rate", "safety", axes[0]),
                       ("efficiency", "efficiency", axes[1]),
                       ("violations / km", "soft violations", axes[2])]:
    for name in POLICIES:
        sub = sweep[sweep.policy == name]
        ax.plot(sub["density"], sub[col], marker="o", ms=4, label=name)
    ax.set_xlabel("density, veh/km/lane")
    ax.set_title(title)
    ax.set_yscale("symlog", linthresh=0.01)
axes[1].legend(fontsize=8)
fig.suptitle("Sensitivity to traffic density (dry road)", fontsize=11)
fig.tight_layout()
fig.savefig("../reports/p3_density_sweep.png", dpi=120)
plt.show()

# %% [markdown]
# ### Road conditions
#
# Friction caps both braking and steering, and the traditional controller's gains were tuned on dry
# asphalt. The RL agent saw all three surfaces during training, but only for a third of the curriculum.

# %%
grip_levels = [(0.90, "dry"), (0.65, "wet"), (0.35, "ice")]
grip_env = DrivingEnv(N_EVAL, seed=19)
rows = []
for mu, label in grip_levels:
    sc = Scenario(density=18.0, mu=mu, speed_limit=27.0)
    for name, pol in POLICIES.items():
        m = metrics(evaluate_seeds(grip_env, pol, sc, seeds=(19, 20, 21))).to_dict()
        m["policy"] = name; m["grip"] = label; m["mu"] = mu
        rows.append(m)
grip = pd.DataFrame(rows)
grip.to_csv("../data/p3_grip_sweep.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
for ax, col, title in [(axes[0], "collision rate", "collision rate"),
                       (axes[1], "efficiency", "efficiency"),
                       (axes[2], "lane RMSE, m", "lane keeping error, m")]:
    for k, name in enumerate(POLICIES):
        vals = [grip[(grip.policy == name) & (grip.grip == g)][col].iloc[0] for _, g in grip_levels]
        ax.bar(np.arange(3) + (k - 1) * width, vals, width, label=name)
    ax.set_xticks(np.arange(3)); ax.set_xticklabels([g for _, g in grip_levels])
    ax.set_title(title)
axes[1].legend(fontsize=8)
fig.suptitle("18 veh/km/lane: dry asphalt, wet asphalt, ice", fontsize=11)
fig.tight_layout()
fig.savefig("../reports/p3_grip_sweep.png", dpi=120)
plt.show()

# %% [markdown]
# ### Reward design
#
# Three extra policies, trained exactly like the first one (same seed, same curriculum, 80 iterations
# instead of 250) but with a different objective:
#
# * **speed only** — no lane-keeping or heading penalty at all: progress, overspeed, comfort and crashes.
# * **no comfort** — no acceleration or jerk penalty: everything else identical.
# * **no TTC shaping** — the −1.0 time-to-collision term removed, so safety is only the terminal crash
#   penalty.
#
# If the main policy were just an artefact of the weights, these would look identical. They do not.
#
# The three extra policies were trained once, outside the default notebook run (18 s each), and their
# metrics are cached in `data/p3_reward_ablation.csv`; `RUN_ABLATIONS = True` rebuilds that table from
# scratch.

# %%
ABLATIONS = {
    "full reward": DEFAULT_REWARD,
    "speed only": replace(DEFAULT_REWARD, lane=0.0, heading=0.0),
    "no comfort": replace(DEFAULT_REWARD, comfort=0.0, smooth=0.0),
    "no TTC shaping": replace(DEFAULT_REWARD, ttc=0.0),
}

RUN_ABLATIONS = False   # True: retrain the three damaged-reward policies (3 x 80 iterations, ~1 min)

if RUN_ABLATIONS:
    ablation_agents = {}
    for name, rw in ABLATIONS.items():
        if name == "full reward":
            ablation_agents[name] = agent
            continue
        cur = Curriculum()
        ab_train = DrivingEnv(16, seed=SEED, reward=rw, sampler=cur)
        ab_agent = PPO(ab_train.obs_dim, seed=SEED)
        print(f"training '{name}' ...", end=" ", flush=True)
        t1 = time.time()
        train_ppo(ab_train, ab_agent, iters=80, verbose=False,
                  on_iter=lambda it, itn, e, c=cur: c.set(it / itn))
        print(f"{time.time() - t1:.0f}s")
        ablation_agents[name] = ab_agent

    ab_env = DrivingEnv(N_EVAL, seed=23)
    rows = []
    for name, ag in ablation_agents.items():
        for sc in [Scenario(density=18.0, mu=0.90), Scenario(density=30.0, mu=0.90)]:
            m = metrics(evaluate(ab_env, ag.policy(), sc, seed=23)).to_dict()
            m["policy"] = name
            m["density"] = sc.density
            rows.append(m)
    ablation = pd.DataFrame(rows)
    ablation.to_csv("../data/p3_reward_ablation.csv", index=False)
else:
    ablation = pd.read_csv("../data/p3_reward_ablation.csv")
    print("loaded ../data/p3_reward_ablation.csv (four policies, 18 and 30 veh/km/lane)")

# %%
ablation.pivot(index="policy", columns="density",
               values=["collision rate", "efficiency", "lane RMSE, m", "hard brakes"]).round(3)

# %%
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, col, title in [(axes[0], "collision rate", "collision rate"), (axes[1], "efficiency", "efficiency"),
                       (axes[2], "lane RMSE, m", "lane keeping error, m"), (axes[3], "hard brakes", "hard brakes per episode")]:
    names = list(ABLATIONS)
    width2 = 0.8 / len(names)
    for k, name in enumerate(names):
        vals = [ablation[(ablation.policy == name) & (ablation.density == d)][col].iloc[0] for d in (18.0, 30.0)]
        ax.bar(np.arange(2) + (k - len(names) / 2 + 0.5) * width2, vals, width2, label=name.replace(" ", "\n"))
    ax.set_xticks(np.arange(2)); ax.set_xticklabels(["18", "30"])
    ax.set_xlabel("veh/km/lane")
    ax.set_title(title)
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig("../reports/p3_reward_ablation.png", dpi=120)
plt.show()

# %% [markdown]
# ### A silent failure worth naming
#
# The first version of `train_ppo` above looked healthy — the KL was 0.005, the value loss fell, the
# entropy decayed — and the agent learned nothing. The cause was one missing line: `obs = obs2` at the end
# of the rollout loop. Every transition in the buffer carried the *initial* observation of its episode, so
# the policy saw a constant state, the advantage was uncorrelated with the state, and gradient descent
# averaged it to zero.
#
# The bandit test that caught it is in this notebook's history and is worth keeping as a rule: before
# trusting a deep RL agent, make it learn something that has a closed-form answer. A constant-input
# contextual bandit — reward `-(a − s)²` — takes ten seconds and tells you whether the update rule, the
# probability ratio and the advantage are wired correctly.

# %% [markdown]
# ## 6. Discussion
#
# ### The research question
#
# > Can a reinforcement learning agent learn safe and efficient driving behaviour under different traffic
# > conditions?
#
# It learns *driving*. It does not learn *safety*, and after 1.02 M environment steps the gap to a tuned
# classical controller is not close. The evidence, pooled over 120 episodes per cell:
#
# | 8 / 18 / 30 veh/km/lane | PPO | IDM + Stanley |
# |---|---|---|
# | collision rate | 5.0 / 32.5 / 10.0 % | 0 / 2.5 / 2.5 % |
# | efficiency | 0.65 / 0.71 / 0.66 | 0.84 / 0.74 / 0.66 |
# | lane-keeping RMSE | 0.84 / 0.48 / 0.41 m | 0.16 / 0.41 / 0.62 m |
# | TTC violations per km | 0.17 / 1.67 / 0.44 | 0 / 0.03 / 0.09 |
# | lane changes per episode | 0.6 / 0 / 0 | 0.75 / 2.63 / 4.83 |
# | hard brakes per episode | 0 / 0 / 0 | 0.08 / 0.43 / 2.73 |
#
# ### What the agent actually does wrong
#
# Reading the collision records instead of the aggregate is the useful part. Every crash in the evaluation
# has `hit_dx ≈ +4.5 m` — contact with the car directly in front — and zero hard brakings. The failure is
# longitudinal, and it has three layers:
#
# 1. **It brakes gently and too late.** The headway penalty is smooth and saturates at −1.2 per step, while
#    progress pays +0.9. There is no *local* state in which slamming the brakes is much better than easing
#    off, and the collision that would justify the hard brake is a hundred discounted steps away. So the
#    policy lowers its speed a little and drifts closer, which is exactly what the reward says to do.
# 2. **It never overtakes.** Zero lane changes at 18 and 30 veh/km/lane, against 2.6 and 4.8 for the
#    controller. A collision costs −100, the left lane is worth ~0.3 per step, and the policy discounts those
#    gains faster than the risk — so the rational move under *this* reward is to queue behind every slow car.
#    A timid follower inherits every slow car in its lane, and eventually misjudges one.
# 3. **Lane keeping is not the problem — and that is the surprise.** At 30 veh/km/lane the RL car holds its
#    lane better than Stanley (0.41 m vs 0.62 m RMSE), because Stanley's error is dominated by its own
#    lane-change churn. The lateral loop, which the reward shapes densely, was learned well. The longitudinal
#    loop, which the reward shapes as a soft penalty with a delayed catastrophe, was not.
#
# That ordering is the real finding. **Where the reward is dense, the agent is good; where safety is a
# constraint that only pays off in the tail, it is not.** A production system would not fix this with more
# training — it would put a hard safety envelope (a time-headway constraint, a supervisor that overrides the
# policy) around the learned controller.
#
# ### Friction, and why a flat curve is not robustness
#
# | dry / wet / ice | PPO | IDM + Stanley |
# |---|---|---|
# | collision rate | 36.7 / 35.0 / 32.5 % | 4.2 / 8.3 / 8.3 % |
# | efficiency | 0.73 / 0.73 / 0.72 | 0.74 / 0.74 / 0.74 |
#
# The classical stack doubles its collision rate from dry asphalt to ice, because its gains were tuned on
# dry. The RL agent is *flat* across the three surfaces — but flat at a level five times worse, because it
# never learned to use the brakes on any surface. Flatness only counts as robustness when the level is good.
#
# ### Reward design
#
# The ablation (four policies, 40 episodes per cell, so ±8 % on these numbers):
#
# | 18 / 30 veh/km/lane | collision rate | efficiency | lane RMSE |
# |---|---|---|---|
# | full reward | 45.0 / 22.5 % | 0.74 / 0.65 | 0.54 / 0.39 m |
# | speed only (no lane, no heading) | 85.0 / 75.0 % | 0.76 / 0.71 | 0.96 / 0.96 m |
# | no comfort (no accel or jerk penalty) | 22.5 / 12.5 % | 0.69 / 0.64 | 0.88 / 0.91 m |
# | no TTC shaping | 47.5 / 27.5 % | 0.76 / 0.68 | 0.93 / 0.87 m |
#
# Two conclusions, one weak and one strong. The strong one: **remove the lane-keeping term and the agent
# stops driving in a lane** — lane RMSE doubles and the collision rate reaches 85 %. The reward, not the
# architecture, decides what the agent learns. The weak one: removing the TTC term costs 2.5 points of
# collision rate, which at this sample size is one episode — the safety shaping term I argued for is doing
# less than I expected, and the braking failure above is consistent with that.
#
# ### What I would do differently
#
# 1. **Constrain, do not penalise.** A time-headway constraint (projected or Lagrangian, or a supervisor that
#    overrides the action) is the only reliable way to get safe braking out of a policy-gradient agent. The
#    soft penalty approach failed here in a way that was visible and diagnosable, which is the most valuable
#    thing this notebook produced.
# 2. **The simulator is the weak link, not the agent.** Ground-truth positions of six neighbours, no
#    curvature, traffic that never merges, no sensor noise. The policy learns a control law for a world much
#    easier than a road, and it still fails there.
# 3. **Lane changes need a curriculum of their own.** They appeared in 0.6 episodes out of 1 at low density
#    and never at high density, so the policy saw almost no informative rollouts of the manoeuvre that makes
#    driving interesting.
# 4. **One million steps is small.** Published driving agents train for 10–100 M. This agent is not "RL
#    cannot drive"; it is "this budget, this reward, this simulator".
# 5. **Report the spread.** 40 episodes per cell changed the conclusion twice while I was writing this. Any
#    comparison of safety rates below ~120 episodes is a coin toss dressed as a table.
