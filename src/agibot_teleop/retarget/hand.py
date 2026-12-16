"""Human hand keypoints -> 10 actuated joints of one A3 Ultra dexterous hand.

Keypoint-vector matching (in the spirit of dex-retargeting / AnyTeleop), solved with a
few damped Gauss-Newton steps per frame, warm-started from the previous solution:

* finger shape: for index..little, the knuckle -> tip vector in the palm frame divided by
  the finger's chain length. This captures curl (the vector shortens) and spread (its
  direction) independent of finger length. Robot target = robot finger length times the
  normalised human vector.
* thumb: CMC -> MCP direction (roll / abduction), plus MCP -> tip and CMC -> tip vectors
  normalised by their chain lengths like the fingers. The robot thumb's proportions differ
  a lot from a human's, so absolute lengths would make it curl when the human's is straight.
* pinch: thumb tip -> finger tip vectors, scaled by the hand-size ratio, active only when the
  human pinches (thumb-tip distance below ``pinch_on``) and driven to zero below
  ``pinch_full`` so the robot fingertips actually close on each other.

The 6 coupled joints per hand (dip / thumb pip) follow their actuated joint through the
model's joint equality polynomials; their effect is folded into the Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from agibot_teleop import a3u
from agibot_teleop.human import FINGER_JOINTS, FINGERS, KNUCKLE, THUMB, TIP, HumanHand
from agibot_teleop.retarget import robot_hand as rh


@dataclass
class HandRetargetConfig:
    iterations: int = 3
    finger_weight: float = 1.0
    thumb_weight: float = 2.0
    pinch_weight: float = 6.0
    pinch_on: float = 0.06    # human thumb-tip distance [m] where pinch terms start
    pinch_full: float = 0.015  # below this the robot tips are driven together
    lm_damping: float = 1e-5   # Levenberg-Marquardt damping
    smooth_weight: float = 2e-5  # pull towards the previous solution (temporal smoothing)
    thumb_restart_threshold: float = 0.01  # [m] thumb-tip error that triggers re-seeding
    thumb_restart_cooldown: int = 25       # [solves] minimum spacing between re-seeds
    restart_max_backoff: int = 8           # cooldown multiplier cap while re-seeding doesn't help
    restart_cost: float = 5e-3             # weighted squared error [m^2] that triggers re-seeding


def _chain_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


class HandRetargeter:
    def __init__(self, model: mujoco.MjModel, side: str, cfg: HandRetargetConfig | None = None):
        self.model = model
        self.side = side
        self.cfg = cfg or HandRetargetConfig()
        self.data = mujoco.MjData(model)  # scratch data, never stepped
        m = model

        names = a3u.HAND_JOINTS[side]
        jids = [m.joint(n).id for n in names]
        self._qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self._dofadr = np.array([m.jnt_dofadr[j] for j in jids])
        self.lower = m.jnt_range[jids, 0].copy()
        self.upper = m.jnt_range[jids, 1].copy()

        # Coupled joints: joint equality "joint1 = poly(joint2)" with joint2 actuated.
        self._coupled = []  # (qadr1, dofadr1, index of joint2 in names, polycoef[5])
        for e in range(m.neq):
            if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
                continue
            j1, j2 = m.eq_obj1id[e], m.eq_obj2id[e]
            if j2 in jids:
                self._coupled.append((m.jnt_qposadr[j1], m.jnt_dofadr[j1], jids.index(j2), m.eq_data[e, :5].copy()))

        self._wrist = m.body(a3u.WRIST_BODY[side]).id
        self._tip_sites = {f: m.site(rh.tip_site(side, f)).id for f in ("thumb", *FINGERS)}
        self._base_bodies = {f: m.body(rh.finger_base_body(side, f)).id for f in FINGERS}
        self._base_bodies["thumb"] = m.body(rh.thumb_bodies(side)[0]).id
        _, thumb_mcp, _ = rh.thumb_bodies(side)
        # All keypoints used by the cost terms: "tip:<f>" sites, "base:<f>" / "body:<thumb_*>" bodies.
        self._points: list[tuple[str, int]] = []
        self._point_index: dict[str, int] = {}
        for f, sid in self._tip_sites.items():
            self._point_index[f"tip:{f}"] = len(self._points)
            self._points.append(("site", sid))
        for f, bid in self._base_bodies.items():
            self._point_index[f"base:{f}"] = len(self._points)
            self._points.append(("body", bid))
        self._point_index["body:thumb_mcp"] = len(self._points)
        self._points.append(("body", m.body(thumb_mcp).id))

        # Robot reference geometry at the open hand (all finger joints zero).
        self.q = np.clip(np.zeros(len(names)), self.lower, self.upper)
        self._kinematics(self.q)
        self.palm_rotation = rh.robot_palm_rotation(m, self.data, side)  # in wrist frame
        k = rh.robot_hand_keypoints(m, self.data, side)
        self.finger_length = {f: _chain_length(k[list(FINGER_JOINTS[f][1:])]) for f in FINGERS}
        cmc, mcp, ip, tip = THUMB
        self.thumb_lengths = {
            "meta": float(np.linalg.norm(k[mcp] - k[cmc])),
            "distal": _chain_length(k[[mcp, ip, tip]]),
            "total": _chain_length(k[[cmc, mcp, ip, tip]]),
        }

        self._jac_all = np.zeros((len(self._points), 3, m.nv))
        self._pos_all = np.zeros((len(self._points), 3))
        # dofs whose Jacobian columns matter: the 10 actuated, then the coupled ones
        self._cols = np.concatenate([self._dofadr, [d for _, d, _, _ in self._coupled]]).astype(int)
        self._C_base = np.zeros((len(self._cols), len(names)))
        self._C_base[np.arange(len(names)), np.arange(len(names))] = 1.0

        # Seeds for the thumb joints (roll, abad, mcp = first three): spread over their ranges.
        lo, hi = self.lower[:3], self.upper[:3]
        fractions = ([0.2, 0.2, 0.5], [0.8, 0.2, 0.5], [0.2, 0.8, 0.5], [0.8, 0.8, 0.5], [0.5, 0.5, 0.5])
        self._thumb_seeds = [lo + np.array(f) * (hi - lo) for f in fractions]
        self._restart_cooldown = 0
        self._restart_backoff = 1

    # -- robot kinematics --------------------------------------------------------

    def _full_qpos(self, q: np.ndarray) -> None:
        self.data.qpos[self._qadr] = q
        for qadr1, _, i2, c in self._coupled:
            x = q[i2]
            self.data.qpos[qadr1] = c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3 + c[4] * x**4

    def _kinematics(self, q: np.ndarray) -> None:
        self._full_qpos(q)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def _palm_R_world(self) -> np.ndarray:
        return self.data.xmat[self._wrist].reshape(3, 3) @ self.palm_rotation

    def fingertips_in_palm(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """Robot fingertip positions in the palm frame (origin: wrist link) for configuration q."""
        self._kinematics(q)
        Rp = self._palm_R_world()
        w = self.data.xpos[self._wrist]
        return {f: Rp.T @ (self.data.site_xpos[s] - w) for f, s in self._tip_sites.items()}

    # -- retargeting -----------------------------------------------------------

    def reset(self, q: np.ndarray | None = None) -> None:
        self.q = np.clip(np.zeros(len(self.lower)) if q is None else np.asarray(q, float), self.lower, self.upper)
        self._restart_cooldown = 0
        self._restart_backoff = 1

    def human_targets(self, hand: HumanHand) -> list[tuple[str, str, np.ndarray, float]]:
        """(from point, to point, target vector in the robot palm frame, weight) terms."""
        cfg = self.cfg
        k = hand.keypoints_in_palm()
        targets = []
        scales = []
        for f in FINGERS:
            length_h = _chain_length(k[list(FINGER_JOINTS[f][1:])])
            scales.append(self.finger_length[f] / length_h)
            v = (k[TIP[f]] - k[KNUCKLE[f]]) / length_h
            targets.append((f"base:{f}", f"tip:{f}", self.finger_length[f] * v, cfg.finger_weight))
        # Hand-size ratio robot/human, from the four fingers.
        scale = float(np.mean(scales))

        # Thumb, normalised by chain lengths like the fingers (the robot thumb's proportions are
        # far from human: its MCP -> IP part is ~2x longer, so matching absolute lengths would
        # curl it even when the human thumb is straight):
        #   CMC -> MCP direction (metacarpal: roll / abduction),
        #   MCP -> tip over the MCP..tip chain length (curl of the distal part),
        #   CMC -> tip over the whole chain length (overall reach / curl).
        cmc, mcp, ip, tip = THUMB
        meta = k[mcp] - k[cmc]
        meta_dir = meta / max(np.linalg.norm(meta), 1e-6)
        distal_h = max(_chain_length(k[[mcp, ip, tip]]), 1e-6)
        total_h = max(_chain_length(k[[cmc, mcp, ip, tip]]), 1e-6)
        r = self.thumb_lengths
        targets.append(("base:thumb", "body:thumb_mcp", r["meta"] * meta_dir, 0.5 * cfg.thumb_weight))
        targets.append(("body:thumb_mcp", "tip:thumb", r["distal"] * (k[tip] - k[mcp]) / distal_h,
                        0.5 * cfg.thumb_weight))
        targets.append(("base:thumb", "tip:thumb", r["total"] * (k[tip] - k[cmc]) / total_h, cfg.thumb_weight))

        span = cfg.pinch_on - cfg.pinch_full
        for f in FINGERS:
            d = k[TIP[f]] - k[TIP["thumb"]]
            dist = np.linalg.norm(d)
            activation = np.clip((cfg.pinch_on - dist) / span, 0.0, 1.0)
            if activation <= 0:
                continue
            closeness = np.clip((dist - cfg.pinch_full) / span, 0.0, 1.0)
            targets.append(("tip:thumb", f"tip:{f}", scale * d * closeness, cfg.pinch_weight * activation))
        return targets

    def _coupling_matrix(self, q: np.ndarray) -> np.ndarray:
        """d(qpos of [actuated, coupled] dofs) / d(q actuated), shape (10 + 6, 10)."""
        C = self._C_base.copy()
        for row, (_, _, i2, c) in enumerate(self._coupled, start=len(q)):
            x = q[i2]
            C[row, i2] = c[1] + 2 * c[2] * x + 3 * c[3] * x**2 + 4 * c[4] * x**3
        return C

    def _points_and_jacobians(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positions (P, 3) and reduced Jacobians (P, 3, 10) of all keypoints, in the palm frame."""
        self._kinematics(q)
        Rt = self._palm_R_world().T
        jac = self._jac_all
        pos = self._pos_all
        for i, (kind, idx) in enumerate(self._points):
            if kind == "site":
                pos[i] = self.data.site_xpos[idx]
                mujoco.mj_jacSite(self.model, self.data, jac[i], None, idx)
            else:
                pos[i] = self.data.xpos[idx]
                mujoco.mj_jacBody(self.model, self.data, jac[i], None, idx)
        J = jac[:, :, self._cols] @ self._coupling_matrix(q)  # (P, 3, 10)
        return pos @ Rt.T, np.einsum("ij,pjk->pik", Rt, J)

    def _bounded_step(self, q: np.ndarray, A: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Gauss-Newton step with box constraints: joints at a limit whose step points outwards
        are held and the step is re-solved once for the others. (Plain clipping lets one joint
        at its limit stall the whole step.)"""
        dq = -np.linalg.solve(A, b)
        blocked = ((q <= self.lower + 1e-6) & (dq < 0)) | ((q >= self.upper - 1e-6) & (dq > 0))
        if blocked.any():
            free = np.flatnonzero(~blocked)
            dq = np.zeros_like(q)
            if free.size:
                dq[free] = -np.linalg.solve(A[np.ix_(free, free)], b[free])
        return np.clip(q + dq, self.lower, self.upper)

    def _gauss_newton(self, q: np.ndarray, q_prev: np.ndarray, terms, smooth: float,
                      iterations: int) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        ia, ib, target, weight = terms
        n = len(q)
        reg = (cfg.lm_damping + smooth) * np.eye(n)
        for _ in range(iterations):
            P, J = self._points_and_jacobians(q)
            r = (P[ib] - P[ia]) - target                     # (T, 3)
            Jr = J[ib] - J[ia]                                # (T, 3, n)
            Jw = Jr * weight[:, None, None]
            A = reg + np.einsum("tki,tkj->ij", Jw, Jr)
            b = smooth * (q - q_prev) + np.einsum("tki,tk->i", Jw, r)
            q = self._bounded_step(q, A, b)
        P, _ = self._points_and_jacobians(q)
        res = np.linalg.norm((P[ib] - P[ia]) - target, axis=1)
        return q, res

    def solve(self, hand: HumanHand) -> np.ndarray:
        cfg = self.cfg
        raw = self.human_targets(hand)
        terms = (
            np.array([self._point_index[a] for a, _, _, _ in raw]),
            np.array([self._point_index[b] for _, b, _, _ in raw]),
            np.array([t for _, _, t, _ in raw]),
            np.array([w for _, _, _, w in raw]),
        )
        thumb_term = [i for i, (a, b, _, _) in enumerate(raw) if (a, b) == ("base:thumb", "tip:thumb")][0]
        q_prev = self.q.copy()
        q, res = self._gauss_newton(q_prev.copy(), q_prev, terms, cfg.smooth_weight, cfg.iterations)

        # The thumb has local minima (e.g. stuck straight at its MCP limit). If the fit is
        # clearly bad, retry from a few thumb seeds and keep the best one (rate limited).
        # While pinching the thumb is pulled off its shape target on purpose, so then only the
        # total cost is used as trigger. A real human thumb often can't be matched to within the
        # threshold at all (different proportions), so while re-seeding doesn't improve the fit
        # it backs off (each round costs ~45 solver iterations).
        pinching = any(a == "tip:thumb" for a, _, _, _ in raw)
        cost = float(terms[3] @ res**2)
        thumb_off = not pinching and res[thumb_term] > cfg.thumb_restart_threshold
        self._restart_cooldown = max(self._restart_cooldown - 1, 0)
        if self._restart_cooldown == 0 and (thumb_off or cost > cfg.restart_cost):
            cost_before = cost
            for seed in self._thumb_seeds:
                q_try = q.copy()
                q_try[:3] = seed
                q_try, res_try = self._gauss_newton(q_try, q_try, terms, 0.0, 3 * cfg.iterations)
                cost_try = float(terms[3] @ res_try**2)
                if cost_try < cost:
                    q, cost = q_try, cost_try
            improved = cost < 0.8 * cost_before
            self._restart_backoff = 1 if improved else min(2 * self._restart_backoff, cfg.restart_max_backoff)
            self._restart_cooldown = cfg.thumb_restart_cooldown * self._restart_backoff
        self.q = q
        return q.copy()
