#!/usr/bin/env python3
"""Gate 3 vectorized Residual PPO environment (64-env smoke capable).

Implements rsl_rl VecEnv contract (actor 59D / critic 78D / action 14D) on top
of Gate 2 read-only audited controller/observations/rewards/terminations.
Independent per-env controller state, residual history, episode step counter,
terminated/truncated distinction, 780-step timeout, auto-reset and observation
recomputation. No PPO/trainer code here; no Gate1/Gate2 files modified.
"""
from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull
from tensordict import TensorDict
from rsl_rl.env import VecEnv

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import gate3_common as GC  # noqa: E402

RC, OBS, REW, TERM, EU, REI = GC.RC, GC.OBS, GC.REW, GC.TERM, GC.EU, GC.REI
sf = EU.sf
NUM_PHASES = GC.NUM_PHASES
PHASE_ID = GC.PHASE_ID


def _convex_hull_equations(points_2d: np.ndarray):
    pts = np.asarray(points_2d, dtype=np.float64)
    h = ConvexHull(pts)
    return pts[h.vertices], h


def both_feet_bottom_hull(ref):
    """Static double-support support polygon at HOME from both foot bottom 1mm meshes."""
    cm, cd, hq = ref.cpu_model, ref.cpu_data, ref.home_qpos
    cd.qpos[:] = hq
    mujoco.mj_forward(cm, cd)
    all_pts = []
    for name in ("left_foot_collision", "right_foot_collision"):
        gid = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_GEOM, name)
        mid = cm.geom_dataid[gid]
        V = cm.mesh_vert[cm.mesh_vertadr[mid]:cm.mesh_vertadr[mid] + cm.mesh_vertnum[mid]]
        V = V @ cd.geom_xmat[gid].reshape(3, 3).T + cd.geom_xpos[gid]
        pts = V[V[:, 2] <= V[:, 2].min() + 1e-3][:, :2]
        all_pts.append(pts)
    return _convex_hull_equations(np.concatenate(all_pts, axis=0))


def _margin_mm(com_xy_np: np.ndarray, hull) -> torch.Tensor:
    eq = hull.equations
    # eq[:, :2] @ com + eq[:,2] <= 0 inside; margin = min(-(...)) * 1000
    vals = -(com_xy_np @ eq[:, :2].T + eq[:, 2][None, :])
    return torch.tensor(vals.min(axis=1) * 1000.0, dtype=torch.float32)


def _clone_measure(measure: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in measure.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().clone()
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
        elif isinstance(v, dict):
            # contact stats dicts not needed for controller/reward/termination
            continue
        else:
            out[k] = v
    return out


class ResidualVectorEnv(VecEnv):
    def __init__(
        self,
        num_envs: int = 64,
        seed: int = 1001,
        device: str = "cuda:0",
        *,
        reward_cfg: dict[str, Any] | None = None,
        run_dir: Path | None = None,
        cfg: dict[str, Any] | None = None,
        ref=None,
        args=None,
    ):
        if int(num_envs) <= 0:
            raise ValueError("num_envs must be positive")
        self.num_envs = int(num_envs)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.cfg = cfg if cfg is not None else GC.PPO_DEFAULT_CONFIG
        self.r_cfg = reward_cfg if reward_cfg is not None else GC.PPO_DEFAULT_CONFIG
        self.args = args if args is not None else RC.make_frozen_adj6_args(seed=self.seed)
        self.ref = ref if ref is not None else RC.build_adj6_reference(self.args)
        self.env, self.robot, self.geom, self.env_meta = EU.build_env(
            self.num_envs, self.seed, self.args, run_dir=run_dir
        )
        self.entity_names = sf._entity_joint_order(self.env, self.robot)
        self.home_root, self.home_jd = EU.make_home_state(self.ref, self.entity_names, self.num_envs)
        self.env.reset(seed=self.seed)
        sf._write_states(self.env, self.robot, self.home_root, self.home_jd)
        self.controller = RC.ResidualAdj6BatchController(self.env, self.args, ref=self.ref)
        if list(self.controller.action_names) != list(OBS.JOINT_NAMES):
            raise RuntimeError("Gate3 action/joint order mismatch with Gate2 observation contract")
        self.home_joint_pos = self.controller.home_row.unsqueeze(0).expand(self.num_envs, -1).clone()
        self.target_ids = self.controller.target_ids
        self.left_hull = EU.left_support_hull(self.ref)[1]
        self.double_hull = both_feet_bottom_hull(self.ref)[1]
        self.weight_n = float(np.sum(self.env.sim.mj_model.body_mass)) * 9.81
        self.max_episode_length = int(self.r_cfg.get("max_episode_steps", 780))
        self.num_actions = GC.NUM_JOINTS
        self.action_clip = float(self.r_cfg.get("action_clip", 1.0))
        self._rw_weights = REW.RewardWeights()
        self._global_step = 0

        raw0 = sf._measure(self.env, self.robot, self.geom, prev_com=None)
        self.init_left_sites = raw0["left_site_pos"][:, :2].detach().float().clone().to(self.device)
        self.init_right_sites = raw0["right_site_pos"][:, :2].detach().float().clone().to(self.device)
        self.home_com = raw0["com"][:, :3].detach().float().clone().to(self.device)
        self.episode_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.last_residual = torch.zeros((self.num_envs, GC.NUM_JOINTS), dtype=torch.float32, device=self.device)
        self.roll_buf = torch.zeros((self.num_envs, 10), dtype=torch.float32, device=self.device)
        self.roll_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.just_reset_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._measure_current = self._augment_measure(raw0)
        self._prev_measure_term = _clone_measure(self._measure_current)
        self._obs = self._build_obs(self._measure_current)
        self.last_step_log: dict[str, Any] = {}
        self.last_termination_reasons: list[list[str]] = [[] for _ in range(self.num_envs)]
        self.completed_episodes: list[dict[str, Any]] = []
        self._init_episode_accumulators()
        # metadata for report/config
        self.env_metadata = {
            "num_envs": self.num_envs,
            "seed": self.seed,
            "device": str(self.device),
            "physics_dt": float(self.env.physics_dt),
            "step_dt": float(self.env.step_dt),
            "physics_hz": 1.0 / float(self.env.physics_dt),
            "control_hz": 1.0 / float(self.env.step_dt),
            "max_episode_steps": self.max_episode_length,
            "friction": float(getattr(self.args, "friction", 1.0)),
            "actuator_calibration_sha256": GC.sha256_file(GC.BAM_CALIBRATION),
            "weight_n": self.weight_n,
            "actor_obs_dim": OBS.ACTOR_DIM,
            "critic_obs_dim": OBS.CRITIC_DIM,
            "action_dim": self.num_actions,
            "residual_scale_rad": float(self.r_cfg.get("residual_scale_rad", 0.01)),
            "action_clip": self.action_clip,
            "reward_config": self.r_cfg,
            "gate3_base_env_meta_keys": sorted(list(self.env_meta.keys())) if isinstance(self.env_meta, dict) else [],
        }

    # ---------------- VecEnv contract helpers ----------------
    @property
    def episode_length_buf(self):
        return self.episode_step

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.episode_step = torch.as_tensor(value, dtype=torch.long, device=self.device)
        self.controller.step_idx = self.episode_step.clone().clamp(max=self.max_episode_length - 1)

    @property
    def unwrapped(self):
        return self.env

    @property
    def step_dt(self):
        return float(self.env.step_dt)

    def close(self):
        return self.env.close()

    def _init_episode_accumulators(self):
        n, d = self.num_envs, self.device
        self.ep_len = torch.zeros(n, dtype=torch.long, device=d)
        self.ep_reward = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_comp_sums: dict[str, torch.Tensor] = {}
        self.ep_load_sum = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_b_hold_steps = torch.zeros(n, dtype=torch.long, device=d)
        self.ep_load_max = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_roll10_max = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_steps_gt15 = torch.zeros(n, dtype=torch.long, device=d)
        self.ep_com_sum = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_com_min = torch.full((n,), float("inf"), dtype=torch.float32, device=d)
        self.ep_slip_l_max = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_slip_r_max = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_soft_min = torch.full((n,), float("inf"), dtype=torch.float32, device=d)
        self.ep_torque_max = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_sat99_sum = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_resid_mag_sum = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_resid_mag_max = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_smooth_sum = torch.zeros(n, dtype=torch.float32, device=d)
        self.ep_smooth_steps = torch.zeros(n, dtype=torch.long, device=d)
        self.ep_last_reason: list[list[str]] = [[] for _ in range(n)]

    def _phase_info(self):
        L = len(self.ref.schedule_phases)
        idx = torch.clamp(self.controller.step_idx, max=L - 1)
        p = self.controller._phase_table[idx]
        sA = self.controller._sa_table[idx]
        sB = self.controller._sb_table[idx]
        names = [self.ref.schedule_phases[int(i)] for i in idx.detach().cpu()]
        return p, sA, sB, names, idx

    def _augment_measure(self, measure: dict[str, Any], *, home_com_override=None, init_left_override=None, init_right_override=None) -> dict[str, Any]:
        m = REI.augment_measurement_for_gate2(self.env, self.robot, measure)
        com = measure["com"]
        com_np = com.detach().cpu().numpy() if isinstance(com, torch.Tensor) else np.asarray(com)
        dev = com.device if isinstance(com, torch.Tensor) else self.device
        ml = _margin_mm(com_np[:, :2], self.left_hull).to(dev)
        md = _margin_mm(com_np[:, :2], self.double_hull).to(dev)
        m["com_margin_left_mm"] = ml
        m["com_margin_double_mm"] = md
        ls = measure["left_site_pos"][:, :2]
        rs = measure["right_site_pos"][:, :2]
        init_l = self.init_left_sites if init_left_override is None else init_left_override
        init_r = self.init_right_sites if init_right_override is None else init_right_override
        m["lslip_mm"] = torch.linalg.norm(ls - init_l, dim=1) * 1000.0
        m["rslip_mm"] = torch.linalg.norm(rs - init_r, dim=1) * 1000.0
        if "projected_gravity" not in m:
            raise RuntimeError("augment_measurement_for_gate2 failed to add projected_gravity")
        if "base_lin_vel" not in m:
            raise RuntimeError("augment_measurement_for_gate2 failed to add base_lin_vel")
        return m

    def _build_obs(self, measure: dict[str, Any]) -> TensorDict:
        p, sA, sB, _, _ = self._phase_info()
        encoder_bias = self.robot.data.encoder_bias[:, self.target_ids].float().to(self.device)
        actor = OBS.build_actor_observation(
            measure,
            p,
            sA,
            sB,
            self.last_residual,
            self.home_joint_pos,
            encoder_bias=encoder_bias,
            device=self.device,
        )
        priv = OBS.build_privileged_observation(
            measure, weight_n=self.weight_n, home_com=self.home_com, device=self.device
        )
        critic = OBS.build_critic_observation(actor, priv)
        return TensorDict({"actor": actor, "critic": critic}, batch_size=[self.num_envs], device=self.device)

    def get_observations(self) -> TensorDict:
        return self._obs

    def _merge_rows(self, base: dict[str, Any], other: dict[str, Any], idx: torch.Tensor) -> dict[str, Any]:
        out = dict(base)
        idx_cpu = idx.detach().cpu().numpy()
        for k, v in other.items():
            if k not in out:
                continue
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == self.num_envs:
                if k not in out or not isinstance(out[k], torch.Tensor):
                    continue
                t = out[k].clone()
                t[idx] = v[idx]
                out[k] = t
            elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == self.num_envs:
                arr = np.array(out[k], copy=True) if isinstance(out[k], np.ndarray) else np.asarray(out[k]).copy()
                arr[idx_cpu] = v[idx_cpu]
                out[k] = arr
        return out

    def _reset_envs(self, env_ids: torch.Tensor, nxt_aug: dict[str, Any]):
        """Reset selected env ids (physics HOME, controller, episode/reward state)."""
        ids = env_ids.to(self.device).long().reshape(-1)
        if ids.numel() == 0:
            return nxt_aug, torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.env.reset(env_ids=ids)
        EU.write_home_subset(self.env, self.robot, self.ref, self.entity_names, ids)
        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        self.env.sim.sense()
        reset_raw = sf._measure(self.env, self.robot, self.geom, prev_com=None)
        # update per-env episode initial sites/home COM for reset envs
        self.init_left_sites[ids] = reset_raw["left_site_pos"][ids, :2].detach().float().to(self.device)
        self.init_right_sites[ids] = reset_raw["right_site_pos"][ids, :2].detach().float().to(self.device)
        self.home_com[ids] = reset_raw["com"][ids, :3].detach().float().to(self.device)
        reset_aug = self._augment_measure(reset_raw)
        merged = self._merge_rows(nxt_aug, reset_aug, ids)
        self.controller.reset(ids)
        self.last_residual[ids] = 0.0
        self.episode_step[ids] = 0
        self.roll_buf[ids] = 0.0
        self.roll_count[ids] = 0
        # reset episode accumulators for done envs
        for name in (
            "ep_len", "ep_reward", "ep_load_sum", "ep_b_hold_steps", "ep_load_max",
            "ep_roll10_max", "ep_steps_gt15", "ep_com_sum", "ep_slip_l_max",
            "ep_slip_r_max", "ep_torque_max", "ep_sat99_sum", "ep_resid_mag_sum",
            "ep_resid_mag_max", "ep_smooth_sum", "ep_smooth_steps",
        ):
            getattr(self, name)[ids] = 0
        self.ep_com_min[ids] = float("inf")
        self.ep_soft_min[ids] = float("inf")
        for k in self.ep_comp_sums:
            self.ep_comp_sums[k][ids] = 0.0
        self.ep_last_reason = [[] for _ in range(self.num_envs)] if False else self.ep_last_reason
        for i in ids.detach().cpu().tolist():
            self.ep_last_reason[i] = []
        return merged, ids

    def reset(self):
        ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self.env.reset(env_ids=ids)
        EU.write_home_subset(self.env, self.robot, self.ref, self.entity_names, ids)
        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        self.env.sim.sense()
        raw = sf._measure(self.env, self.robot, self.geom, prev_com=None)
        self.init_left_sites = raw["left_site_pos"][:, :2].detach().float().clone().to(self.device)
        self.init_right_sites = raw["right_site_pos"][:, :2].detach().float().clone().to(self.device)
        self.home_com = raw["com"][:, :3].detach().float().clone().to(self.device)
        self.controller.reset()
        self.last_residual.zero_()
        self.episode_step.zero_()
        self.roll_buf.zero_()
        self.roll_count.zero_()
        self.just_reset_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._measure_current = self._augment_measure(raw)
        self._prev_measure_term = _clone_measure(self._measure_current)
        self._init_episode_accumulators()
        self.completed_episodes = []
        self._obs = self._build_obs(self._measure_current)
        return self._obs, {}

    def pop_completed_episodes(self):
        out = self.completed_episodes
        self.completed_episodes = []
        return out

    def step(self, actions: torch.Tensor):
        raw_actions_in = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        if raw_actions_in.shape != (self.num_envs, self.num_actions):
            raise ValueError(f"actions shape {tuple(raw_actions_in.shape)} != {(self.num_envs, self.num_actions)}")
        if not bool(torch.isfinite(raw_actions_in).all()):
            raise ValueError("non-finite residual action received; stopping (smoke safety check)")
        residual_u = torch.clamp(raw_actions_in, -self.action_clip, self.action_clip)
        saturated = (raw_actions_in.abs() > self.action_clip).float().mean(dim=1)

        reset_mask_before = self.just_reset_mask.clone()
        out = self.controller.compute_step(self._measure_current, residual_u)
        raw_action = out["raw_action"]
        self.env.step(raw_action)
        self._global_step += 1
        self.episode_step = self.episode_step + 1
        nxt_raw = sf._measure(self.env, self.robot, self.geom, prev_com=self._measure_current["com"])
        nxt_aug = self._augment_measure(nxt_raw)
        p = out["phase_id"]
        # Termination conditions: use Gate2 evaluator on actual post-step state.
        # Pass step>=2 to enable reimpact comparison; override its scalar timeout.
        term = TERM.evaluate_terminations(
            nxt_aug, phase_ids=p, step=2, prev_measure=self._prev_measure_term, weight_n=self.weight_n
        )
        safety = {k: v.bool().clone() for k, v in term["safety"].items()}
        # First control step after reset is contact acquisition, not reimpact.
        safety["reimpact"] = safety["reimpact"] & (~reset_mask_before) & (self.episode_step > 1)
        safety_terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for v in safety.values():
            safety_terminated |= v
        timeout_mask = (self.episode_step >= self.max_episode_length) & (~safety_terminated)
        terminated = safety_terminated
        truncated = timeout_mask
        done = terminated | truncated
        reasons = []
        reason_names = list(TERM.SAFETY_REASON_NAMES)
        for i in range(self.num_envs):
            rs = [k for k in reason_names if bool(safety[k][i])]
            if bool(truncated[i]):
                rs.append("time_out_780")
            reasons.append(rs)
        self.last_termination_reasons = reasons
        safe_mask = ~safety_terminated

        # ---- reward components (all independently logged) ----
        right_fn = nxt_aug["right_fn"]
        left_fn = nxt_aug["left_fn"]
        L = REW.right_load_bw_pct(right_fn, self.weight_n)
        W = self._rw_weights
        rc = self.r_cfg
        comps: dict[str, torch.Tensor] = {}
        comps["load"] = REW.right_load_bw_reward(
            right_fn, p, safe_mask, weight_n=self.weight_n,
            target_load_bw=float(rc.get("reward_target_load_bw", 15.0)),
            upper_load_bw=float(rc.get("reward_upper_load_bw", 25.0)), weight=W.load_weight,
        )
        comps["peak_single"] = REW.single_step_peak_penalty(
            right_fn, p, weight_n=self.weight_n,
            peak_soft_bw=float(rc.get("reward_peak_soft_bw", 18.0)), scale_bw=5.0,
            weight=W.peak_single_weight,
        )
        # Update B_hold-only trailing 10-step rolling buffer; complete windows only.
        bhold = p == PHASE_ID["B_hold"]
        if bool(bhold.any()):
            idx_b = bhold.nonzero(as_tuple=False).squeeze(-1)
            self.roll_buf[idx_b, :-1] = self.roll_buf[idx_b, 1:].clone()
            self.roll_buf[idx_b, -1] = L[idx_b]
            self.roll_count[idx_b] += 1
        roll_pen = REW.rolling10_peak_penalty(
            self.roll_buf, p,
            rolling_soft_bw=float(rc.get("reward_rolling_soft_bw", 12.0)), scale_bw=5.0,
            weight=W.peak_roll10_weight,
        )
        roll_pen = roll_pen * (bhold & (self.roll_count >= 10)).float()
        comps["peak_roll10"] = roll_pen
        comps["support_com"] = REW.left_support_and_com_margin_reward(
            p, left_fn, right_fn, nxt_aug["com_margin_left_mm"], nxt_aug["com_margin_double_mm"], safe_mask,
            weight_support=W.support_weight, weight_margin=W.margin_weight,
        )
        rpy = torch.as_tensor(nxt_aug["rpy_deg"], dtype=torch.float32, device=self.device)
        comps["posture"] = REW.phase_aware_torso_posture_penalty(
            p, rpy[:, 0], rpy[:, 1], safe_mask, weight=W.posture_weight
        )
        comps["angvel"] = REW.angular_velocity_penalty(
            nxt_aug["ang_vel_b"][:, :2], p, safe_mask, weight=W.angvel_weight
        )
        comps["soft_margin"] = REW.joint_soft_margin_penalty(
            nxt_aug["soft_margin_per_joint"], weight=W.soft_margin_weight
        )
        lslip = nxt_aug["lslip_mm"]
        rslip = nxt_aug["rslip_mm"]
        comps["slip"] = REW.foot_slip_penalty(
            lslip, rslip, weight_left=W.slip_left_weight, weight_right=W.slip_right_weight
        )
        comps["torque_sat"] = REW.torque_and_saturation_penalty(
            nxt_aug["actuator_max_ratio"], nxt_aug["actuator_sat99"],
            weight_torque=W.torque_weight, weight_sat=W.sat_weight,
        )
        resident_delta = out["residual_clipped_action"] - self.last_residual
        comps["residual_smooth"] = REW.residual_smoothness_penalty(
            self.last_residual, out["residual_clipped_action"], weight=W.residual_smoothness_weight
        )
        home_x_mm = self.home_com[:, 0] * 1000.0
        home_y_mm = self.home_com[:, 1] * 1000.0
        com_x_mm = nxt_aug["com"][:, 0] * 1000.0
        com_y_mm = nxt_aug["com"][:, 1] * 1000.0
        terminal_ok = (
            (nxt_aug["left_count"] > 0) & (nxt_aug["right_count"] > 0)
            & (torch.abs(com_x_mm - home_x_mm) <= 2.0)
            & (torch.abs(com_y_mm - home_y_mm) <= 2.0)
            & (torch.abs(rpy[:, 0]) <= 3.0) & (torch.abs(rpy[:, 1]) <= 3.0)
            & (nxt_aug["soft_min_margin"] >= 0.03) & (nxt_aug["joint_min_margin"] > 0.0)
            & (nxt_aug["other_count"] == 0.0) & (nxt_aug["self_collision_found"] == 0.0)
            & safe_mask
        )
        comps["return"] = REW.return_home_reward(
            p, com_x_mm, com_y_mm, home_x_mm, home_y_mm, rpy[:, 0], rpy[:, 1],
            nxt_aug["left_count"], nxt_aug["right_count"], safe_mask,
            weight=W.return_weight, is_terminal=truncated & (~safety_terminated),
            terminal_checks_pass=terminal_ok, terminal_bonus=W.return_terminal_bonus,
        )
        total, comps_logged = REW.aggregate_reward_components(comps)
        # smoothness scalar for logging: mean squared residual change (positive magnitude)
        smooth_mag = (resident_delta.pow(2).mean(dim=1))
        resid_mag = out["residual_clipped_action"].abs().mean(dim=1)

        # ---- episode accumulators / completed episode logs ----
        self.ep_len = self.episode_step.clone()
        self.ep_reward = self.ep_reward + total.detach()
        for k, v in comps_logged.items():
            if k not in self.ep_comp_sums:
                self.ep_comp_sums[k] = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for k, v in comps_logged.items():
            self.ep_comp_sums[k] = self.ep_comp_sums[k] + v.detach()
        self.ep_load_sum = self.ep_load_sum + torch.where(bhold, L, torch.zeros_like(L))
        self.ep_b_hold_steps = self.ep_b_hold_steps + bhold.long()
        self.ep_load_max = torch.maximum(self.ep_load_max, torch.where(bhold, L, torch.zeros_like(L)))
        self.ep_steps_gt15 = self.ep_steps_gt15 + (bhold & (L > 15.0)).long()
        roll_valid = bhold & (self.roll_count >= 10)
        self.ep_roll10_max = torch.maximum(self.ep_roll10_max, torch.where(roll_valid, self.roll_buf.mean(dim=1), torch.zeros_like(L)))
        self.ep_com_sum = self.ep_com_sum + nxt_aug["com_margin_left_mm"]
        self.ep_com_min = torch.minimum(self.ep_com_min, nxt_aug["com_margin_left_mm"])
        self.ep_slip_l_max = torch.maximum(self.ep_slip_l_max, lslip)
        self.ep_slip_r_max = torch.maximum(self.ep_slip_r_max, rslip)
        self.ep_soft_min = torch.minimum(self.ep_soft_min, nxt_aug["soft_min_margin"])
        self.ep_torque_max = torch.maximum(self.ep_torque_max, nxt_aug["actuator_max_ratio"])
        self.ep_sat99_sum = self.ep_sat99_sum + nxt_aug["actuator_sat99"]
        self.ep_resid_mag_sum = self.ep_resid_mag_sum + resid_mag.detach()
        self.ep_resid_mag_max = torch.maximum(self.ep_resid_mag_max, resid_mag.detach())
        self.ep_smooth_sum = self.ep_smooth_sum + smooth_mag.detach()
        self.ep_smooth_steps = self.ep_smooth_steps + 1
        for i, rs in enumerate(reasons):
            if rs:
                self.ep_last_reason[i] = rs

        done_l = done.long()
        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            for e in done_ids.detach().cpu().tolist():
                bh = max(1, int(self.ep_b_hold_steps[e].item()))
                ep = {
                    "env_id": int(e),
                    "episode_length": int(self.episode_step[e].item()),
                    "terminated": bool(terminated[e]),
                    "truncated": bool(truncated[e]),
                    "time_out": bool(truncated[e]),
                    "reasons": list(reasons[e]),
                    "episode_reward": float(self.ep_reward[e].item()),
                    "right_load_bw_mean_Bhold": float(self.ep_load_sum[e].item() / bh),
                    "right_load_bw_peak_Bhold": float(self.ep_load_max[e].item()),
                    "rolling10_peak_Bhold": float(self.ep_roll10_max[e].item()),
                    "steps_gt15": int(self.ep_steps_gt15[e].item()),
                    "b_hold_steps": int(self.ep_b_hold_steps[e].item()),
                    "com_margin_mean_mm": float((self.ep_com_sum[e] / max(1, int(self.episode_step[e]))).item()),
                    "com_margin_min_mm": float(self.ep_com_min[e].item()),
                    "slip_left_max_mm": float(self.ep_slip_l_max[e].item()),
                    "slip_right_max_mm": float(self.ep_slip_r_max[e].item()),
                    "soft_min_mm_rad": float(self.ep_soft_min[e].item()),
                    "torque_ratio_max": float(self.ep_torque_max[e].item()),
                    "sat99_sum": float(self.ep_sat99_sum[e].item()),
                    "residual_magnitude_mean": float((self.ep_resid_mag_sum[e] / max(1, int(self.episode_step[e]))).item()),
                    "residual_magnitude_max": float(self.ep_resid_mag_max[e].item()),
                    "residual_smoothness_mean": float((self.ep_smooth_sum[e] / max(1, int(self.ep_smooth_steps[e]))).item()),
                    "termination_reasons": list(reasons[e]),
                }
                for k, v in self.ep_comp_sums.items():
                    ep[f"reward_{k}"] = float(v[e].item())
                self.completed_episodes.append(ep)

        # ---- update last residual (before reset; done envs cleared below) ----
        self.last_residual = torch.where(
            done.unsqueeze(1), torch.zeros_like(out["residual_clipped_action"]), out["residual_clipped_action"].detach()
        ).clone()

        # ---- auto-reset done envs (independent per env) ----
        if done_ids.numel() > 0:
            merged, _ = self._reset_envs(done_ids, nxt_aug)
            self._measure_current = merged
            self._prev_measure_term = _clone_measure(merged)
            self.just_reset_mask = done.clone()
        else:
            self._measure_current = nxt_aug
            self._prev_measure_term = _clone_measure(nxt_aug)
            self.just_reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # ---- per-step logging (all reward components + required metrics) ----
        step_log: dict[str, float] = {
            "global_step": float(self._global_step),
            "right_load_bw_mean": float(L.mean().item()),
            "right_load_bw_max": float(L.max().item()),
            "single_step_peak": float(L.max().item()),
            "rolling10_peak": float(torch.where(roll_valid, self.roll_buf.mean(dim=1), torch.zeros_like(L)).max().item()),
            "steps_gt15_count": float(((bhold) & (L > 15.0)).sum().item()),
            "com_margin_mean": float(nxt_aug["com_margin_left_mm"].mean().item()),
            "com_margin_min": float(nxt_aug["com_margin_left_mm"].min().item()),
            "slip_left_max": float(lslip.max().item()),
            "slip_right_max": float(rslip.max().item()),
            "soft_margin_min": float(nxt_aug["soft_min_margin"].min().item()),
            "torque_ratio_max": float(nxt_aug["actuator_max_ratio"].max().item()),
            "saturation_count": float(nxt_aug["actuator_sat99"].sum().item()),
            "residual_magnitude_mean": float(resid_mag.mean().item()),
            "residual_magnitude_max": float(resid_mag.max().item()),
            "residual_smoothness_mean": float(smooth_mag.mean().item()),
            "action_saturation_fraction": float(saturated.mean().item()),
            "episode_length_mean": float(self.ep_len.float().mean().item()),
            "reward_total_mean": float(total.mean().item()),
            "termination_count": float(terminated.sum().item()),
            "timeout_count": float(truncated.sum().item()),
            "safety_termination_count": float(terminated.sum().item()),
            "num_done": float(done.sum().item()),
        }
        for k, v in comps_logged.items():
            step_log[f"reward_{k}_mean"] = float(v.mean().item())
        for r in reason_names:
            step_log[f"term_{r}_count"] = float(safety[r].sum().item())
        step_log["term_time_out_780_count"] = float(truncated.sum().item())
        self.last_step_log = step_log

        extras = {
            "time_outs": truncated.to(self.device),
            "log": {f"Gate3/{k}": torch.tensor(v, dtype=torch.float32, device=self.device) for k, v in step_log.items()},
            "termination_reasons": reasons,
            "completed_episode_count": len(self.completed_episodes),
        }
        self._obs = self._build_obs(self._measure_current)
        return self._obs, total.detach(), done_l, extras


__all__ = ["ResidualVectorEnv", "both_feet_bottom_hull"]
