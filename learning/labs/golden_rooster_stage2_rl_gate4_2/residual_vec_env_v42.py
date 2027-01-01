#!/usr/bin/env python3
"""Gate 4.2 independent ResidualVectorEnv integrating Gate4.1 reward_v1,
canonical contact-slot mask tracking and online 20-item terminal checklist.

Built on read-only Gate2/Gate3 frozen interfaces (controller injection position,
observations, terminations, physics env, auto-reset contract unchanged). Does
NOT import/use old Gate2/3 reward computation for its reward; it calls frozen
Gate4.1 reward_v1.compute_components_v1. No PPO/optimizer code here.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import ConvexHull
from tensordict import TensorDict
from rsl_rl.env import VecEnv

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
GATE1 = LABS / "golden_rooster_stage2_rl"
GATE2 = LABS / "golden_rooster_stage2_rl_gate2"
GATE3 = LABS / "golden_rooster_stage2_rl_gate3"
GATE41 = LABS / "golden_rooster_stage2_rl_gate4_1"
for p in (str(HERE), str(GATE3), str(GATE41), str(GATE2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gate3_common as GC  # noqa: E402
import reward_v1 as NEW_REWARD  # noqa: E402
from contact_slots import ContactSlotTracker, SLOT_ID_LAYOUT  # noqa: E402
from terminal_checklist import (  # noqa: E402
    CHECKLIST_KEYS, TerminalChecklistAccumulator, checks_all_true,
)

RC, OBS, TERM, EU, REI = GC.RC, GC.OBS, GC.TERM, GC.EU, GC.REI
sf = EU.sf
NUM_PHASES = GC.NUM_PHASES
PHASE_ID = GC.PHASE_ID
NUM_JOINTS = GC.NUM_JOINTS


def _convex_hull_equations(points_2d: np.ndarray):
    pts = np.asarray(points_2d, dtype=np.float64)
    h = ConvexHull(pts)
    return pts[h.vertices], h


def both_feet_bottom_hull(ref):
    """Static double-support support polygon at HOME from both foot bottom 1mm meshes."""
    import mujoco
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
            continue
        else:
            out[k] = v
    return out


class ResidualVectorEnvV42(VecEnv):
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
        if int(num_envs) <= 0 or int(num_envs) > 64:
            raise ValueError("Gate4.2 integration allows 1..64 envs explicitly")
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
            raise RuntimeError("Gate4.2 action/joint order mismatch with Gate2 observation contract")
        self.home_joint_pos = self.controller.home_row.unsqueeze(0).expand(self.num_envs, -1).clone()
        self.target_ids = self.controller.target_ids
        self.left_hull = EU.left_support_hull(self.ref)[1]
        self.double_hull = both_feet_bottom_hull(self.ref)[1]
        self.weight_n = float(np.sum(self.env.sim.mj_model.body_mass)) * 9.81
        self.max_episode_length = int(self.r_cfg.get("max_episode_steps", 780))
        self.num_actions = GC.NUM_JOINTS
        self.action_clip = float(self.r_cfg.get("action_clip", 1.0))
        self._global_step = 0
        self._lhr_idx = self.controller.action_names.index("left_hip_roll")
        self._lhr_entity_idx = int(self.controller.entity_idx_t[self._lhr_idx].item())

        raw0 = sf._measure(self.env, self.robot, self.geom, prev_com=None)
        self.init_left_sites = raw0["left_site_pos"][:, :2].detach().float().clone().to(self.device)
        self.init_right_sites = raw0["right_site_pos"][:, :2].detach().float().clone().to(self.device)
        self.home_com = raw0["com"][:, :3].detach().float().clone().to(self.device)
        self.episode_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.last_residual = torch.zeros((self.num_envs, NUM_JOINTS), dtype=torch.float32, device=self.device)
        self.roll_buf = torch.zeros((self.num_envs, 10), dtype=torch.float32, device=self.device)
        self.roll_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.just_reset_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.contact_tracker = ContactSlotTracker(
            self.env.sim.mj_model, self.num_envs, self.device, weight_n=self.weight_n
        )
        self.terminal_acc = TerminalChecklistAccumulator(
            self.num_envs, self.device, weight_n=self.weight_n, max_steps=self.max_episode_length
        )
        self._measure_current = self._augment_measure(raw0)
        self._prev_measure_term = _clone_measure(self._measure_current)
        self.terminal_acc.reset_envs(
            init_com_x=self.home_com[:, 0] * 1000.0, init_com_y=self.home_com[:, 1] * 1000.0
        )
        self.contact_tracker.reset()
        self._obs = self._build_obs(self._measure_current)
        self.last_step_log: dict[str, Any] = {}
        self.last_step_diag: dict[str, Any] = {}
        self.last_termination_reasons: list[list[str]] = [[] for _ in range(self.num_envs)]
        self.completed_episodes: list[dict[str, Any]] = []
        self._init_episode_accumulators()
        self.env_metadata = {
            "gate": "Gate 4.2 integrated ResidualVectorEnv (reward_v1 + canonical contact slots + online terminal checklist)",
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
            "weight_n_reward_v1_default": NEW_REWARD.WEIGHT_N_DEFAULT,
            "right_load_bw_pct_formula": "100 * right_fn_newtons / weight_n where weight_n=sum(body_mass)*9.81",
            "weight_n_diff_rel": abs(self.weight_n - NEW_REWARD.WEIGHT_N_DEFAULT) / NEW_REWARD.WEIGHT_N_DEFAULT,
            "actor_obs_dim": OBS.ACTOR_DIM,
            "critic_obs_dim": OBS.CRITIC_DIM,
            "action_dim": self.num_actions,
            "residual_scale_rad": float(self.r_cfg.get("residual_scale_rad", 0.01)),
            "action_clip": self.action_clip,
            "reward_module": str(GATE41 / "reward_v1.py"),
            "reward_module_sha256": GC.sha256_file(GATE41 / "reward_v1.py"),
            "contact_slot_layout": SLOT_ID_LAYOUT,
            "contact_slot_geom_ids": dict(self.contact_tracker.geom_ids),
            "terminal_checklist_keys": list(CHECKLIST_KEYS),
            "gate4_frozen_controller_injection": "controller.compute_step(measure, residual_u) -> raw action; env.step unchanged",
        }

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
        self.ep_slot_invalid_steps = torch.zeros(n, dtype=torch.long, device=d)
        self.ep_contact_starts = torch.zeros((n, 2), dtype=torch.long, device=d)
        self.ep_contact_ends = torch.zeros((n, 2), dtype=torch.long, device=d)
        self.ep_contact_switches = torch.zeros((n, 2), dtype=torch.long, device=d)
        self.ep_reimpacts = torch.zeros((n, 2), dtype=torch.long, device=d)
        self.ep_slot_mask_last = torch.zeros((n, 2), dtype=torch.long, device=d)
        self.ep_gate_true_steps = torch.zeros(n, dtype=torch.long, device=d)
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
            measure, p, sA, sB, self.last_residual, self.home_joint_pos,
            encoder_bias=encoder_bias, device=self.device,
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
                if not isinstance(out[k], torch.Tensor):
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
        ids = env_ids.to(self.device).long().reshape(-1)
        if ids.numel() == 0:
            return nxt_aug, torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.env.reset(env_ids=ids)
        EU.write_home_subset(self.env, self.robot, self.ref, self.entity_names, ids)
        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        self.env.sim.sense()
        reset_raw = sf._measure(self.env, self.robot, self.geom, prev_com=None)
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
        self.contact_tracker.reset(ids)
        self.terminal_acc.reset_envs(
            ids,
            init_com_x=self.home_com[ids, 0] * 1000.0,
            init_com_y=self.home_com[ids, 1] * 1000.0,
        )
        for name in (
            "ep_len", "ep_reward", "ep_load_sum", "ep_b_hold_steps", "ep_load_max",
            "ep_roll10_max", "ep_steps_gt15", "ep_com_sum", "ep_slip_l_max",
            "ep_slip_r_max", "ep_torque_max", "ep_sat99_sum", "ep_resid_mag_sum",
            "ep_resid_mag_max", "ep_smooth_sum", "ep_smooth_steps", "ep_slot_invalid_steps",
            "ep_gate_true_steps",
        ):
            getattr(self, name)[ids] = 0
        self.ep_contact_starts[ids] = 0
        self.ep_contact_ends[ids] = 0
        self.ep_contact_switches[ids] = 0
        self.ep_reimpacts[ids] = 0
        self.ep_slot_mask_last[ids] = 0
        self.ep_com_min[ids] = float("inf")
        self.ep_soft_min[ids] = float("inf")
        for k in self.ep_comp_sums:
            self.ep_comp_sums[k][ids] = 0.0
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
        self.contact_tracker.reset()
        self.terminal_acc.reset_envs(
            init_com_x=self.home_com[:, 0] * 1000.0,
            init_com_y=self.home_com[:, 1] * 1000.0,
        )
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
            raise ValueError("non-finite residual action received; stopping (Gate4.2 safety check)")
        residual_u = torch.clamp(raw_actions_in, -self.action_clip, self.action_clip)
        saturated = (raw_actions_in.abs() > self.action_clip).float().mean(dim=1)
        residual_delta_q = residual_u * float(self.r_cfg.get("residual_scale_rad", 0.01))

        reset_mask_before = self.just_reset_mask.clone()
        prev_measure = self._measure_current
        out = self.controller.compute_step(prev_measure, residual_u)
        raw_action = out["raw_action"]
        self.env.step(raw_action)
        self._global_step += 1
        self.episode_step = self.episode_step + 1
        nxt_raw = sf._measure(self.env, self.robot, self.geom, prev_com=prev_measure["com"])
        nxt_aug = self._augment_measure(nxt_raw)
        p = out["phase_id"]
        term = TERM.evaluate_terminations(
            nxt_aug, phase_ids=p, step=2, prev_measure=self._prev_measure_term, weight_n=self.weight_n
        )
        safety = {k: v.bool().clone() for k, v in term["safety"].items()}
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

        # ---- physical inputs for reward v1 ----
        right_fn = nxt_aug["right_fn"]
        left_fn = nxt_aug["left_fn"]
        L = NEW_REWARD.right_load_bw_pct(right_fn, self.weight_n)
        bhold = p == PHASE_ID["B_hold"]
        roll_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if bool(bhold.any()):
            idx_b = bhold.nonzero(as_tuple=False).squeeze(-1)
            self.roll_buf[idx_b, :-1] = self.roll_buf[idx_b, 1:].clone()
            self.roll_buf[idx_b, -1] = L[idx_b]
            self.roll_count[idx_b] += 1
            roll_valid = bhold & (self.roll_count >= 10)
        lslip = nxt_aug["lslip_mm"]
        rslip = nxt_aug["rslip_mm"]
        rpy = torch.as_tensor(nxt_aug["rpy_deg"], dtype=torch.float32, device=self.device)
        roll_deg, pitch_deg = rpy[:, 0], rpy[:, 1]
        tilt_deg = torch.rad2deg(torch.acos(torch.clamp(torch.cos(torch.deg2rad(roll_deg)) * torch.cos(torch.deg2rad(pitch_deg)), -1.0, 1.0)))
        left_min_z_mm = nxt_aug["left_min_z"] * 1000.0
        right_min_z_mm = nxt_aug["right_min_z"] * 1000.0
        com_x_mm = nxt_aug["com"][:, 0] * 1000.0
        com_y_mm = nxt_aug["com"][:, 1] * 1000.0
        home_x_mm = self.home_com[:, 0] * 1000.0
        home_y_mm = self.home_com[:, 1] * 1000.0

        # ---- contact slot canonical masks + events ----
        first_step_mask = self.episode_step == 1
        slot = self.contact_tracker.observe(
            self.env,
            left_count=nxt_aug["left_count"],
            right_count=nxt_aug["right_count"],
            left_fn=left_fn,
            right_fn=right_fn,
            prev_left_count=prev_measure["left_count"],
            prev_right_count=prev_measure["right_count"],
            prev_left_fn=prev_measure["left_fn"],
            prev_right_fn=prev_measure["right_fn"],
            first_step_mask=first_step_mask,
            reset_mask=reset_mask_before,
        )
        acq = first_step_mask | reset_mask_before | slot["initial_acquisition"]
        slot_valid = slot["slot_valid"]
        # Fail-closed gate masks: invalid slots deliberately mismatch prev/current so gate=False
        neg2 = torch.full_like(slot["left_mask"], -2)
        neg1 = torch.full_like(slot["left_mask"], -1)
        gate_curr_l = torch.where(slot_valid, slot["left_mask"], neg2)
        gate_curr_r = torch.where(slot_valid, slot["right_mask"], neg2)
        gate_prev_l = torch.where(slot_valid, slot["prev_left_mask_for_gate"], neg1)
        gate_prev_r = torch.where(slot_valid, slot["prev_right_mask_for_gate"], neg1)
        gate_prev_lc = torch.where(acq, nxt_aug["left_count"], prev_measure["left_count"])
        gate_prev_rc = torch.where(acq, nxt_aug["right_count"], prev_measure["right_count"])
        gate_prev_lf = torch.where(acq, left_fn, prev_measure["left_fn"])
        gate_prev_rf = torch.where(acq, right_fn, prev_measure["right_fn"])
        # Gate4.1 reward_v1 is pure CPU-audited; frozen Gate4.1 posture refs are CPU tensors.
        # Integration adapter moves reward/gate inputs to CPU (no frozen file changes; numeric
        # branch identical to CPU unit tests), then returns outputs to env device.
        def _cpu(t):
            return t.detach().cpu() if isinstance(t, torch.Tensor) else t
        gate_info = NEW_REWARD.contact_quality_gate(
            left_count=_cpu(nxt_aug["left_count"]), right_count=_cpu(nxt_aug["right_count"]),
            left_min_z_mm=_cpu(left_min_z_mm), right_min_z_mm=_cpu(right_min_z_mm),
            left_fn_n=_cpu(left_fn), right_fn_n=_cpu(right_fn),
            prev_left_count=_cpu(gate_prev_lc), prev_right_count=_cpu(gate_prev_rc),
            prev_left_fn_n=_cpu(gate_prev_lf), prev_right_fn_n=_cpu(gate_prev_rf),
            left_slot_mask=_cpu(gate_curr_l), right_slot_mask=_cpu(gate_curr_r),
            prev_left_slot_mask=_cpu(gate_prev_l), prev_right_slot_mask=_cpu(gate_prev_r),
            weight_n=self.weight_n, enforce_slot_stability=True,
        )
        gate_info = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in gate_info.items()}
        contact_gate = gate_info["gate"] & slot_valid

        # ---- terminal checklist online accumulator (all 20 items) ----
        qact = nxt_aug["joint_pos"][:, self._lhr_entity_idx]
        lhr_soft = torch.minimum(qact - self.controller.soft_lo[self._lhr_idx], self.controller.soft_hi[self._lhr_idx] - qact)
        finite_step = (
            torch.isfinite(nxt_aug["com"]).all(dim=1)
            & torch.isfinite(rpy).all(dim=1)
            & torch.isfinite(nxt_aug["joint_pos"]).all(dim=1)
            & torch.isfinite(nxt_aug["joint_vel"]).all(dim=1)
        )
        term_values = self.terminal_acc.update(
            phase_ids=p, com_x_mm=com_x_mm, com_y_mm=com_y_mm,
            roll_deg=roll_deg, pitch_deg=pitch_deg, tilt_deg=tilt_deg,
            left_fn=left_fn, right_fn=right_fn,
            left_cnt=nxt_aug["left_count"], right_cnt=nxt_aug["right_count"],
            com_margin_left_mm=nxt_aug["com_margin_left_mm"],
            soft_min_rad=nxt_aug["soft_min_margin"], lhr_soft_rad=lhr_soft,
            phys_min_rad=nxt_aug["joint_min_margin"],
            max_torque_ratio=nxt_aug["actuator_max_ratio"],
            sat99_count=nxt_aug["actuator_sat99"],
            other_count=nxt_aug["other_count"],
            self_collision=nxt_aug["self_collision_found"],
            lslip_mm=lslip, rslip_mm=rslip, finite_step=finite_step,
            b_hold_id=PHASE_ID["B_hold"],
        )
        term_checks = self.terminal_acc.get_checks(terminated=terminated, truncated=truncated)
        term_pass_all = checks_all_true(term_checks)
        is_terminal = truncated & (~safety_terminated)

        # ---- Gate4.1 reward_v1 components (pure CPU reward adapter) ----
        comps_all_cpu = NEW_REWARD.compute_components_v1(
            phase_ids=_cpu(p),
            left_fn_n=_cpu(left_fn), right_fn_n=_cpu(right_fn),
            com_margin_left_mm=_cpu(nxt_aug["com_margin_left_mm"]),
            com_x_mm=_cpu(com_x_mm), com_y_mm=_cpu(com_y_mm),
            home_com_x_mm=_cpu(home_x_mm), home_com_y_mm=_cpu(home_y_mm),
            roll_deg=_cpu(roll_deg), pitch_deg=_cpu(pitch_deg),
            ang_vel_xy=_cpu(nxt_aug["ang_vel_b"][:, :2]),
            soft_margin_rad=_cpu(nxt_aug["soft_margin_per_joint"]),
            lslip_mm=_cpu(lslip), rslip_mm=_cpu(rslip),
            max_torque_ratio=_cpu(nxt_aug["actuator_max_ratio"]),
            sat99=_cpu(nxt_aug["actuator_sat99"]),
            prev_residual_u=_cpu(self.last_residual),
            curr_residual_u=_cpu(out["residual_clipped_action"]),
            left_count=_cpu(nxt_aug["left_count"]), right_count=_cpu(nxt_aug["right_count"]),
            left_min_z_mm=_cpu(left_min_z_mm), right_min_z_mm=_cpu(right_min_z_mm),
            prev_left_count=_cpu(gate_prev_lc), prev_right_count=_cpu(gate_prev_rc),
            prev_left_fn_n=_cpu(gate_prev_lf), prev_right_fn_n=_cpu(gate_prev_rf),
            left_slot_mask=_cpu(gate_curr_l), right_slot_mask=_cpu(gate_curr_r),
            prev_left_slot_mask=_cpu(gate_prev_l), prev_right_slot_mask=_cpu(gate_prev_r),
            safe_mask=_cpu(safe_mask), is_terminal=_cpu(is_terminal),
            terminal_checks_pass=_cpu(term_pass_all),
            rolling10_window_bw=_cpu(self.roll_buf),
            rolling10_complete_mask=_cpu(roll_valid),
            enforce_slot_stability=True, weight_n=self.weight_n,
        )
        comps = {k: v.to(self.device) for k, v in comps_all_cpu.items() if k != "total"}
        total = comps_all_cpu["total"].to(self.device)
        comps_logged = comps

        resid_mag = out["residual_clipped_action"].abs().mean(dim=1)
        smooth_mag = (out["residual_clipped_action"] - self.last_residual).pow(2).mean(dim=1)

        # ---- episode accumulators ----
        self.ep_len = self.episode_step.clone()
        self.ep_reward = self.ep_reward + total.detach()
        for k, v in comps_logged.items():
            if k not in self.ep_comp_sums:
                self.ep_comp_sums[k] = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self.ep_comp_sums[k] = self.ep_comp_sums[k] + v.detach()
        self.ep_load_sum = self.ep_load_sum + torch.where(bhold, L, torch.zeros_like(L))
        self.ep_b_hold_steps = self.ep_b_hold_steps + bhold.long()
        self.ep_load_max = torch.maximum(self.ep_load_max, torch.where(bhold, L, torch.zeros_like(L)))
        self.ep_steps_gt15 = self.ep_steps_gt15 + (bhold & (L > 15.0)).long()
        self.ep_roll10_max = torch.maximum(
            self.ep_roll10_max,
            torch.where(roll_valid, self.roll_buf.mean(dim=1), torch.zeros_like(L)),
        )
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
        self.ep_slot_invalid_steps = self.ep_slot_invalid_steps + (~slot_valid).long()
        self.ep_contact_starts[:, 0] += slot["left_contact_start"].long()
        self.ep_contact_starts[:, 1] += slot["right_contact_start"].long()
        self.ep_contact_ends[:, 0] += slot["left_contact_end"].long()
        self.ep_contact_ends[:, 1] += slot["right_contact_end"].long()
        self.ep_contact_switches[:, 0] += slot["left_contact_switch"].long()
        self.ep_contact_switches[:, 1] += slot["right_contact_switch"].long()
        self.ep_reimpacts[:, 0] += slot["left_reimpact"].long()
        self.ep_reimpacts[:, 1] += slot["right_reimpact"].long()
        self.ep_slot_mask_last[:, 0] = slot["left_mask"]
        self.ep_slot_mask_last[:, 1] = slot["right_mask"]
        self.ep_gate_true_steps = self.ep_gate_true_steps + contact_gate.long()
        for i, rs in enumerate(reasons):
            if rs:
                self.ep_last_reason[i] = rs

        # ---- per-env/per-phase/per-step diagnostic record (numpy CPU) ----
        def np1(t):
            return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)

        diag: dict[str, Any] = {
            "env_id": np.arange(self.num_envs, dtype=np.int64),
            "step": self.episode_step.detach().cpu().numpy().astype(np.int64),
            "global_step": np.full(self.num_envs, self._global_step, dtype=np.int64),
            "phase": np.array([NEW_REWARD.PHASE_NAMES[int(i)] for i in p.detach().cpu()], dtype=object),
            "phase_id": p.detach().cpu().numpy().astype(np.int64),
            "right_load_bw_pct": np1(L),
            "left_fn_n": np1(left_fn),
            "right_fn_n": np1(right_fn),
            "left_contact_count": np1(nxt_aug["left_count"]),
            "right_contact_count": np1(nxt_aug["right_count"]),
            "left_min_z_mm": np1(left_min_z_mm),
            "right_min_z_mm": np1(right_min_z_mm),
            "com_x_mm": np1(com_x_mm),
            "com_y_mm": np1(com_y_mm),
            "home_com_x_mm": np1(home_x_mm),
            "home_com_y_mm": np1(home_y_mm),
            "init_com_x_mm": np1(home_x_mm),
            "init_com_y_mm": np1(home_y_mm),
            "com_margin_left_mm": np1(nxt_aug["com_margin_left_mm"]),
            "com_margin_double_mm": np1(nxt_aug["com_margin_double_mm"]),
            "roll_deg": np1(roll_deg),
            "pitch_deg": np1(pitch_deg),
            "tilt_deg": np1(tilt_deg),
            "lslip_mm": np1(lslip),
            "rslip_mm": np1(rslip),
            "max_torque_ratio": np1(nxt_aug["actuator_max_ratio"]),
            "sat99_count": np1(nxt_aug["actuator_sat99"]),
            "soft_min_rad": np1(nxt_aug["soft_min_margin"]),
            "left_hip_roll_soft_rad": np1(lhr_soft),
            "phys_min_rad": np1(nxt_aug["joint_min_margin"]),
            "other_contact_count": np1(nxt_aug["other_count"]),
            "self_collision_found": np1(nxt_aug["self_collision_found"]),
            "finite": finite_step.detach().cpu().numpy().astype(np.int64),
            "contact_gate": contact_gate.detach().cpu().numpy().astype(np.int64),
            "contact_gate_both_contact": gate_info["both_contact"].detach().cpu().numpy().astype(np.int64),
            "contact_gate_no_hover": gate_info["no_hover"].detach().cpu().numpy().astype(np.int64),
            "contact_gate_no_reimpact": gate_info["no_reimpact"].detach().cpu().numpy().astype(np.int64),
            "contact_gate_slot_stable": (gate_info["left_slot_stable"] & gate_info["right_slot_stable"]).detach().cpu().numpy().astype(np.int64),
            "slot_valid": slot_valid.detach().cpu().numpy().astype(np.int64),
            "slot_invalid_reason": slot["invalid_reason"].detach().cpu().numpy().astype(np.int64),
            "left_slot_mask": slot["left_mask"].detach().cpu().numpy().astype(np.int64),
            "right_slot_mask": slot["right_mask"].detach().cpu().numpy().astype(np.int64),
            "left_slot_mask_raw_prev": slot["prev_left_mask_for_gate"].detach().cpu().numpy().astype(np.int64),
            "right_slot_mask_raw_prev": slot["prev_right_mask_for_gate"].detach().cpu().numpy().astype(np.int64),
            "left_contact_start": slot["left_contact_start"].detach().cpu().numpy().astype(np.int64),
            "left_contact_end": slot["left_contact_end"].detach().cpu().numpy().astype(np.int64),
            "left_contact_switch": slot["left_contact_switch"].detach().cpu().numpy().astype(np.int64),
            "right_contact_start": slot["right_contact_start"].detach().cpu().numpy().astype(np.int64),
            "right_contact_end": slot["right_contact_end"].detach().cpu().numpy().astype(np.int64),
            "right_contact_switch": slot["right_contact_switch"].detach().cpu().numpy().astype(np.int64),
            "left_reimpact": slot["left_reimpact"].detach().cpu().numpy().astype(np.int64),
            "right_reimpact": slot["right_reimpact"].detach().cpu().numpy().astype(np.int64),
            "reimpact": slot["reimpact"].detach().cpu().numpy().astype(np.int64),
            "contact_start": slot["contact_start"].detach().cpu().numpy().astype(np.int64),
            "contact_end": slot["contact_end"].detach().cpu().numpy().astype(np.int64),
            "contact_switch": slot["contact_switch"].detach().cpu().numpy().astype(np.int64),
            "left_sole_ground_raw_count": np1(slot["counts"][:, 0]),
            "right_sole_ground_raw_count": np1(slot["counts"][:, 4]),
            "residual_magnitude_mean": np1(resid_mag),
            "residual_delta_q_abs_mean": np1(residual_delta_q.abs().mean(dim=1)),
            "residual_smoothness_mag": np1(smooth_mag),
            "reward_total": np1(total),
            "terminated_safety": terminated.detach().cpu().numpy().astype(np.int64),
            "truncated_timeout": truncated.detach().cpu().numpy().astype(np.int64),
            "safe_mask": safe_mask.detach().cpu().numpy().astype(np.int64),
            "terminal_checks_all_pass": term_pass_all.detach().cpu().numpy().astype(np.int64),
            "terminal_step_count": term_values["step_count"].detach().cpu().numpy().astype(np.int64),
            "terminal_soft_min_whole": np1(term_values["soft_min_whole"]),
            "terminal_lhr_soft_min_hold": np1(term_values["lhr_soft_min_hold"]),
            "terminal_phys_min": np1(term_values["phys_min"]),
            "terminal_torque_max": np1(term_values["torque_max"]),
            "terminal_tilt_max": np1(term_values["tilt_max"]),
            "terminal_slip_left_max": np1(term_values["lslip_max"]),
            "terminal_slip_right_max": np1(term_values["rslip_max"]),
            "terminal_hold_steps": term_values["hold_steps"].detach().cpu().numpy().astype(np.int64),
            "terminal_hold_com_min": np1(term_values["hold_com_min"]),
            "terminal_hold_com_sum": np1(term_values["hold_com_sum"]),
        }
        for k, v in comps_logged.items():
            diag[f"reward_{k}"] = np1(v)
        self.last_step_diag = diag

        done_l = done.long()
        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            for e in done_ids.detach().cpu().tolist():
                bh = max(1, int(self.ep_b_hold_steps[e].item()))
                checks_e = {k: bool(term_checks[k][e].item()) for k in CHECKLIST_KEYS}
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
                    "soft_min_rad": float(self.ep_soft_min[e].item()),
                    "torque_ratio_max": float(self.ep_torque_max[e].item()),
                    "sat99_sum": float(self.ep_sat99_sum[e].item()),
                    "residual_magnitude_mean": float((self.ep_resid_mag_sum[e] / max(1, int(self.episode_step[e]))).item()),
                    "residual_magnitude_max": float(self.ep_resid_mag_max[e].item()),
                    "residual_smoothness_mean": float((self.ep_smooth_sum[e] / max(1, int(self.ep_smooth_steps[e]))).item()),
                    "termination_reasons": list(reasons[e]),
                    "slot_invalid_steps": int(self.ep_slot_invalid_steps[e].item()),
                    "contact_start_left": int(self.ep_contact_starts[e, 0].item()),
                    "contact_start_right": int(self.ep_contact_starts[e, 1].item()),
                    "contact_end_left": int(self.ep_contact_ends[e, 0].item()),
                    "contact_end_right": int(self.ep_contact_ends[e, 1].item()),
                    "contact_switch_left": int(self.ep_contact_switches[e, 0].item()),
                    "contact_switch_right": int(self.ep_contact_switches[e, 1].item()),
                    "reimpact_left": int(self.ep_reimpacts[e, 0].item()),
                    "reimpact_right": int(self.ep_reimpacts[e, 1].item()),
                    "slot_mask_last_left": int(self.ep_slot_mask_last[e, 0].item()),
                    "slot_mask_last_right": int(self.ep_slot_mask_last[e, 1].item()),
                    "contact_gate_true_steps": int(self.ep_gate_true_steps[e].item()),
                    "terminal_checks": checks_e,
                    "terminal_checks_pass": bool(all(checks_e.values())),
                    "terminal_checks_failed": [k for k in CHECKLIST_KEYS if not checks_e[k]],
                    "terminal_values": {
                        "initial_com_x_mm": float(self.terminal_acc.initial_com_x[e].item()),
                        "initial_com_y_mm": float(self.terminal_acc.initial_com_y[e].item()),
                        "final_com_x_mm": float(term_values["final_com_x"][e].item()),
                        "final_com_y_mm": float(term_values["final_com_y"][e].item()),
                        "final_roll_deg": float(term_values["final_roll"][e].item()),
                        "final_pitch_deg": float(term_values["final_pitch"][e].item()),
                        "final_left_fn_n": float(term_values["final_left_fn"][e].item()),
                        "final_right_fn_n": float(term_values["final_right_fn"][e].item()),
                        "soft_min_whole": float(term_values["soft_min_whole"][e].item()),
                        "soft_min_hold": float(term_values["soft_min_hold"][e].item()),
                        "lhr_soft_min_hold": float(term_values["lhr_soft_min_hold"][e].item()),
                        "phys_min": float(term_values["phys_min"][e].item()),
                        "torque_max": float(term_values["torque_max"][e].item()),
                        "tilt_max": float(term_values["tilt_max"][e].item()),
                        "slip_left_max": float(term_values["lslip_max"][e].item()),
                        "slip_right_max": float(term_values["rslip_max"][e].item()),
                        "hold_steps": int(term_values["hold_steps"][e].item()),
                        "hold_com_min": float(term_values["hold_com_min"][e].item()),
                        "hold_com_sum": float(term_values["hold_com_sum"][e].item()),
                    },
                }
                for k, v in self.ep_comp_sums.items():
                    ep[f"reward_{k}"] = float(v[e].item())
                self.completed_episodes.append(ep)

        # ---- capture pre-auto-reset physical state + control outputs (for equivalence audit) ----
        def _data_clone(name):
            try:
                v = getattr(self.env.sim.data, name)
                t = getattr(v, "_tensor", v)
                if isinstance(t, torch.Tensor):
                    return t.detach().clone()
            except Exception:
                pass
            return None
        rec = {
            "qpos": _data_clone("qpos"),
            "qvel": _data_clone("qvel"),
            "raw_action": out["raw_action"].detach().clone(),
            "q_des_base": out["q_des_base"].detach().clone(),
            "q_after_safety_clip": out["q_after_safety_clip"].detach().clone(),
            "q_des_final": out["q_des_final"].detach().clone(),
            "residual_clipped_action": out["residual_clipped_action"].detach().clone(),
            "left_fn": left_fn.detach().clone(),
            "right_fn": right_fn.detach().clone(),
            "com": nxt_aug["com"].detach().clone(),
            "rpy_deg": rpy.detach().clone(),
            "joint_pos": nxt_aug["joint_pos"].detach().clone(),
            "joint_vel": nxt_aug["joint_vel"].detach().clone(),
            "root_pos": nxt_aug["root_pos"].detach().clone(),
            "root_quat": nxt_aug["root_quat"].detach().clone(),
            "ang_vel_b": nxt_aug["ang_vel_b"].detach().clone(),
            "left_site_pos": nxt_aug["left_site_pos"].detach().clone(),
            "right_site_pos": nxt_aug["right_site_pos"].detach().clone(),
            "soft_min_margin": nxt_aug["soft_min_margin"].detach().clone(),
            "joint_min_margin": nxt_aug["joint_min_margin"].detach().clone(),
            "actuator_max_ratio": nxt_aug["actuator_max_ratio"].detach().clone(),
            "left_count": nxt_aug["left_count"].detach().clone(),
            "right_count": nxt_aug["right_count"].detach().clone(),
        }
        self.last_step_record = rec
        # ---- update last residual + auto-reset ----
        self.last_residual = torch.where(
            done.unsqueeze(1), torch.zeros_like(out["residual_clipped_action"]), out["residual_clipped_action"].detach()
        ).clone()
        if done_ids.numel() > 0:
            merged, _ = self._reset_envs(done_ids, nxt_aug)
            self._measure_current = merged
            self._prev_measure_term = _clone_measure(merged)
            self.just_reset_mask = done.clone()
        else:
            self._measure_current = nxt_aug
            self._prev_measure_term = _clone_measure(nxt_aug)
            self.just_reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # ---- per-step aggregate log (keep Gate3-compatible fields) ----
        step_log: dict[str, float] = {
            "global_step": float(self._global_step),
            "right_load_bw_mean": float(L.mean().item()),
            "right_load_bw_max": float(L.max().item()),
            "single_step_peak": float(torch.where(bhold, L, torch.zeros_like(L)).max().item()),
            "rolling10_peak": float(torch.where(roll_valid, self.roll_buf.mean(dim=1), torch.zeros_like(L)).max().item()),
            "steps_gt15_count": float((bhold & (L > 15.0)).sum().item()),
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
            "contact_gate_true_count": float(contact_gate.sum().item()),
            "slot_valid_count": float(slot_valid.sum().item()),
            "slot_invalid_count": float((~slot_valid).sum().item()),
            "contact_start_count": float(slot["contact_start"].sum().item()),
            "contact_end_count": float(slot["contact_end"].sum().item()),
            "contact_switch_count": float(slot["contact_switch"].sum().item()),
            "reimpact_count": float(slot["reimpact"].sum().item()),
        }
        for k, v in comps_logged.items():
            step_log[f"reward_{k}_mean"] = float(v.mean().item())
        for r in reason_names:
            step_log[f"term_{r}_count"] = float(safety[r].sum().item())
        step_log["term_time_out_780_count"] = float(truncated.sum().item())
        self.last_step_log = step_log
        extras = {
            "time_outs": truncated.to(self.device),
            "log": {f"Gate42/{k}": torch.tensor(v, dtype=torch.float32, device=self.device) for k, v in step_log.items()},
            "termination_reasons": reasons,
            "completed_episode_count": len(self.completed_episodes),
            "contact_gate": contact_gate,
            "slot_valid": slot_valid,
        }
        self._obs = self._build_obs(self._measure_current)
        return self._obs, total.detach(), done_l, extras


__all__ = ["ResidualVectorEnvV42", "both_feet_bottom_hull"]
