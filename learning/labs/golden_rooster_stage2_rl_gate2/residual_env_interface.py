#!/usr/bin/env python3
"""Gate 2 pure composition interface (no PPO/trainer/physics loop).

Connects the audited pieces for a future residual PPO environment:
  measurement + phase/step -> actor 59D / critic 78D observations
  residual_raw_action -> ResidualAdj6BatchController -> raw action + audit logs
Reward components, termination evaluator and evaluator remain independently
callable (see rewards.py / terminations.py / evaluator.py).
"""
from __future__ import annotations

from typing import Any

import torch

import observations as O
import residual_controller as RC


def augment_measurement_for_gate2(env, robot, measure: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow-copied measurement with IMU gravity/base vel fields.

    Gate 1's ``_measure`` does not include ``projected_gravity`` or
    ``root_link_vel_w``; this helper only adds deployable IMU gravity and base
    linear velocity for the observation contract. It never strips fields.
    """
    m = dict(measure)
    try:
        m["projected_gravity"] = robot.data.projected_gravity_b[:, :3].float()
    except Exception:
        # fallback from root quaternion: body-frame projected gravity
        quat = robot.data.root_link_quat_w[:, :4].float()
        # mjlab convention: projected_gravity_b = R(q)^T * [0,0,-1] (w,x,y,z)
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        # rotate inverse gravity [0,0,-1] into body frame
        vx = torch.zeros_like(w)
        vy = torch.zeros_like(w)
        vz = -torch.ones_like(w)
        # quat_apply_inverse(q, v): rotate by conjugate
        qw, qx, qy, qz = w, -x, -y, -z
        tx = 2.0 * (qy * vz - qz * vy)
        ty = 2.0 * (qz * vx - qx * vz)
        tz = 2.0 * (qx * vy - qy * vx)
        rx = vx + qw * tx + (qy * tz - qz * ty)
        ry = vy + qw * ty + (qz * tx - qx * tz)
        rz = vz + qw * tz + (qx * ty - qy * tx)
        m["projected_gravity"] = torch.stack([rx, ry, rz], dim=1)
    if "base_lin_vel" not in m:
        try:
            m["base_lin_vel"] = robot.data.root_link_vel_w[:, :3].float()
        except Exception:
            try:
                m["base_lin_vel"] = robot.data.root_com_vel_w[:, :3].float()
            except Exception:
                pass
    return m


class ResidualEnvInterface:
    """Stateless glue around ResidualAdj6BatchController + observation builders."""

    def __init__(self, env, args, ref=None):
        self.env = env
        self.controller = RC.ResidualAdj6BatchController(env, args, ref=ref)
        self.ref = self.controller.ref
        self.device = self.controller.device
        self.n = self.controller.num_envs
        self.robot = env.scene["robot"]
        self.action_names = self.controller.action_names
        self.home_joint_pos = self.controller.home_row.unsqueeze(0).expand(self.n, -1).clone()
        self.last_residual = torch.zeros((self.n, 14), dtype=torch.float32, device=self.device)
        self.step_count = torch.zeros(self.n, dtype=torch.long, device=self.device)

    def current_phase_info(self):
        """Return phase_ids, sA, sB, phase_names for the next compute_action."""
        L = len(self.ref.schedule_phases)
        idx = torch.clamp(self.controller.step_idx, max=L - 1)
        phase_ids = self.controller._phase_table[idx]
        sA = self.controller._sa_table[idx]
        sB = self.controller._sb_table[idx]
        names = [self.ref.schedule_phases[int(i)] for i in idx.detach().cpu()]
        return phase_ids, sA, sB, names

    def actor_observation(self, measure: dict[str, Any], *, encoder_bias: torch.Tensor | None = None) -> torch.Tensor:
        p, sA, sB, _ = self.current_phase_info()
        if encoder_bias is None:
            encoder_bias = self.robot.data.encoder_bias[:, self.controller.target_ids].float().to(self.device)
        m = augment_measurement_for_gate2(self.env, self.robot, measure)
        return O.build_actor_observation(
            m,
            p,
            sA,
            sB,
            self.last_residual,
            self.home_joint_pos,
            encoder_bias=encoder_bias,
            device=self.device,
        )

    def critic_observation(
        self,
        measure: dict[str, Any],
        *,
        weight_n: float = 7.6551,
        home_com: torch.Tensor | None = None,
    ) -> torch.Tensor:
        actor = self.actor_observation(measure)
        m = augment_measurement_for_gate2(self.env, self.robot, measure)
        priv = O.build_privileged_observation(m, weight_n=weight_n, home_com=home_com, device=self.device)
        return O.build_critic_observation(actor, priv)

    def compute_action(self, measure: dict[str, Any], residual_raw_action: torch.Tensor | None = None) -> dict[str, Any]:
        out = self.controller.compute_step(measure, residual_raw_action)
        self.last_residual = out["residual_clipped_action"].detach().clone()
        self.step_count = self.step_count + 1
        return out

    def reset(self, env_ids=None) -> None:
        self.controller.reset(env_ids)
        if env_ids is None:
            self.last_residual.zero_()
            self.step_count.zero_()
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
            self.last_residual[ids] = 0.0
            self.step_count[ids] = 0


__all__ = ["augment_measurement_for_gate2", "ResidualEnvInterface"]
