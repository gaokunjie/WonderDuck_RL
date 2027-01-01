#!/usr/bin/env python3
"""Gate 2 observation contract tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import observations as obs_mod  # noqa: E402

OUT = WORK / "analysis/observation_test_summary.json"


def _measure(n=2, device="cpu"):
    g = torch.Generator().manual_seed(7)
    return {
        "ang_vel_b": torch.randn((n, 3), generator=g),
        "projected_gravity": torch.randn((n, 3), generator=g) * 0.2,
        "joint_pos": torch.randn((n, 14), generator=g) * 0.1,
        "joint_vel": torch.randn((n, 14), generator=g) * 0.5,
        # privileged keys that actor must entirely ignore
        "com": torch.randn((n, 3), generator=g) * 100.0,
        "com_vel_fd": torch.randn((n, 3), generator=g) * 10.0,
        "left_fn": torch.randn((n,), generator=g).abs() * 5.0,
        "right_fn": torch.randn((n,), generator=g).abs() * 3.0,
        "left_count": torch.ones((n,)),
        "right_count": torch.ones((n,)),
        "left_min_z": torch.randn((n,)) * 0.01,
        "left_upper_min_z": torch.randn((n,)) * 0.01,
        "right_min_z": torch.randn((n,)) * 0.01,
        "right_upper_min_z": torch.randn((n,)) * 0.01,
        "other_count": torch.zeros((n,)),
        "self_collision_found": torch.zeros((n,)),
        "base_lin_vel": torch.randn((n, 3), generator=g),
    }


def main():
    tests = {}
    # Dimension/content/name metadata
    specs = obs_mod.ACTOR_TERM_SPECS
    assert sum(x[1] for x in specs) == obs_mod.ACTOR_DIM == 59
    assert sum(x[1] for x in obs_mod.PRIVILEGED_SPECS) == obs_mod.PRIVILEGED_DIM == 19
    assert obs_mod.CRITIC_DIM == 78
    names = obs_mod.actor_names()
    assert len(names) == 59 and len(set(names)) == 59
    pnames = obs_mod.privileged_names()
    assert len(pnames) == 19
    tests["dimensions"] = {
        "actor_dim": obs_mod.ACTOR_DIM,
        "privileged_dim": obs_mod.PRIVILEGED_DIM,
        "critic_dim": obs_mod.CRITIC_DIM,
        "term_dims": {name: dim for name, dim, *_ in specs},
        "pass": True,
    }

    m = _measure(2)
    home = torch.linspace(-0.2, 0.2, 14)
    phase = torch.tensor([1, 4])
    sa = torch.tensor([0.25, 1.0])
    sb = torch.tensor([0.0, 0.75])
    u = torch.zeros((2, 14))
    u[1, :] = torch.tensor([-0.5, 0.2, 0.0, 1.0, -1.0, 0.3, 0.4, -0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.5])
    a = obs_mod.build_actor_observation(m, phase, sa, sb, u, home)
    assert a.shape == (2, 59)
    checks = {}
    checks["ang_vel_slice"] = torch.equal(a[:, 0:3], m["ang_vel_b"])
    checks["gravity_slice"] = torch.equal(a[:, 3:6], m["projected_gravity"])
    checks["joint_pos_rel_slice"] = torch.allclose(a[:, 6:20], m["joint_pos"] - home.unsqueeze(0))
    checks["joint_vel_slice"] = torch.equal(a[:, 20:34], m["joint_vel"])
    checks["last_residual_slice"] = torch.equal(a[:, 34:48], u)
    expected_ph = torch.nn.functional.one_hot(phase, 9).float()
    checks["phase_one_hot_slice"] = torch.equal(a[:, 48:57], expected_ph)
    checks["phase_sum_is_one"] = bool((a[:, 48:57].sum(dim=1) == 1.0).all())
    checks["sA_sB_slice"] = torch.equal(a[:, 57:59], torch.stack([sa, sb], dim=1))
    # encoder bias changes only joint_pos slice
    bias = torch.randn((2, 14)) * 0.01
    a_bias = obs_mod.build_actor_observation(m, phase, sa, sb, u, home, encoder_bias=bias)
    checks["encoder_bias_added_to_joint_pos"] = torch.allclose(
        a_bias[:, 6:20], (m["joint_pos"] + bias) - home.unsqueeze(0)
    )
    checks["encoder_bias_other_slices_unchanged"] = bool(
        torch.equal(a_bias[:, 0:6], a[:, 0:6])
        and torch.equal(a_bias[:, 20:], a[:, 20:])
    )

    # Strict separation: mutating privileged fields cannot change actor obs.
    m2 = dict(m)
    m2["com"] = m["com"] * -99.0 + 123.0
    m2["left_fn"] = torch.zeros_like(m["left_fn"])
    m2["right_fn"] = torch.ones_like(m["right_fn"]) * 999.0
    m2["left_min_z"] = torch.ones_like(m["left_min_z"]) * 0.7
    m2["other_count"] = torch.ones_like(m["other_count"]) * 3.0
    a2 = obs_mod.build_actor_observation(m2, phase, sa, sb, u, home)
    checks["actor_ignores_privileged_mutations"] = torch.equal(a, a2)
    # Privileged builder and critic separation
    priv = obs_mod.build_privileged_observation(m, weight_n=7.6551)
    assert priv.shape == (2, 19)
    crit = obs_mod.build_critic_observation(a, priv)
    assert crit.shape == (2, 78)
    checks["critic_equals_actor_plus_privileged"] = torch.equal(crit, torch.cat([a, priv], dim=1))
    checks["privileged_force_normalized_by_bw"] = torch.allclose(
        priv[:, 11:13], torch.stack([m["left_fn"], m["right_fn"]], dim=1) / 7.6551
    )
    # Validation errors
    errs = {}
    for label, fn in [
        ("last_residual_gt_1", lambda: obs_mod.build_actor_observation(m, phase, sa, sb, u * 2.0, home)),
        ("last_residual_nan", lambda: obs_mod.build_actor_observation(m, phase, sa, sb, torch.full((2, 14), float("nan")), home)),
        ("sA_out_of_range", lambda: obs_mod.build_actor_observation(m, phase, torch.tensor([1.2, 0.0]), sb, u, home)),
        ("phase_out_of_range", lambda: obs_mod.build_actor_observation(m, torch.tensor([0, 9]), sa, sb, u, home)),
        ("wrong_joint_dim", lambda: obs_mod.build_actor_observation({**m, "joint_pos": torch.zeros((2, 13))}, phase, sa, sb, u, home)),
    ]:
        try:
            fn()
            errs[label] = False
        except Exception:
            errs[label] = True
    checks["validation_errors_raised"] = all(errs.values())
    tests["content"] = {"checks": checks, "all_pass": bool(all(checks.values()))}

    summary = {
        "gate2_observation_tests": {
            "pass": bool(all(x["pass"] for x in tests.values() if "pass" in x) and tests["content"]["all_pass"]),
            "tests": tests,
            "actor_names": names,
            "privileged_names": pnames,
            "actor_terms": [{"name": n, "dim": d, "unit": u, "range": r, "source": s} for n, d, u, r, s in specs],
            "privileged_terms": [{"name": n, "dim": d, "unit": u, "range": r, "source": s} for n, d, u, r, s in obs_mod.PRIVILEGED_SPECS],
            "normalization": obs_mod.ACTOR_NORMALIZATION,
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"OBSERVATION_TESTS_PASS={summary['gate2_observation_tests']['pass']} out={OUT}")
    if not summary["gate2_observation_tests"]["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
