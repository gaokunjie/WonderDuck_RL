"""Phase-level diagnostics, threshold sensitivity and exploratory result classes.
Official acceptance checks are NOT modified; classes are exploratory labels only."""
import csv, json, glob
from pathlib import Path
import numpy as np

LAB = Path(__file__).resolve().parent
RUN = LAB / "runs/flat_cand2_tune1_detail"
rows = list(csv.DictReader(open(RUN / "metrics.csv")))
f = lambda r, k: float(r[k])
phases = []
for r in rows:
    if not phases or phases[-1] != r["phase"]: phases.append(r["phase"])

def phase_stats(rr):
    def stats(k):
        v = [f(r, k) for r in rr]
        return dict(mean=round(float(np.mean(v)), 3), min=round(float(np.min(v)), 3), max=round(float(np.max(v)), 3),
                    start=round(v[0], 3), end=round(v[-1], 3))
    leg = ["left_hip_yaw","left_hip_roll","left_hip_pitch","left_knee","left_ankle",
           "right_hip_yaw","right_hip_roll","right_hip_pitch","right_knee","right_ankle"]
    err = {j: round(float(np.mean([abs(f(r, "err_"+j)) for r in rr])), 4) for j in leg}
    return dict(
        steps=[int(rr[0]["step"]), int(rr[-1]["step"])], n=len(rr),
        com_y_mm=stats("com_y_mm"), com_x_mm=stats("com_x_mm"),
        com_margin_left_mm=stats("com_margin_left_mm"), roll_deg=stats("roll"), pitch_deg=stats("pitch"),
        left_fn_n=stats("left_fn"), right_fn_n=stats("right_fn"), right_share_pct=stats("right_share_pct"),
        right_cnt_min=min(f(r,"right_cnt") for r in rr), left_cnt_min=min(f(r,"left_cnt") for r in rr),
        right_z_mm_max=max(f(r,"right_z_mm") for r in rr),
        lslip_mm=stats("lslip"), rslip_mm=stats("rslip"),
        sag_min=min(f(r,"sag") for r in rr), sag_max=max(f(r,"sag") for r in rr),
        left_hip_roll_des=stats("des_left_hip_roll"), left_hip_roll_act=stats("act_left_hip_roll"),
        left_hip_roll_soft_margin=stats("left_hip_roll_soft"), soft_min=min(f(r,"soft_min") for r in rr),
        max_torque_ratio=max(f(r,"max_ratio") for r in rr),
        other_cnt_max=max(f(r,"other_cnt") for r in rr), self_found_max=max(f(r,"self_found") for r in rr),
        mean_abs_joint_err_rad=err,
        max_cmd_des_rad={j: round(max(f(r,"cmd_"+j)-f(r,"des_"+j) for r in rr),4) for j in leg},
        min_cmd_des_rad={j: round(min(f(r,"cmd_"+j)-f(r,"des_"+j) for r in rr),4) for j in leg},
    )

ph = {p: phase_stats([r for r in rows if r["phase"] == p]) for p in phases}
# slip peak events + vectors
base = rows[0]
def vec(r, side):
    return (f(r, side+"_site_x_mm") - f(base, side+"_site_x_mm"),
            f(r, side+"_site_y_mm") - f(base, side+"_site_y_mm"))
def slip_events(side):
    key = side[0] + "slip"
    peak = max(rows, key=lambda r: f(r, key))
    # peak in each phase
    per_phase = {}
    for p in phases:
        rr = [r for r in rows if r["phase"] == p]
        rp = max(rr, key=lambda r: f(r, key))
        per_phase[p] = dict(step=int(rp["step"]), slip_mm=f(rp,key), vec_xy_mm=[round(x,2) for x in vec(rp, side)],
                            left_fn=f(rp,"left_fn"), right_fn=f(rp,"right_fn"), pitch=f(rp,"pitch"), roll=f(rp,"roll"))
    # max per-step speed (mm/s)
    rates=[]
    prev=None
    for r in rows:
        d = vec(r, side)
        if prev is not None:
            rates.append((np.hypot(d[0]-prev[0], d[1]-prev[1])*50.0, int(r["step"]), r["phase"], d))
        prev=d
    rate=max(rates,key=lambda t:t[0])
    over5=[r for r in rows if f(r,key)>5.0]
    sep = side == "right"
    return dict(
        max_mm=f(peak,key), max_step=int(peak["step"]), max_phase=peak["phase"],
        max_vec_xy_mm=[round(x,2) for x in vec(peak, side)],
        max_row=dict(left_fn=f(peak,"left_fn"), right_fn=f(peak,"right_fn"),
                     left_cnt=f(peak,"left_cnt"), right_cnt=f(peak,"right_cnt"),
                     right_z_mm=f(peak,"right_z_mm"), pitch=f(peak,"pitch"), roll=f(peak,"roll")),
        per_phase=per_phase,
        max_step_speed_mm_per_s=round(rate[0],2), max_step_speed_step=rate[1], max_step_speed_phase=rate[2],
        steps_over_5mm=len(over5), phases_over_5mm=sorted(set(r["phase"] for r in over5)),
        steps_over_5mm_with_contact=sum(1 for r in over5 if (f(r,"right_cnt") if sep else f(r,"left_cnt"))>0),
        final_vec_xy_mm=[round(x,2) for x in vec(rows[-1], side)],
    )
slip = {side: slip_events(side) for side in ("left","right")}
# threshold sensitivity for slip using all official runs
def load_runs():
    out = {}
    for p in sorted(glob.glob(str(LAB.parent / "golden_rooster_stage2*/runs/**/summary.json"), recursive=True)):
        key = str(Path(p).parent.relative_to(LAB.parent))
        d = json.load(open(p))
        out[key] = d
    return out
runs = load_runs()

# Exploratory classification (official checks untouched)
SAFETY = ["no_other_body_ground_contact","no_self_collision_sensor","no_nan_or_nonfinite",
          "max_tilt_le_35deg","no_actuator_saturation_99","min_physical_margin_gt_0",
          "max_torque_ratio_le_0p30","return_center_both_feet_contact"]
def class_of(d):
    ch = d.get("checks", {}); ov = d.get("overall", {}); h = d.get("hold", {}); rc = d.get("return_center", {})
    if not ch: return "UNKNOWN", []
    if all(ch.values()): return "Strict PASS", []
    fails = [k for k, v in ch.items() if not v]
    # hard safety / fall
    hard = ([k for k in SAFETY if k in ch and not ch[k]])
    slip_l = ov.get("max_slip_left_mm", 0.0); slip_r = ov.get("max_slip_right_mm", 0.0)
    if max(slip_l, slip_r) > 20.0: hard.append("severe_slip_gt_20mm")
    if "hold_right_foot_in_contact_light" in ch and not ch["hold_right_foot_in_contact_light"]: hard.append("hold_right_foot_contact_fail")
    if hard: return "FAIL", hard
    # near pass numeric bands (exploratory, 2x transient/recovery + small hold/soft slack)
    lm1a_like = "hold_right_load_lt_50pct_bw" in ch
    hold_core_keys = ["hold_right_load_lt_50pct_bw","hold_left_is_primary_support_gt_50pct",
                      "hold_right_foot_in_contact_light"] if lm1a_like else ["hold_com_y_mean_ge_24mm"]
    hold_ok = all(ch.get(k, True) for k in hold_core_keys)
    if lm1a_like:
        cmean = h.get("com_margin_left_mm", {}).get("mean", -999)
        cmin = h.get("com_margin_left_mm", {}).get("min", -999)
        hold_ok = hold_ok and cmean >= 0.5 and cmin >= 0.0
    soft_vals = []
    for k in ("min_left_hip_roll_soft_margin_rad","min_soft_margin_rad"):
        if k in ov: soft_vals.append(ov[k])
    soft_min = min(soft_vals) if soft_vals else -999
    near = (hold_ok and soft_min >= -0.01 and max(slip_l, slip_r) <= 10.0
            and abs(rc.get("x_residual_mm", 999)) <= 4.0 and abs(rc.get("y_residual_mm", 999)) <= 4.0
            and abs(rc.get("end_roll_deg", 999)) <= 3.0 and abs(rc.get("end_pitch_deg", 999)) <= 3.0)
    if near: return "Near PASS", fails
    # physically feasible: no fall/hard safety, posture held and safe return upright
    if ch.get("return_center_both_feet_contact", True) and abs(rc.get("end_roll_deg", 99)) <= 5.0 and abs(rc.get("end_pitch_deg", 99)) <= 5.0:
        return "Physically feasible", fails
    return "FAIL", fails + ["return_not_upright_or_unstable"]

classes = {}
for k, d in runs.items():
    c, detail = class_of(d)
    classes[k] = dict(class_=c, failed_checks=[x for x,v in d.get("checks",{}).items() if not v],
                      detail=detail,
                      hold_margin_mean=d.get("hold",{}).get("com_margin_left_mm",{}).get("mean"),
                      max_slip=[d.get("overall",{}).get("max_slip_left_mm"), d.get("overall",{}).get("max_slip_right_mm")],
                      return_xy=[d.get("return_center",{}).get("x_residual_mm"), d.get("return_center",{}).get("y_residual_mm")])
from collections import Counter
print("Classes:", Counter(v["class_"] for v in classes.values()))
for c in ("Strict PASS","Near PASS","Physically feasible","FAIL"):
    print("\n##",c)
    for k,v in classes.items():
        if v["class_"]==c: print(" ",k, "fails=",v["failed_checks"][:6])

# sensitivity sweeps on official runs (incl flat_cand2 tune1) using overall slip/return
print("\nSlip threshold sweep (max of L/R slip <= T) among runs with no hard safety fail:")
base_safe = {k:v for k,v in runs.items() if not any(x in class_of(v)[1] for x in SAFETY)}
for T in (2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
    ok=[k for k,v in runs.items() if v["checks"] and v["overall"].get("max_slip_left_mm",999)<=T and v["overall"].get("max_slip_right_mm",999)<=T]
    print(f" T={T:4.1f}mm: {len(ok)} runs; flat_tune1={any("validate_flat_cand2_tune1" in x for x in ok)}")
print("Return residual sweep (both |x|,|y| <= T mm) among runs with no hard safety fail:")
for T in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0):
    ok=[k for k,v in runs.items() if v["checks"] and abs(v["return_center"].get("x_residual_mm",999))<=T and abs(v["return_center"].get("y_residual_mm",999))<=T]
    print(f" T={T:3.1f}mm: {len(ok)} runs; flat_tune1={any("validate_flat_cand2_tune1" in x for x in ok)}")
print("flat_tune1 residuals:", runs["golden_rooster_stage2_controller_search/runs/validate_flat_cand2_tune1"]["return_center"])
# center duration sensitivity from 3s run
c3 = None
try:
    c3 = json.load(open(LAB/"runs/flat_cand2_tune1_center3s/summary.json"))
except Exception as e:
    print("center3s summary missing", e)
out = dict(phase_summary=ph, slip_events=slip,
           classification=classes,
           center_duration_sensitivity={
               "1.0s": {k: runs["golden_rooster_stage2_controller_search/runs/validate_flat_cand2_tune1"]["return_center"][k]
                        for k in ("end_com_x_mm","end_com_y_mm","x_residual_mm","y_residual_mm","end_roll_deg","end_pitch_deg","end_left_fn_n","end_right_fn_n")},
               **({"3.0s": {k: c3["return_center"][k] for k in ("end_com_x_mm","end_com_y_mm","x_residual_mm","y_residual_mm","end_roll_deg","end_pitch_deg","end_left_fn_n","end_right_fn_n")}} if c3 else {})
           })
(LAB/"analysis_results.json").write_text(json.dumps(out, indent=2, default=str))
print("\nSaved", LAB/"analysis_results.json")
