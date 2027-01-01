import csv, json, numpy as np
from pathlib import Path
run=Path(__file__).resolve().parent/"runs/flat_cand2_tune1_detail"
rows=list(csv.DictReader(open(run/"metrics.csv")))
# find initial com at first init? HOME before loop in config? compute initial site coordinates from init phase first row? slip already relative initial
phases=[]
for r in rows:
    if not phases or phases[-1]!=r["phase"]: phases.append(r["phase"])
def f(r,k): return float(r[k])
print("=== per-phase summary ===")
prev_end=None
for ph in phases:
    rr=[r for r in rows if r["phase"]==ph]
    first,last=rr[0],rr[-1]
    def range_k(k): return (min(f(r,k) for r in rr), max(f(r,k) for r in rr), float(np.mean([f(r,k) for r in rr])))
    print(f"\n[{ph}] steps {first['step']}-{last['step']} n={len(rr)}")
    print("  com x start/end/mean/min/max mm",first["com_x_mm"],last["com_x_mm"],*(round(x,2) for x in range_k("com_x_mm")))
    print("  com y start/end/mean mm",first["com_y_mm"],last["com_y_mm"],round(float(np.mean([f(r,'com_y_mm') for r in rr])),2),"margin mean/min/max",round(float(np.mean([f(r,'com_margin_left_mm') for r in rr])),2),round(min(f(r,'com_margin_left_mm') for r in rr),2),round(max(f(r,'com_margin_left_mm') for r in rr),2))
    print("  roll mean/min/max",round(float(np.mean([f(r,'roll') for r in rr])),2),round(min(f(r,'roll') for r in rr),2),round(max(f(r,'roll') for r in rr),2),"pitch",round(float(np.mean([f(r,'pitch') for r in rr])),2),round(min(f(r,'pitch') for r in rr),2),round(max(f(r,'pitch') for r in rr),2))
    print("  left force mean/min",round(float(np.mean([f(r,'left_fn') for r in rr])),2),round(min(f(r,'left_fn') for r in rr),2),"right force mean/min",round(float(np.mean([f(r,'right_fn') for r in rr])),2),round(min(f(r,'right_fn') for r in rr),2),"right_share mean",round(100*float(np.mean([f(r,'right_fn') for r in rr]))/7.6551,2))
    print("  right_cnt min/max",min(f(r,'right_cnt') for r in rr),max(f(r,'right_cnt') for r in rr),"left_cnt min",min(f(r,'left_cnt') for r in rr),"other_max",max(f(r,'other_cnt') for r in rr),"self_max",max(f(r,'self_found') for r in rr))
    print("  slip L start/end/max",first["lslip"],last["lslip"],max(f(r,"lslip") for r in rr),"R start/end/max",first["rslip"],last["rslip"],max(f(r,"rslip") for r in rr))
    print("  lhr des/act/err mean",round(float(np.mean([f(r,'des_left_hip_roll') for r in rr])),4),round(float(np.mean([f(r,'act_left_hip_roll') for r in rr])),4),round(float(np.mean([f(r,'err_left_hip_roll') for r in rr])),4),"lhr soft mean/min",round(float(np.mean([f(r,'left_hip_roll_soft') for r in rr])),4),round(min(f(r,'left_hip_roll_soft') for r in rr),4))
    errs=[np.mean([abs(f(r,f"err_{j}")) for r in rr]) for j in ("left_hip_yaw","left_hip_roll","left_hip_pitch","left_knee","left_ankle","right_hip_yaw","right_hip_roll","right_hip_pitch","right_knee","right_ankle")]
    names=["Lhy","Lhr","Lhp","Lk","La","Rhy","Rhr","Rhp","Rk","Ra"]
    print("  mean abs err per leg:",{n:round(e,3) for n,e in zip(names,errs)}, "max_abs",round(max(abs(f(r,f'err_{j}')) for r in rr for j in ["left_hip_yaw","left_hip_roll","left_hip_pitch","left_knee","left_ankle","right_hip_yaw","right_hip_roll","right_hip_pitch","right_knee","right_ankle"]),3))
    print("  max torque ratio",max(f(r,'max_ratio') for r in rr),"soft min",min(f(r,'soft_min') for r in rr))
# Slip detailed decomposition
print("\n=== SLIP DEFINITION / SENSITIVITY ===")
# initial site coordinates from first step init? slip relative HOME site; derive HOME coordinates from init? use first init row? slip in init row already nonzero at settle .4; not exact HOME; use known HOME site pos? better use step1 init row site? metrics doesn't include initial home site; but slip values relative init_left from env initial. We can get relative dx via right_site records: site positions in detail rows; first init row site is after 1 step; approximate.
for side in ("left","right"):
    print(side,"slip threshold sensitivity: max",max(f(r,f"{side[0]}slip") for r in rows))
    for thr in (2.5,5,7.5,10):
        over=[r for r in rows if f(r,f"{side[0]}slip")>thr]
        print(f"  >{thr}mm steps {len(over)}/{len(rows)} phases",sorted(set(r['phase'] for r in over)))
# right foot displacement per phase in world coordinates
print("\nRight foot site world deltas relative first init row:")
base=rows[0]
for ph in phases:
    rr=[r for r in rows if r["phase"]==ph]
    dx=f(rr[-1],"right_site_x_mm")-f(base,"right_site_x_mm"); dy=f(rr[-1],"right_site_y_mm")-f(base,"right_site_y_mm")
    dxL=f(rr[-1],"left_site_x_mm")-f(base,"left_site_x_mm"); dyL=f(rr[-1],"left_site_y_mm")-f(base,"left_site_y_mm")
    print(f"  {ph}: right end delta ({dx:+.2f},{dy:+.2f}) norm {np.hypot(dx,dy):.2f}mm; left end delta ({dxL:+.2f},{dyL:+.2f}) norm {np.hypot(dxL,dyL):.2f}mm")
# right foot movement during phases (incremental from phase start)
print("\nIncremental right foot movement within phase (max distance from phase start):")
for ph in phases:
    rr=[r for r in rows if r["phase"]==ph]
    sx,sy=f(rr[0],"right_site_x_mm"),f(rr[0],"right_site_y_mm")
    mx=max(np.hypot(f(r,"right_site_x_mm")-sx,f(r,"right_site_y_mm")-sy) for r in rr)
    lx,ly=f(rr[0],"left_site_x_mm"),f(rr[0],"left_site_y_mm")
    ml=max(np.hypot(f(r,"left_site_x_mm")-lx,f(r,"left_site_y_mm")-ly) for r in rr)
    print(f"  {ph}: right {mx:.2f}mm, left {ml:.2f}mm")
# return phase detail last 30 of center and A_return
print("\n=== RETURN / CENTER DETAIL ===")
for ph in ("A_hold2","A_return","center"):
    rr=[r for r in rows if r["phase"]==ph]
    print(ph,"first",{k:rr[0][k] for k in ("step","com_x_mm","com_y_mm","roll","pitch","err_left_hip_pitch","err_left_knee","err_left_ankle","act_left_hip_pitch","act_left_knee","act_left_ankle","err_right_hip_pitch","err_right_knee","err_right_ankle")})
    print("     last ",{k:rr[-1][k] for k in ("step","com_x_mm","com_y_mm","roll","pitch","err_left_hip_pitch","err_left_knee","err_left_ankle","act_left_hip_pitch","act_left_knee","act_left_ankle","err_right_hip_pitch","err_right_knee","err_right_ankle")})
# joint errors at end center
last=rows[-1]
print("\nEnd center leg errors (act-des):",{j:last[f"err_{j}"] for j in ["left_hip_yaw","left_hip_roll","left_hip_pitch","left_knee","left_ankle","right_hip_yaw","right_hip_roll","right_hip_pitch","right_knee","right_ankle"]})
print("End center act-des head:",{j:last[f"err_{j}"] for j in ["neck_pitch","head_pitch","head_yaw","head_roll"]})
print("Initial com? first row com x/y",rows[0]["com_x_mm"],rows[0]["com_y_mm"],"center end",rows[-1]["com_x_mm"],rows[-1]["com_y_mm"])
