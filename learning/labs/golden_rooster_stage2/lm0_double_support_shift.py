import os, sys, math, json, time, argparse, csv
from pathlib import Path
import numpy as np, torch, mujoco
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]  # /home/kelly/WonderDuck_RL
SF_DIR=ROOT/"learning/labs/stage6_stance_left_feasibility"
sys.path.insert(0,str(SF_DIR))
import stance_feasibility as sf
from mjlab_microduck.wonderduck.robot.wonderduck_constants import WONDERDUCK_HOME_BASE_HEIGHT
from datetime import datetime

def build_ik():
    cpu_model,cpu_data=sf._load_cpu_model(); home_qpos=sf._read_home_qpos(cpu_model)
    JN=[mujoco.mj_id2name(cpu_model,mujoco.mjtObj.mjOBJ_JOINT,j) for j in range(cpu_model.njnt) if cpu_model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE]
    QA=np.array([cpu_model.jnt_qposadr[mujoco.mj_name2id(cpu_model,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in JN])
    RNG=np.array([cpu_model.jnt_range[mujoco.mj_name2id(cpu_model,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in JN])
    MID=(RNG[:,0]+RNG[:,1])/2; HALF=(RNG[:,1]-RNG[:,0])/2*0.9; SOFT=np.stack([MID-HALF,MID+HALF],1)
    HOMEJ=home_qpos[7:]; LEG10=np.r_[0:5,9:14]
    lf=mujoco.mj_name2id(cpu_model,mujoco.mjtObj.mjOBJ_BODY,"left_foot"); rf=mujoco.mj_name2id(cpu_model,mujoco.mjtObj.mjOBJ_BODY,"right_foot")
    q2R=lambda q: Rot.from_quat([q[1],q[2],q[3],q[0]]).as_matrix()
    def R2q(Rm):
        q=Rot.from_matrix(Rm).as_quat(); return [q[3],q[0],q[1],q[2]]
    cpu_data.qpos[:]=home_qpos; mujoco.mj_forward(cpu_model,cpu_data)
    lfp=cpu_data.xpos[lf].copy(); Rlf=q2R(cpu_data.xquat[lf]); rfp=cpu_data.xpos[rf].copy(); Rrf=q2R(cpu_data.xquat[rf])
    H10=HOMEJ[LEG10].copy(); lb=SOFT[LEG10,0]; ub=SOFT[LEG10,1]
    def pose(q10):
        cpu_data.qpos[:]=home_qpos; cpu_data.qpos[0:3]=0; cpu_data.qpos[3:7]=[1,0,0,0]
        cpu_data.qpos[QA[LEG10]]=q10; mujoco.mj_kinematics(cpu_model,cpu_data)
        prel=cpu_data.xpos[lf].copy(); Rrel=q2R(cpu_data.xquat[lf])
        Rb=Rlf@Rrel.T; pb=lfp-Rb@prel
        cpu_data.qpos[0:3]=pb; cpu_data.qpos[3:7]=R2q(Rb); mujoco.mj_forward(cpu_model,cpu_data)
        return pb,Rb
    def ik_res(x,ty,reg=0.05):
        q10=np.asarray(x); pose(q10)
        perr=cpu_data.xpos[rf]-rfp; Rerr=Rot.from_matrix(Rrf.T@q2R(cpu_data.xquat[rf])).as_rotvec()
        com=cpu_data.subtree_com[1]; pb,Rb=pose(q10); rpy=Rot.from_matrix(Rb).as_euler('xyz')
        return np.concatenate([perr*20,Rerr*2,[(com[1]-ty)*100],[rpy[1]*0.5,rpy[2]*0.5],(q10-H10)*reg])
    def profile(y_target,n=21):
        knots=[H10.copy()]; x0=H10.copy()
        for i in range(1,n):
            s=i/(n-1); ty=s*y_target
            r=least_squares(lambda x: ik_res(x,ty), x0, bounds=(lb,ub), xtol=1e-10,ftol=1e-10,gtol=1e-10,max_nfev=300)
            x0=r.x; knots.append(r.x.copy())
        return np.array(knots), pose
    return dict(JN=JN,HOMEJ=HOMEJ,LEG10=LEG10,SOFT=SOFT,home_qpos=home_qpos,cpu_model=cpu_model,cpu_data=cpu_data,profile=profile,pose=pose)

def run(args):
    run_dir=Path(args.out_dir).resolve() if args.out_dir else HERE/"runs"/f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_lm0_seed{args.seed}"
    run_dir.mkdir(parents=True,exist_ok=True)
    os.chdir(run_dir)
    ik=build_ik(); JN=ik["JN"]; HOMEJ=ik["HOMEJ"]; LEG10=ik["LEG10"]; SOFT=ik["SOFT"]
    profile,pose=ik["profile"](args.y_target)
    # profile endpoints / roll function
    roll_knots=[]
    for i in range(len(profile)):
        pb,Rb=pose(profile[i]); rp=Rot.from_matrix(Rb).as_euler('xyz',degrees=True); roll_knots.append(rp[0])
    y_knots=np.linspace(0,args.y_target,len(profile))
    def qff(s):
        s=float(np.clip(s,0,1)); idx=s*(len(profile)-1); i=int(math.floor(idx)); f=idx-i
        if i>=len(profile)-1: return profile[-1].copy(), roll_knots[-1]
        return profile[i]*(1-f)+profile[i+1]*f, roll_knots[i]*(1-f)+roll_knots[i+1]*f
    # env
    cfg,meta=sf.build_smoke_cfg(1,args.seed,friction=args.friction)
    device="cuda:0"; env=sf.ManagerBasedRlEnv(cfg=cfg,device=device)
    robot=env.scene["robot"]; at=env.action_manager.get_term("joint_pos"); action_names=list(at.target_names)
    entity_names=sf._entity_joint_order(env,robot); action_idx={n:i for i,n in enumerate(action_names)}; entity_idx={n:i for i,n in enumerate(entity_names)}
    off=at.offset; off_t=off[0] if off.ndim==2 else off
    home_row=off_t.clone().to(device)
    soft_lo_ent=robot.data.soft_joint_pos_limits[0,:,0].float().cpu().numpy(); soft_hi_ent=robot.data.soft_joint_pos_limits[0,:,1].float().cpu().numpy()
    soft_by_name={n:(float(soft_lo_ent[entity_idx[n]]),float(soft_hi_ent[entity_idx[n]])) for n in action_names}
    soft_lo=torch.tensor([soft_by_name[n][0] for n in action_names],dtype=torch.float32,device=device)
    soft_hi=torch.tensor([soft_by_name[n][1] for n in action_names],dtype=torch.float32,device=device)
    phys_lo=np.array([float(env.sim.mj_model.jnt_range[sf._find_id(env.sim.mj_model,mujoco.mjtObj.mjOBJ_JOINT,n),0]) for n in action_names])
    phys_hi=np.array([float(env.sim.mj_model.jnt_range[sf._find_id(env.sim.mj_model,mujoco.mjtObj.mjOBJ_JOINT,n),1]) for n in action_names])
    phys_lo_t=torch.tensor(phys_lo,dtype=torch.float32,device=device); phys_hi_t=torch.tensor(phys_hi,dtype=torch.float32,device=device)
    leg10_idx=[action_idx[JN[k]] for k in LEG10]
    idx_la=action_idx["left_ankle"]; idx_ra=action_idx["right_ankle"]; idx_lh=action_idx["left_hip_pitch"]; idx_rh=action_idx["right_hip_pitch"]
    geom_min_z=sf.GeomMinZ(env,["left_foot_collision","right_foot_collision","left_foot_upper_collision","right_foot_upper_collision"])
    act_cfg=cfg.scene.entities["robot"].articulation.actuators[0]
    calib_path=Path(getattr(act_cfg,"json_path",str(sf.BAM_CALIBRATION_PATH)))
    calib=json.loads(calib_path.read_text())
    config_record={
        "script": str(Path(__file__).resolve()),
        "out_dir": str(run_dir),
        "num_envs": 1, "seed": int(args.seed), "friction": float(args.friction),
        "device": device, "physics_dt_s": float(env.physics_dt), "control_dt_s": float(env.step_dt),
        "base_task_source": meta.get("base_task_source"),
        "events_kept": meta.get("events_kept"),
        "episode_length_s": float(cfg.episode_length_s),
        "actuator": {
            "calibration_path": str(calib_path),
            "calibration_sha256": sf._sha256(calib_path) if calib_path.is_file() else None,
            "vin_range": list(getattr(act_cfg,"vin_range",()) or ()),
            "vin": getattr(act_cfg,"vin",None),
            "kp_fw": getattr(act_cfg,"kp_fw",None),
            "delay_min_lag": getattr(act_cfg,"delay_min_lag",None),
            "delay_max_lag": getattr(act_cfg,"delay_max_lag",None),
            "delay_update_period": getattr(act_cfg,"delay_update_period",None),
            "delay_per_env_phase": getattr(act_cfg,"delay_per_env_phase",None),
            "kt": calib.get("kt"), "R": calib.get("R"),
        },
        "controller": {
            "type":"IK dense profile + outer joint-space P/I + soft/physical clip + target rate limit",
            "nominal_y_target_m": float(args.y_target),
            "timings_s": {"init":args.init_s,"transfer":args.transfer_s,"hold":args.hold_s,"return":args.return_s,"center":args.center_s},
            "cycles": int(args.cycles),
            "outer_kp_joint": args.kp_joint, "outer_ki_joint": args.ki_joint, "outer_kd_joint": args.kd_joint,
            "max_comp_rad": args.max_comp, "max_target_step_rad": args.max_target_step,
            "soft_clip_margin_rad": 0.02,
            "leg_joint_names": [JN[k] for k in LEG10],
            "head_joints_fixed_home": JN[5:9],
            "profile_endpoint_q10_rad": [float(x) for x in profile[-1]],
        },
        "profile_knots_q10": [[float(x) for x in row] for row in profile],
        "profile_knots_base_rpy_deg": [float(x) for x in roll_knots],
        "actuator_names": action_names, "entity_joint_names": entity_names,
    }
    # support polygons
    cm,cd=ik["cpu_model"],ik["cpu_data"]; hq=ik["home_qpos"]
    def poly(side):
        cd.qpos[:]=hq; mujoco.mj_forward(cm,cd); gid=mujoco.mj_name2id(cm,mujoco.mjtObj.mjOBJ_GEOM,f"{side}_foot_collision")
        mid=cm.geom_dataid[gid]; V=cm.mesh_vert[cm.mesh_vertadr[mid]:cm.mesh_vertadr[mid]+cm.mesh_vertnum[mid]]@cd.geom_xmat[gid].reshape(3,3).T+cd.geom_xpos[gid]
        pts=V[V[:,2]<=V[:,2].min()+1e-3][:,:2]; h=ConvexHull(pts); return pts[h.vertices], h
    lpoly,lh=poly("left"); rpoly,rh=poly("right")
    config_record["support_polygon_left_bottom1mm"]=[[float(a),float(b)] for a,b in lpoly]
    config_record["support_polygon_right_bottom1mm"]=[[float(a),float(b)] for a,b in rpoly]
    home_root=np.asarray([[0,0,float(WONDERDUCK_HOME_BASE_HEIGHT),1,0,0,0]],dtype=np.float64)
    home_jd=[{n:float(HOMEJ[JN.index(n)]) for n in entity_names}]
    env.reset(seed=args.seed); sf._write_states(env,robot,home_root,home_jd)
    cur=sf._measure(env,robot,geom_min_z,prev_com=None)
    y0=float(cur["com"][0,1].item()); x0=float(cur["com"][0,0].item()); z0=float(cur["com"][0,2].item())
    init_rpy=[float(v) for v in cur["rpy_deg"][0]]
    init_soft=float(cur["soft_min_margin"][0])
    init_left=cur["left_site_pos"][0].detach().cpu().numpy().copy(); init_right=cur["right_site_pos"][0].detach().cpu().numpy().copy()
    print(f"START com=({x0*1000:.2f},{y0*1000:.2f},{z0*1000:.2f}) rpy={np.round(cur['rpy_deg'][0],2)} softmin={float(cur['soft_min_margin'][0]):.3f} bias_max={cur['bias_max']:.4f}")
    # schedule cycles
    dt=float(env.step_dt)
    segs=[("init",args.init_s,0,0)]
    for cyc in range(args.cycles):
        segs += [(f"c{cyc+1}_transfer",args.transfer_s,0,1),(f"c{cyc+1}_hold",args.hold_s,1,1),(f"c{cyc+1}_return",args.return_s,1,0),(f"c{cyc+1}_center",args.center_s,0,0)]
    sched=[]
    for name,dur,s0,s1 in segs:
        n=max(1,round(dur/dt))
        for i in range(n):
            u=(i+1)/n; u=6*u**5-15*u**4+10*u**3 if s0!=s1 else 0.0
            sched.append((name,s0+(s1-s0)*u))
    # feedback state
    kp_y,kd_y,kp_roll,kp_j=args.kp_y,args.kd_y,args.kp_roll,args.kp_j
    kp_pitch,kd_pitch,kp_x,kd_x=args.kp_pitch,args.kd_pitch,args.kp_x,args.kd_x
    max_fb_frac=args.max_fb_frac; max_fb_step_frac=args.max_fb_step_frac
    max_sag=args.max_sag; max_sag_step=args.max_sag_step
    fb_y_prev=0.0; sag_prev=0.0; s_eff_prev=0.0; applied_prev=home_row.clone(); int_err=torch.zeros_like(home_row)
    rows=[]; prev_com=cur["com"]
    for step,(phase,s_ff) in enumerate(sched,1):
        com=cur["com"][0].detach().cpu().numpy(); comv=cur["com_vel_fd"][0].detach().cpu().numpy()
        rpy=np.asarray(cur["rpy_deg"][0],dtype=float); ang=cur["ang_vel_b"][0].detach().cpu().numpy()
        y_ff=y0+s_ff*args.y_target; x_ff=x0  # nominal x target near home
        roll_t=0.0 if s_ff<=0 else math.radians((s_ff*roll_knots[-1]))
        # joint progress
        q_act=cur["joint_pos"][0].detach().cpu().numpy(); q10=np.array([q_act[entity_idx[JN[k]]] for k in LEG10])
        dq_end=profile[-1]-profile[0]; prog=float(np.dot(q10-profile[0],dq_end)/max(np.dot(dq_end,dq_end),1e-12))
        # lateral feedback in meters of COM-y equivalent
        e_y=y_ff-com[1]; e_vy=0.0-comv[1]; e_roll=roll_t-math.radians(rpy[0])
        fb_raw=kp_y*e_y+kd_y*e_vy+kp_roll*e_roll+kp_j*(s_ff-prog)*args.y_target
        lim=max_fb_frac*args.y_target
        fb_clamped=float(np.clip(fb_raw,-lim,lim))
        d=float(np.clip(fb_clamped-fb_y_prev,-max_fb_step_frac*args.y_target,max_fb_step_frac*args.y_target))
        fb_app=fb_y_prev+d; fb_y_prev=fb_app
        s_eff=float(np.clip(s_ff+fb_app/max(args.y_target,1e-6),-args.allow_neg,1.3))
        # sagittal feedback
        e_pitch=math.radians(rpy[1])-math.radians(0.0); e_x=com[0]-(x0+s_ff*(0.0))
        sag_raw=kp_pitch*e_pitch+kd_pitch*ang[1]+kp_x*(com[0]-x_ff)+kd_x*comv[0]
        sag_clamped=float(np.clip(sag_raw,-max_sag,max_sag))
        d=float(np.clip(sag_clamped-sag_prev,-max_sag_step,max_sag_step)); sag_app=sag_prev+d; sag_prev=sag_app
        q10,rt=qff(s_eff)
        target=home_row.clone()
        for k,ai in enumerate(leg10_idx): target[ai]=float(q10[k])
        sg=sag_app+args.const_sag
        if args.sag_mode in ('all','ankle'):
            target[idx_la]+=args.ankle_share*sg; target[idx_ra]-=args.ankle_share*sg
        if args.sag_mode in ('all','hip'):
            target[idx_lh]+=args.hip_pitch_share*sg; target[idx_rh]-=args.hip_pitch_share*sg
        if args.kp_joint!=0.0 or args.kd_joint!=0.0 or args.ki_joint!=0.0:
            qact=cur["joint_pos"][0]; qvel=cur["joint_vel"][0]
            q_des_ent=target
            comp=torch.zeros_like(target)
            for ai,n in enumerate(action_names):
                ei=entity_idx[n]
                e=float(q_des_ent[ai].item()-qact[ei].item())
                v=float(qvel[ei].item())
                int_err[ai]=float(torch.clamp(int_err[ai]+e*dt,-0.5,0.5).item())
                comp[ai]=args.kp_joint*e-args.kd_joint*v+args.ki_joint*float(int_err[ai].item())
            comp=torch.clamp(comp,-args.max_comp,args.max_comp)
            target=target+comp
        # soft/physical clip + rate limit
        target=torch.minimum(torch.maximum(target,soft_lo+0.02),soft_hi-0.02)
        target=torch.minimum(torch.maximum(target,phys_lo_t),phys_hi_t)
        delta=torch.clamp(target-applied_prev,-args.max_target_step,args.max_target_step)
        applied=applied_prev+delta; applied_prev=applied
        raw=sf._action_for_target(env,robot,applied.unsqueeze(0))
        env.step(raw)
        m=sf._measure(env,robot,geom_min_z,prev_com=cur["com"]); cur=m
        com=np.asarray(m["com"][0].detach().cpu().numpy()); rpy=np.asarray(m["rpy_deg"][0],dtype=float)
        # slip, contacts
        ls=float(np.linalg.norm(m["left_site_pos"][0].detach().cpu().numpy()[:2]-init_left[:2])*1000)
        rs=float(np.linalg.norm(m["right_site_pos"][0].detach().cpu().numpy()[:2]-init_right[:2])*1000)
        lfn=float(m["left_fn"][0]); rfn=float(m["right_fn"][0]); lcnt=float(m["left_count"][0]); rcnt=float(m["right_count"][0])
        com_margin_mm=float(np.min(-(lh.equations[:,:2]@com[:2]+lh.equations[:,2]))*1000)
        yy,rr=yaw=float(rpy[2]),float(rpy[0]); tilt=float(np.degrees(np.arccos(np.clip(math.cos(math.radians(float(rpy[0])))*math.cos(math.radians(float(rpy[1]))),-1,1))))
        finite=bool(np.isfinite(com).all() and np.isfinite(rpy).all())
        row=dict(step=step,phase=phase,s_ff=round(s_ff,4),s_eff=round(s_eff,4),fb_mm=round(fb_app*1000,2),sag=round(sag_app,4),com_y_mm=round(com[1]*1000,2),com_x_mm=round(com[0]*1000,2),com_z_mm=round(com[2]*1000,2),com_margin_left_mm=round(com_margin_mm,3),roll=round(rpy[0],2),pitch=round(rpy[1],2),yaw=round(yy,2),tilt=round(tilt,2),left_fn=round(lfn,2),right_fn=round(rfn,2),left_cnt=lcnt,right_cnt=rcnt,soft_min=round(float(m["soft_min_margin"][0]),4),phys_min=round(float(m["joint_min_margin"][0]),4),max_ratio=round(float(m["actuator_max_ratio"][0]),3),sat99=int(m["actuator_sat99"][0]),other_cnt=round(float(m["other_count"][0]),2),self_found=round(float(m["self_collision_found"][0]),2),lslip=round(ls,2),rslip=round(rs,2),right_z=round(float(m["right_min_z"][0])*1000,2),finite=finite)
        rows.append(row)
        if step%args.print_every==0 or step==len(sched):
            print(f"{step:3d} {phase:12s} sff={s_ff:.2f} seff={s_eff:.2f} y={row['com_y_mm']:6.2f} x={row['com_x_mm']:6.2f} roll={row['roll']:6.2f} pit={row['pitch']:5.2f} fn={lfn:.2f}/{rfn:.2f} c={lcnt:.0f}/{rcnt:.0f} soft={row['soft_min']:.3f} rat={row['max_ratio']:.2f} oth={row['other_cnt']} sl={row['lslip']:.2f}/{row['rslip']:.2f}")
    # ---- summary / acceptance evaluation ----
    hold_rows=[r for r in rows if "hold" in r["phase"]]; center_rows=[r for r in rows if "center" in r["phase"]]
    weight_n=float(np.sum(env.sim.mj_model.body_mass))*9.81
    min_contact_force=max(0.05*weight_n,1e-6)
    hold_y=[r["com_y_mm"] for r in hold_rows]; hold_m=[r["com_margin_left_mm"] for r in hold_rows]
    init_y_mm=y0*1000.0; init_x_mm=x0*1000.0
    end=center_rows[-1] if center_rows else rows[-1]
    dy_end=end["com_y_mm"]-init_y_mm; dx_end=end["com_x_mm"]-init_x_mm
    checks={
        "hold_com_y_mean_ge_24mm": float(np.mean(hold_y))>=24.0,
        "hold_com_margin_mean_ge_0mm": float(np.mean(hold_m))>=0.0,
        "hold_com_margin_min_ge_neg0p5mm": float(min(hold_m))>=-0.5,
        "both_feet_contact_all_steps_ge_5pct_bw": all(min(r["left_fn"],r["right_fn"])>min_contact_force and r["left_cnt"]>0 and r["right_cnt"]>0 for r in rows),
        "no_other_body_ground_contact": all(r["other_cnt"]==0.0 for r in rows),
        "no_self_collision_sensor": all(r["self_found"]==0.0 for r in rows),
        "max_slip_le_5mm": max(max(r["lslip"] for r in rows),max(r["rslip"] for r in rows))<=5.0,
        "min_soft_margin_ge_0p03rad": min(r["soft_min"] for r in rows)>=0.03,
        "min_physical_margin_gt_0": min(r["phys_min"] for r in rows)>0.0,
        "max_torque_ratio_le_0p30": max(r["max_ratio"] for r in rows)<=0.30,
        "no_actuator_saturation_99": all(r["sat99"]==0 for r in rows),
        "no_nan_or_nonfinite": all(r.get("finite",True) for r in rows),
        "max_tilt_le_35deg": max(r["tilt"] for r in rows)<=35.0,
        "return_center_y_residual_le_2mm": abs(dy_end)<=2.0,
        "return_center_x_residual_le_2mm": abs(dx_end)<=2.0,
        "return_center_roll_le_3deg": abs(end["roll"])<=3.0,
        "return_center_pitch_le_3deg": abs(end["pitch"])<=3.0,
        "return_center_both_feet_contact": end["left_fn"]>min_contact_force and end["right_fn"]>min_contact_force and end["left_cnt"]>0 and end["right_cnt"]>0,
    }
    checks={k:bool(v) for k,v in checks.items()}
    pass_all=bool(all(checks.values()))
    summary={
        "task":"L-M0 double-support leftward COM shift",
        "pass":pass_all,
        "checks":checks,
        "initial": {"com_x_mm":round(init_x_mm,3),"com_y_mm":round(init_y_mm,3),"com_z_mm":round(z0*1000,3),"rpy_deg":init_rpy,"soft_min_margin_rad":round(init_soft,4),"bias_max_rad":float(cur["bias_max"])},
        "hold": {
            "n_steps":len(hold_rows),
            "com_y_mm_mean":round(float(np.mean(hold_y)),3),"com_y_mm_min":round(float(min(hold_y)),3),"com_y_mm_max":round(float(max(hold_y)),3),
            "com_x_mm_mean":round(float(np.mean([r["com_x_mm"] for r in hold_rows])),3),
            "com_margin_left_mm_mean":round(float(np.mean(hold_m)),3),"com_margin_left_mm_min":round(float(min(hold_m)),3),"com_margin_left_mm_max":round(float(max(hold_m)),3),
            "roll_deg_mean":round(float(np.mean([r["roll"] for r in hold_rows])),3),
            "pitch_deg_mean":round(float(np.mean([r["pitch"] for r in hold_rows])),3),
            "left_fn_n_mean":round(float(np.mean([r["left_fn"] for r in hold_rows])),3),
            "right_fn_n_mean":round(float(np.mean([r["right_fn"] for r in hold_rows])),3),
            "left_fn_n_min":round(float(min(r["left_fn"] for r in hold_rows)),3),
            "right_fn_n_min":round(float(min(r["right_fn"] for r in hold_rows)),3),
            "soft_min_rad_min":round(float(min(r["soft_min"] for r in hold_rows)),4),
            "max_torque_ratio":round(float(max(r["max_ratio"] for r in hold_rows)),3),
            "max_slip_mm":round(float(max(max(r["lslip"] for r in hold_rows),max(r["rslip"] for r in hold_rows))),3),
        },
        "return_center": {
            "end_com_y_mm":end["com_y_mm"],"end_com_x_mm":end["com_x_mm"],
            "y_residual_mm":round(dy_end,3),"x_residual_mm":round(dx_end,3),
            "end_roll_deg":end["roll"],"end_pitch_deg":end["pitch"],"end_yaw_deg":end["yaw"],
            "end_left_fn_n":end["left_fn"],"end_right_fn_n":end["right_fn"],
        },
        "overall": {
            "n_steps":len(rows),
            "max_slip_left_mm":round(float(max(r["lslip"] for r in rows)),3),
            "max_slip_right_mm":round(float(max(r["rslip"] for r in rows)),3),
            "min_soft_margin_rad":round(float(min(r["soft_min"] for r in rows)),4),
            "min_physical_margin_rad":round(float(min(r["phys_min"] for r in rows)),4),
            "max_torque_ratio":round(float(max(r["max_ratio"] for r in rows)),3),
            "max_other_contact_count":float(max(r["other_cnt"] for r in rows)),
            "max_self_collision_found":float(max(r["self_found"] for r in rows)),
            "max_tilt_deg":round(float(max(r["tilt"] for r in rows)),3),
            "min_left_fn_n":round(float(min(r["left_fn"] for r in rows)),3),
            "min_right_fn_n":round(float(min(r["right_fn"] for r in rows)),3),
            "weight_n":round(weight_n,4),
        },
        "thresholds": {
            "hold_com_y_mean_ge_24mm":24.0,
            "hold_com_margin_mean_ge_0mm":0.0,
            "both_feet_contact_force_min_fraction_body_weight":0.05,
            "max_slip_mm":5.0,
            "min_soft_margin_rad":0.03,
            "max_torque_ratio":0.30,
            "max_tilt_deg":35.0,
            "return_center_y_x_residual_mm":2.0,
            "return_center_roll_pitch_deg":3.0,
        },
    }
    print("HOLD y mean/min/max",summary["hold"]["com_y_mm_mean"],summary["hold"]["com_y_mm_min"],summary["hold"]["com_y_mm_max"],"margin mean/min",summary["hold"]["com_margin_left_mm_mean"],summary["hold"]["com_margin_left_mm_min"])
    print("CENTER end y/x residual",summary["return_center"]["y_residual_mm"],summary["return_center"]["x_residual_mm"],"roll/pitch",summary["return_center"]["end_roll_deg"],summary["return_center"]["end_pitch_deg"])
    print("MAX slip",summary["overall"]["max_slip_left_mm"],summary["overall"]["max_slip_right_mm"],"min soft",summary["overall"]["min_soft_margin_rad"],"max ratio",summary["overall"]["max_torque_ratio"],"max other",summary["overall"]["max_other_contact_count"],"min fn",summary["overall"]["min_left_fn_n"],summary["overall"]["min_right_fn_n"])
    print("CHECKS",json.dumps(checks,ensure_ascii=False))
    print("PASS_LM0",pass_all)
    (run_dir/"config.json").write_text(json.dumps(config_record,indent=2,ensure_ascii=False,default=lambda o: o.item() if hasattr(o,"item") else str(o)))
    (run_dir/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,default=lambda o: o.item() if hasattr(o,"item") else str(o)))
    with open(run_dir/"metrics.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    if args.out_csv:
        with open(args.out_csv,"w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--y-target",type=float,default=0.022)
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--friction",type=float,default=1.0)
    ap.add_argument("--init-s",type=float,default=0.5); ap.add_argument("--transfer-s",type=float,default=2.0); ap.add_argument("--hold-s",type=float,default=1.0); ap.add_argument("--return-s",type=float,default=3.0); ap.add_argument("--center-s",type=float,default=1.0); ap.add_argument("--cycles",type=int,default=1)
    ap.add_argument("--kp-y",type=float,default=0.0); ap.add_argument("--kd-y",type=float,default=0.0); ap.add_argument("--kp-roll",type=float,default=0.0); ap.add_argument("--kp-j",type=float,default=0.0)
    ap.add_argument("--kp-pitch",type=float,default=0.0); ap.add_argument("--kd-pitch",type=float,default=0.0); ap.add_argument("--kp-x",type=float,default=0.0); ap.add_argument("--kd-x",type=float,default=0.0)
    ap.add_argument("--max-fb-frac",type=float,default=0.6); ap.add_argument("--max-fb-step-frac",type=float,default=0.01)
    ap.add_argument("--max-sag",type=float,default=0.10); ap.add_argument("--max-sag-step",type=float,default=0.008)
    ap.add_argument("--ankle-share",type=float,default=0.6); ap.add_argument("--hip-pitch-share",type=float,default=0.4)
    ap.add_argument("--allow-neg",type=float,default=0.3); ap.add_argument("--max-target-step",type=float,default=0.04)
    ap.add_argument("--out-dir",type=str,default="")
    ap.add_argument("--print-every",type=int,default=15); ap.add_argument("--out-csv",type=str,default="")
    ap.add_argument("--const-sag",type=float,default=0.0)
    ap.add_argument("--sag-mode",type=str,default="all")
    ap.add_argument("--kp-joint",type=float,default=2.0)
    ap.add_argument("--kd-joint",type=float,default=0.0)
    ap.add_argument("--ki-joint",type=float,default=0.5)
    ap.add_argument("--max-comp",type=float,default=0.25)
    args=ap.parse_args(); run(args)
