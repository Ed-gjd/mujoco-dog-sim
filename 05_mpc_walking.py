#!/usr/bin/env python3
"""MuJoCo 四足图示仿真 05：相位表接触时序接入 MPC（边走边算）
- 2-DOF 简化四足（模型来自 01_phase_ik_trot.py）
- trot 相位表决定每条腿此刻 stance/swing；把未来 N 步的 stance mask 作为 MPC 参数
- MPC 决策变量 Fx[N,4], Fz[N,4]：仅 stance 腿可出力(Fz>=0, |Fx|<=mu Fz)；
  目标：跟踪高度 z_ref、前进速度 vx_ref、俯仰 0
- 执行：stance 腿用 MPC 接触力经雅可比转置 J^T(-F) 出力矩；swing 腿用相位足端轨迹 + IK + PD
产物: mpc_walking.png / result_mpc_walking.json
"""
import json, math, os, sys, time
import numpy as np
import mujoco
import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from importlib import import_module

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
mod01 = import_module("01_phase_ik_trot")

LEG_NAMES = mod01.LEG_NAMES
STAND_LEN = mod01.STAND_LEN
TRUNK_Z0 = mod01.TRUNK_Z0
M = 4.36
G = 9.81
I_PITCH = 0.055
MU = 0.6
F_MAX = 60.0
DT = 0.02
N = 8
T_GAIT = 0.65
STRIDE = 0.055
LIFT = 0.045
DUTY = 0.5
VX_REF = 0.045
BASE_X = {"FL": 0.12, "FR": 0.12, "RL": -0.12, "RR": -0.12}

def phase_of(t, leg):
    phi = (t / T_GAIT) % 1.0
    off = 0.0 if leg in ("FL", "RR") else 0.5
    return (phi + off) % 1.0

def leg_traj(t, leg):
    """返回 (x_rel, z_rel, phi, stance)，x 相对髋"""
    phi = phase_of(t, leg)
    if phi < DUTY:
        s = phi / DUTY
        return STRIDE * (0.5 - s), -STAND_LEN, phi, True
    s = (phi - DUTY) / (1.0 - DUTY)
    return STRIDE * (-0.5 + s), -STAND_LEN + LIFT * math.sin(math.pi * s), phi, False

class WalkingMPC:
    def __init__(self):
        self.Fx = cp.Variable((N, 4))
        self.Fz = cp.Variable((N, 4))
        self.p_x = cp.Parameter(); self.p_z = cp.Parameter()
        self.p_vx = cp.Parameter(); self.p_vz = cp.Parameter()
        self.p_th = cp.Parameter(); self.p_om = cp.Parameter()
        # P0 = 当前/未来各腿是否 stance (N,4), RX = 足端相对身体 x (N,4)
        self.P0 = cp.Parameter((N, 4)); self.RX = cp.Parameter((N, 4))
        x, z, vx, vz, th, om = self.p_x, self.p_z, self.p_vx, self.p_vz, self.p_th, self.p_om
        cost = 0; cons = []
        for k in range(N):
            ax = cp.sum(self.Fx[k, :]) / M
            az = cp.sum(self.Fz[k, :]) / M - G
            # 俯仰力矩: sum(-z*Fx_i - r_x_i*Fz_i)
            alpha = (cp.sum(-self.p_z * self.Fx[k, :] - cp.multiply(self.RX[k, :], self.Fz[k, :]))) / I_PITCH
            x = x + vx * DT
            z = z + vz * DT + 0.5 * az * DT**2
            vx = vx + ax * DT
            vz = vz + az * DT
            th = th + om * DT
            om = om + alpha * DT
            cost += (
                120.0 * cp.square(z - TRUNK_Z0)
                + 6.0 * cp.square(vz)
                + 10.0 * cp.square(vx - VX_REF)
                + 50.0 * cp.square(th)
                + 2.0 * cp.square(om)
                + 0.002 * cp.sum_squares(self.Fz[k, :])
                + 0.02 * cp.sum_squares(self.Fx[k, :])
            )
            for i in range(4):
                cons += [
                    self.Fz[k, i] >= 0,
                    self.Fz[k, i] <= F_MAX * self.P0[k, i],
                    self.Fx[k, i] <= MU * self.Fz[k, i],
                    self.Fx[k, i] >= -MU * self.Fz[k, i],
                ]
        for k in range(1, N):
            cost += 0.01 * cp.sum_squares(self.Fz[k, :] - self.Fz[k-1, :])
            cost += 0.01 * cp.sum_squares(self.Fx[k, :] - self.Fx[k-1, :])
        self.prob = cp.Problem(cp.Minimize(cost), cons)

    def solve(self, state, P0, RX):
        self.p_x.value, self.p_z.value, self.p_vx.value, self.p_vz.value, self.p_th.value, self.p_om.value = state
        self.P0.value = P0; self.RX.value = RX
        self.prob.solve(solver=cp.OSQP, warm_start=True, eps_abs=1e-3, eps_rel=1e-3, max_iter=4000, polish=False)
        if self.Fz.value is None:
            return None, self.prob.status
        return (self.Fx.value[0, :].copy(), self.Fz.value[0, :].copy()), self.prob.status

def pitch_of(data):
    w, x, y, z = data.qpos[3:7]
    return math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))

def main():
    print("=" * 76)
    print("【Demo 05｜相位表接触时序 + MPC 边走边算｜trot】")
    print(f"参数: M={M}kg, I={I_PITCH}, N={N}, dt={DT}s, μ={MU}, Fmax={F_MAX}N; 相位表 T={T_GAIT}s, duty={DUTY}, stride={STRIDE}m, lift={LIFT}m, vx_ref={VX_REF}m/s")
    print("接触时序: 对角线腿同相(FL/RR vs FR/RL)；相位φ<duty=支撑(可出力)，否则摆动(力=0)+IK/PD摆动腿")
    print("MPC: 变量 Fx/Fz[N,4]；约束 0≤Fz≤Fmax·mask(t+k), |Fx|≤μFz；跟踪 z_ref/vx_ref/pitch=0")
    print("执行: 每20ms ①更新未来N步 stance mask/足端x ②OSQP解MPC ③支撑腿 τ=-JᵀF ④摆动腿 相位IK+PD(22,1.4)")
    print("输出说明: 只详细打印前 3 个控制周期，之后安静仿真，结束汇总")
    print("=" * 76)
    model = mujoco.MjModel.from_xml_string(mod01.build_xml())
    data = mujoco.MjData(model)
    q_init = []
    for leg in LEG_NAMES:
        q1, q2 = mod01.ik2(0.0, -STAND_LEN)
        q_init += [q1, q2]
    data.qpos[:3] = [0, 0, TRUNK_Z0]
    data.qpos[3:7] = [1, 0, 0, 0]
    data.qpos[7:7 + len(q_init)] = q_init
    mujoco.mj_forward(model, data)
    dof_by_leg = {}
    for leg in LEG_NAMES:
        jh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_hip_joint")
        jk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_knee_joint")
        dof_by_leg[leg] = (model.jnt_dofadr[jh], model.jnt_dofadr[jk])
    foot_gid = {leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot") for leg in LEG_NAMES}
    solver = WalkingMPC()
    next_ctrl = 0.0
    T_total = 4.0
    logs = {"t": [], "x": [], "z": [], "vx": [], "pitch": [], "stance": {l: [] for l in LEG_NAMES},
            "swing_z": {l: [] for l in LEG_NAMES}, "solve_ms": [], "ok": []}
    ctrl_cnt = 0
    for k in range(int(T_total / model.opt.timestep)):
        t = data.time
        if t >= next_ctrl:
            next_ctrl += DT
            # 未来 N 步的接触时序与近似足端 x
            P0 = np.zeros((N, 4)); RX = np.zeros((N, 4))
            for kk in range(N):
                tk = t + kk * DT
                for i, leg in enumerate(LEG_NAMES):
                    xr, zr, phi, st = leg_traj(tk, leg)
                    P0[kk, i] = 1.0 if st else 0.0
                    RX[kk, i] = BASE_X[leg] + xr
            state = np.array([data.qpos[0], data.qpos[2], data.qvel[0], data.qvel[2], pitch_of(data), float(data.qvel[4])])
            t0 = time.perf_counter()
            (Fx, Fz), status = solver.solve(state, P0, RX)
            ms = (time.perf_counter() - t0) * 1000
            logs["solve_ms"].append(ms); logs["ok"].append(status == "optimal")
            if Fx is None:
                Fx = np.zeros(4); Fz = np.zeros(4)
            if ctrl_cnt < 3:
                st_str = ",".join(l for l in LEG_NAMES if leg_traj(t, l)[3])
                print(f"  [控制周期{ctrl_cnt+1}] t={t:.2f}s 支撑腿={st_str} | 状态(x={state[0]:+.3f},z={state[1]:.3f},vx={state[2]:+.2f},pitch={state[4]:+.3f}) "
                      f"-> MPC Fz(4腿)=[{','.join(f'{v:.1f}' for v in Fz)}]N Fx=[{','.join(f'{v:+.1f}' for v in Fx)}]N | {ms:.1f}ms {status}")
            ctrl_cnt += 1
            tau_cmd = np.zeros(model.nu)
            q = np.array([data.qpos[model.jnt_qposadr[model.dof_jntid[dof_by_leg[leg][j]]]] if False else 0 for leg in LEG_NAMES for j in range(2)])
            # 当前 stance 判断
            cur_stance = {leg: leg_traj(t, leg)[3] for leg in LEG_NAMES}
            mujoco.mj_forward(model, data)
            for i, leg in enumerate(LEG_NAMES):
                idx = i * 2
                if cur_stance[leg]:
                    # 支撑腿：MPC 力 -> 雅可比转置力矩
                    f_world = np.array([Fx[i], 0.0, Fz[i]])
                    jacp = np.zeros((3, model.nv))
                    pt = data.geom_xpos[foot_gid[leg]].reshape(3, 1)
                    mujoco.mj_jac(model, data, jacp, None, pt, int(model.geom_bodyid[foot_gid[leg]]))
                    tau_leg = jacp[:, dof_by_leg[leg]].T @ (-f_world)
                    tau_cmd[idx], tau_cmd[idx+1] = tau_leg[0], tau_leg[1]
                else:
                    # 摆动腿：相位轨迹 + IK + PD
                    xr, zr, phi, st = leg_traj(t, leg)
                    q1, q2 = mod01.ik2(xr, zr)
                    jh, jk = dof_by_leg[leg]
                    qh = data.qpos[model.dof_jntid[jh] if hasattr(model, 'dof_jntid') else jh]
                    # 直接读 qpos 地址更稳
                    jid_h = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_hip_joint")
                    jid_k = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_knee_joint")
                    qh = data.qpos[model.jnt_qposadr[jid_h]]; qk = data.qpos[model.jnt_qposadr[jid_k]]
                    dqh = data.qvel[jh]; dqk = data.qvel[jk]
                    tau_cmd[idx] = 22.0 * (q1 - qh) - 1.4 * dqh
                    tau_cmd[idx+1] = 22.0 * (q2 - qk) - 1.4 * dqk
            data.ctrl[:] = np.clip(tau_cmd, -6, 6)
        mujoco.mj_step(model, data)
        if k % 10 == 0:
            t = data.time
            logs["t"].append(t); logs["x"].append(float(data.qpos[0])); logs["z"].append(float(data.qpos[2]))
            logs["vx"].append(float(data.qvel[0])); logs["pitch"].append(pitch_of(data))
            for leg in LEG_NAMES:
                xr, zr, phi, st = leg_traj(t, leg)
                logs["stance"][leg].append(st)
                logs["swing_z"][leg].append(float(data.geom_xpos[foot_gid[leg]][2]))
    res = {
        "sim_time_s": float(data.time),
        "final_pos": data.qpos[:3].tolist(),
        "distance_x_m": float(data.qpos[0]),
        "mean_vx": float(np.mean(logs["vx"][len(logs["vx"])//3:])),
        "z_min": float(min(logs["z"])), "z_max": float(max(logs["z"])),
        "pitch_max_rad": float(max(abs(p) for p in logs["pitch"])),
        "mpc_solves": len(logs["solve_ms"]),
        "mpc_mean_ms": float(np.mean(logs["solve_ms"])),
        "mpc_optimal_rate": float(np.mean(logs["ok"])),
    }
    with open(os.path.join(HERE, "result_mpc_walking.json"), "w") as f:
        json.dump(res, f, indent=2)
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    ax[0].plot(logs["t"], logs["x"], label="x(m)"); ax[0].plot(logs["t"], logs["z"], label="z(m)")
    ax[0].legend(); ax[0].grid(alpha=.3); ax[0].set_ylabel("trunk x/z")
    ax[1].plot(logs["t"], logs["vx"], label="vx"); ax[1].plot(logs["t"], logs["pitch"], label="pitch")
    ax[1].legend(); ax[1].grid(alpha=.3); ax[1].set_ylabel("vx/pitch")
    for leg in LEG_NAMES:
        ax[2].plot(logs["t"], np.array(logs["stance"][leg], float) + 0.1 * LEG_NAMES.index(leg), label=leg)
    ax[2].legend(); ax[2].grid(alpha=.3); ax[2].set_ylabel("stance (offset)")
    for leg in LEG_NAMES:
        ax[3].plot(logs["t"], logs["swing_z"][leg], label=leg)
    ax[3].legend(); ax[3].grid(alpha=.3); ax[3].set_ylabel("foot z(m)"); ax[3].set_xlabel("t(s)")
    fig.suptitle("MuJoCo demo 05: phase contact-scheduled walking MPC (trot)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "mpc_walking.png"), dpi=120)
    print(f"[汇总] 仿真4s: 前进 x={res['distance_x_m']:.3f}m, 平均vx={res['mean_vx']:.3f}m/s, "
          f"z范围[{res['z_min']:.3f},{res['z_max']:.3f}]m, 最大俯仰={math.degrees(res['pitch_max_rad']):.2f}°, "
          f"MPC求解{res['mpc_solves']}次 均值{res['mpc_mean_ms']:.1f}ms 最优率{res['mpc_optimal_rate']*100:.0f}% (详细仅打印前3次)")

if __name__ == "__main__":
    main()
