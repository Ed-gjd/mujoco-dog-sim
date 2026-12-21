#!/usr/bin/env python3
"""MuJoCo 四足图示仿真 04：cvxpy + OSQP 版标准 QP 形式的 SRB 凸 MPC
- 与 02 相同的简化四足（2-DOF 腿，来自 01_phase_ik_trot.py 的模型）
- 用 cvxpy Parameters 建模一次，每个控制周期更新初值/扰动，OSQP 热启动求解
- 决策变量 U[N,3] = [Fz, Fx, x_cop]；线性约束(摩擦锥/支撑区间/力上限) + 二次代价
产物: mpc_osqp.png / result_mpc_osqp.json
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

STAND_LEN = mod01.STAND_LEN
TRUNK_Z0 = mod01.TRUNK_Z0
LEG_NAMES = mod01.LEG_NAMES
M = 4.36
G = 9.81
I_PITCH = 0.055
MU = 0.6
F_MAX = 80.0
XCOP_MAX = 0.12
DT = 0.02
N = 8

class MPCQPSolver:
    def __init__(self):
        self.Fz = cp.Variable((N, 1))
        self.Fx = cp.Variable((N, 1))
        self.tau = cp.Variable((N, 1))   # 俯仰力矩 = x_cop * Fz (用线性约束 |tau|<=XCOP_MAX*Fz 保持凸QP)
        # 状态参数
        self.p_x = cp.Parameter(); self.p_z = cp.Parameter()
        self.p_vx = cp.Parameter(); self.p_vz = cp.Parameter()
        self.p_th = cp.Parameter(); self.p_om = cp.Parameter()
        self.p_ext = cp.Parameter()
        x = self.p_x; z = self.p_z; vx = self.p_vx; vz = self.p_vz
        th = self.p_th; om = self.p_om
        ext = self.p_ext
        cost = 0
        cons = []
        for k in range(N):
            Fz = self.Fz[k, 0]; Fx = self.Fx[k, 0]; tau = self.tau[k, 0]
            ext_k = ext if k < 3 else 0.0
            ax = (Fx + ext_k) / M
            az = Fz / M - G
            # 线性化：用初始高度参数 z 常数近似垂直力臂，保证 QP 凸性
            alpha = ((-self.p_z) * Fx - tau) / I_PITCH
            x = x + vx * DT
            z = z + vz * DT + 0.5 * az * DT**2
            vx = vx + ax * DT
            vz = vz + az * DT
            th = th + om * DT
            om = om + alpha * DT
            cost += (
                80.0 * cp.square(z - TRUNK_Z0)
                + 4.0 * cp.square(vz)
                + 8.0 * cp.square(vx)
                + 40.0 * cp.square(th)
                + 2.0 * cp.square(om)
                + 0.002 * cp.square(Fz - M * G)
                + 0.02 * cp.square(Fx)
                + 20.0 * cp.square(tau) / (0.12 * 0.12)
            )
            cons += [
                Fz >= 0,
                Fz <= F_MAX,
                Fx <= MU * Fz,
                Fx >= -MU * Fz,
                tau <= XCOP_MAX * Fz,
                tau >= -XCOP_MAX * Fz,
            ]
        for k in range(1, N):
            cost += 0.01 * cp.square(self.Fz[k, 0] - self.Fz[k - 1, 0])
            cost += 0.01 * cp.square(self.Fx[k, 0] - self.Fx[k - 1, 0])
        self.prob = cp.Problem(cp.Minimize(cost), cons)

    def solve(self, state, ext_force=0.0):
        x0, z0, vx0, vz0, th0, om0 = state
        self.p_x.value = x0; self.p_z.value = z0
        self.p_vx.value = vx0; self.p_vz.value = vz0
        self.p_th.value = th0; self.p_om.value = om0
        self.p_ext.value = ext_force
        self.prob.solve(solver=cp.OSQP, warm_start=True,
                        eps_abs=1e-3, eps_rel=1e-3, max_iter=4000, polish=False)
        if self.Fz.value is None:
            return None, {"status": self.prob.status}
        Fz0 = float(self.Fz.value[0, 0]); Fx0 = float(self.Fx.value[0, 0]); tau0 = float(self.tau.value[0, 0])
        xcop0 = tau0 / Fz0 if abs(Fz0) > 1e-3 else 0.0
        return (Fz0, Fx0, xcop0), {"status": self.prob.status, "iters": getattr(self.prob.solver_stats, 'iter', None)}

def pitch_of(data):
    w, x, y, z = data.qpos[3:7]
    return math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))

def main():
    print("=" * 76)
    print("【Demo 04｜cvxpy + OSQP 标准 QP 版 SRB 凸 MPC｜站立抗 8N 推力】")
    print(f"模型参数: M={M}kg, I={I_PITCH}, dt={DT}s, 预测N={N}步({N*DT:.2f}s), 摩擦μ={MU}, Fmax={F_MAX}N, |xcop|≤{XCOP_MAX}m")
    print("变量: U[N,3]=[Fz总力, Fx水平力, tau俯仰力矩]；用|tau|≤xcop_max·Fz代替双线性乘积，保持凸QP")
    print("算法: ①cvxpy 一次建模(Parameters 初始化状态) ②每20ms更新 state/ext ③OSQP热启动求解 ④只执行第一拍")
    print("      ⑤前后腿按 xcop 分配力 ⑥τ=-JᵀF 给8关节；t=1.0~1.3s +x 8N 推力")
    print("输出说明: 只详细打印前 3 次求解，之后安静仿真，结束汇总")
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
    trunk_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
    solver = MPCQPSolver()
    ctrl_every = DT
    next_ctrl = 0.0
    T_total = 3.0
    logs = {"t": [], "z": [], "vx": [], "vz": [], "pitch": [], "Fz": [], "Fx": [], "xcop": [], "solve_ms": [], "ok": []}
    last_u = (M * G, 0.0, 0.0)
    mpc_cnt = 0
    for k in range(int(T_total / model.opt.timestep)):
        t = data.time
        ext_fx = 8.0 if (1.0 <= t < 1.3) else 0.0
        data.xfrc_applied[trunk_bid, 0] = ext_fx
        if t >= next_ctrl:
            next_ctrl += ctrl_every
            state = np.array([data.qpos[0], data.qpos[2], data.qvel[0], data.qvel[2], pitch_of(data), float(data.qvel[4])])
            t0 = time.perf_counter()
            u, info = solver.solve(state, ext_force=ext_fx)
            ms = (time.perf_counter() - t0) * 1000
            if u is None:
                u = (M * G, 0.0, 0.0)
            Fz, Fx, xcop = u
            last_u = u
            if mpc_cnt < 3:
                print(f"  [OSQP求解{mpc_cnt+1}] t={t:.2f}s 状态(z={state[1]:.3f},vx={state[2]:+.2f},pitch={state[4]:+.3f}) "
                      f"→ Fz={Fz:.1f}N Fx={Fx:+.1f}N xcop={xcop:+.3f}m | {ms:.1f}ms status={info.get('status')} iters={info.get('iters')}")
            mpc_cnt += 1
            logs["solve_ms"].append(ms); logs["ok"].append(info.get("status") == "optimal")
            # 前后腿分力
            f_front = (xcop - (-0.12)) / 0.24
            f_front = max(0.0, min(1.0, f_front)); f_rear = 1.0 - f_front
            mujoco.mj_forward(model, data)
            tau_cmd = np.zeros(model.nu)
            for leg in LEG_NAMES:
                frac = (f_front if leg in ("FL", "FR") else f_rear) / 2.0
                f_world = np.array([Fx * frac, 0.0, Fz * frac])
                jacp = np.zeros((3, model.nv))
                pt = data.geom_xpos[foot_gid[leg]].reshape(3, 1)
                mujoco.mj_jac(model, data, jacp, None, pt, int(model.geom_bodyid[foot_gid[leg]]))
                tau_leg = jacp[:, dof_by_leg[leg]].T @ (-f_world)
                idx = LEG_NAMES.index(leg) * 2
                tau_cmd[idx], tau_cmd[idx + 1] = tau_leg[0], tau_leg[1]
            data.ctrl[:] = np.clip(tau_cmd, -6, 6)
        mujoco.mj_step(model, data)
        if k % 10 == 0:
            logs["t"].append(t); logs["z"].append(float(data.qpos[2]))
            logs["vx"].append(float(data.qvel[0])); logs["vz"].append(float(data.qvel[2]))
            logs["pitch"].append(pitch_of(data))
            logs["Fz"].append(last_u[0]); logs["Fx"].append(last_u[1]); logs["xcop"].append(last_u[2])
    res = {
        "sim_time_s": float(data.time),
        "final_pos": data.qpos[:3].tolist(),
        "z_min": float(min(logs["z"])), "z_max": float(max(logs["z"])),
        "pitch_max_rad": float(max(abs(p) for p in logs["pitch"])),
        "vx_max": float(max(abs(v) for v in logs["vx"])),
        "mpc_solves": len(logs["solve_ms"]),
        "mpc_mean_ms": float(np.mean(logs["solve_ms"])),
        "mpc_max_ms": float(np.max(logs["solve_ms"])),
        "mpc_optimal_rate": float(np.mean(logs["ok"])),
    }
    with open(os.path.join(HERE, "result_mpc_osqp.json"), "w") as f:
        json.dump(res, f, indent=2)
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    ax[0].plot(logs["t"], logs["z"], label="z"); ax[0].axhline(TRUNK_Z0, ls="--", color="gray")
    ax[0].axvspan(1.0, 1.3, color="red", alpha=.1); ax[0].legend(); ax[0].grid(alpha=.3); ax[0].set_ylabel("height")
    ax[1].plot(logs["t"], logs["vx"], label="vx"); ax[1].plot(logs["t"], logs["pitch"], label="pitch")
    ax[1].legend(); ax[1].grid(alpha=.3); ax[1].set_ylabel("vx / pitch")
    ax[2].plot(logs["t"], logs["Fz"], label="Fz"); ax[2].plot(logs["t"], logs["Fx"], label="Fx")
    ax[2].legend(); ax[2].grid(alpha=.3); ax[2].set_ylabel("MPC force")
    ax[3].plot(logs["t"], logs["xcop"], label="x_cop"); ax[3].legend(); ax[3].grid(alpha=.3)
    ax[3].set_ylabel("x_cop"); ax[3].set_xlabel("t(s)")
    fig.suptitle("MuJoCo demo 04: cvxpy + OSQP SRB MPC")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "mpc_osqp.png"), dpi=120)
    print(f"[汇总] 仿真3s: z范围[{res['z_min']:.3f},{res['z_max']:.3f}]m, 最大俯仰={math.degrees(res['pitch_max_rad']):.2f}°, "
          f"vx_max={res['vx_max']:.3f}m/s, 求解{res['mpc_solves']}次, 均值{res['mpc_mean_ms']:.1f}ms, 最大{res['mpc_max_ms']:.1f}ms, "
          f"最优率{res['mpc_optimal_rate']*100:.0f}% (详细仅打印前3次)")

if __name__ == "__main__":
    main()
