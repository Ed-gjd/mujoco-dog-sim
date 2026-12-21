#!/usr/bin/env python3
"""MuJoCo 四足图示仿真 02：简化 SRB 凸 MPC 骨架（站立抗扰）
- 同一只简化四足 (quadruped.xml，见 01 脚本或本文件自动生成)
- 用单刚体(SRB)平面模型做滚动时域 MPC：
    state = [x, z, vx, vz, pitch, omega]
    decision per step = [Fz_total, Fx_total, x_cop]
    constraints: 0<=Fz<=Fmax, |Fx|<=mu*Fz, x_cop in 支撑区间
  每 20ms 用 scipy SLSQP 解 N=8 步 MPC，只执行第一步
- MPC 输出总接触力 -> 分摊到四脚 -> 雅可比转置 J^T f 变成 8 个关节力矩
- 在 t=1.0~1.3s 给躯干一个 x 方向 8N 的外力，观察恢复
产物: mpc_srb.png / result_mpc_srb.json
"""
import json, math, os, sys, time
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from importlib import import_module
mod01 = import_module("01_phase_ik_trot")  # 复用 XML 和 IK

L1 = L2 = 0.11
STAND_LEN = 0.21
TRUNK_Z0 = 0.256
LEG_NAMES = ["FL", "FR", "RL", "RR"]

M = 4.36          # 总质量估算（躯干3.0 + 4腿0.34*4）
G = 9.81
I_PITCH = 0.055   # 俯仰惯量估算
MU = 0.6
F_MAX = 80.0      # N
DCOP_MAX = 0.12   # 支撑x范围 ±0.12m
MPC_DT = 0.02
MPC_N = 8

def mpc_solve(state, z_ref=TRUNK_Z0, vx_ref=0.0, extra_Fx=0.0):
    """返回第一步的 (Fz, Fx, x_cop) 和求解信息"""
    x0, z0, vx0, vz0, th0, om0 = state
    def rollout(vars):
        # vars shape (N,3): Fz,Fx,xcop
        U = vars.reshape(MPC_N, 3)
        x, z, vx, vz, th, om = x0, z0, vx0, vz0, th0, om0
        cost = 0.0
        for k in range(MPC_N):
            Fz, Fx, xcop = U[k]
            # 外力（扰动）只在前几步施加到状态里做预测（简化：用当前外力）
            ext = extra_Fx if k < 3 else 0.0
            # 单刚体平面动力学
            ax = (Fx + ext) / M
            az = Fz / M - G
            alpha = ((-z) * Fx - xcop * Fz) / I_PITCH   # 绕 y 的力矩
            x += vx * MPC_DT + 0.5 * ax * MPC_DT**2
            z += vz * MPC_DT + 0.5 * az * MPC_DT**2
            vx += ax * MPC_DT
            vz += az * MPC_DT
            th += om * MPC_DT + 0.5 * alpha * MPC_DT**2
            om += alpha * MPC_DT
            cost += (
                80.0 * (z - z_ref) ** 2
                + 4.0 * vz ** 2
                + 8.0 * (vx - vx_ref) ** 2
                + 40.0 * th ** 2
                + 2.0 * om ** 2
                + 0.002 * (Fz - M * G) ** 2
                + 0.02 * Fx ** 2
                + 20.0 * xcop ** 2
            )
        # smoothness penalty
        for k in range(1, MPC_N):
            cost += 0.01 * (U[k, 0] - U[k-1, 0])**2 + 0.01 * (U[k, 1] - U[k-1, 1])**2
        return cost
    def ineq(vars):
        U = vars.reshape(MPC_N, 3)
        return np.concatenate([
            MU * U[:, 0] - U[:, 1],
            MU * U[:, 0] + U[:, 1],
        ])
    bounds = []
    for _ in range(MPC_N):
        bounds += [(0.0, F_MAX), (-MU * F_MAX, MU * F_MAX), (-DCOP_MAX, DCOP_MAX)]
    # warm start: 站立支撑力
    u0 = np.tile([M * G, 0.0, 0.0], MPC_N)
    res = minimize(rollout, u0, method="SLSQP", bounds=bounds,
                   constraints=[{"type": "ineq", "fun": ineq}],
                   options={"maxiter": 40, "ftol": 1e-4, "disp": False})
    U = res.x.reshape(MPC_N, 3)
    return U[0], {"success": bool(res.success), "fun": float(res.fun), "nit": int(res.nit)}

def pitch_of(data):
    w, x, y, z = data.qpos[3:7]
    return math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))

def main():
    print("=" * 76)
    print("【Demo 02｜简化 SRB 凸 MPC（SLSQP）｜站立 + 8N 侧向推力扰动】")
    print(f"SRB模型参数: 质量M={M:.2f}kg, 俯仰惯量I={I_PITCH}, 重力g={G}, dt={MPC_DT}s, 预测步数N={MPC_N}")
    print("MPC 决策量: [Fz总支撑力, Fx水平力, x_cop压力中心x]；约束: 0≤Fz≤80N, |Fx|≤0.6·Fz, |x_cop|≤0.12m")
    print("代价: 跟踪高度z_ref/z≈0, vx→0, pitch→0, 减小力矩和力变化")
    print("执行过程: ①读状态[x,z,vx,vz,pitch,ω] ②解N步MPC ③只取第1步力 ④按xcop分到前后腿")
    print("          ⑤τ = -Jᵀ·F(雅可比转置) 变成8个关节力矩 ⑥t=1.0~1.3s施加+x 8N推力")
    print("输出说明: 只详细打印前 3 次MPC求解，之后安静仿真，结束汇总")
    print("=" * 76)
    xml = mod01.build_xml()
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    # 初始站立姿态
    q_init = []
    for leg in LEG_NAMES:
        q1, q2 = mod01.ik2(0.0, -STAND_LEN)
        q_init += [q1, q2]
    data.qpos[:3] = [0, 0, TRUNK_Z0]
    data.qpos[3:7] = [1, 0, 0, 0]
    data.qpos[7:7 + len(q_init)] = q_init
    mujoco.mj_forward(model, data)

    # 关节/执行器/脚 geom 映射
    dof_by_leg = {}
    for leg in LEG_NAMES:
        jh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_hip_joint")
        jk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_knee_joint")
        dof_by_leg[leg] = (model.jnt_dofadr[jh], model.jnt_dofadr[jk])
    foot_gid = {leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot") for leg in LEG_NAMES}
    trunk_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk")

    ctrl_every = MPC_DT
    next_ctrl = 0.0
    T_total = 3.0
    logs = {"t": [], "z": [], "vx": [], "vz": [], "pitch": [], "Fz": [], "Fx": [], "xcop": [],
            "solve_ms": [], "success": []}
    last_u = (M * G, 0.0, 0.0)
    solve_times = []
    mpc_cnt = 0
    for k in range(int(T_total / model.opt.timestep)):
        t = data.time
        # 扰动：1.0~1.3s 给躯干 8N 沿 +x 推力
        ext_fx = 8.0 if (1.0 <= t < 1.3) else 0.0
        data.xfrc_applied[trunk_bid, 0] = ext_fx if t < 1.3 else 0.0
        if abs(t - 1.0) < model.opt.timestep * 0.6:
            print("  [扰动事件] t=1.00s 起给躯干 +x 方向 8N 推力，持续0.3s（观察MPC恢复）")

        if t >= next_ctrl:
            next_ctrl += ctrl_every
            # 状态估计（简化：用真值；实际是 IMU+运动学 EKF）
            state = np.array([
                data.qpos[0], data.qpos[2], data.qvel[0], data.qvel[2],
                pitch_of(data), float(data.qvel[4])
            ])
            t0 = time.perf_counter()
            (Fz, Fx, xcop), info = mpc_solve(state, extra_Fx=ext_fx)
            ms = (time.perf_counter() - t0) * 1000
            solve_times.append(ms)
            last_u = (Fz, Fx, xcop)
            if mpc_cnt < 3:
                print(f"  [MPC求解{mpc_cnt+1}] t={t:.2f}s 状态(z={state[1]:.3f},vx={state[2]:+.2f},pitch={state[4]:+.3f}) "
                      f"→ 力(Fz={Fz:.1f}N,Fx={Fx:+.1f}N,xcop={xcop:+.3f}m) "
                      f"| SLSQP {ms:.1f}ms success={info['success']}")
            mpc_cnt += 1
            logs["solve_ms"].append(ms)
            logs["success"].append(info["success"])
            # 把总力分配到前/后腿（利用 x_cop）
            x_front, x_rear = 0.12, -0.12
            if abs(x_front - x_rear) < 1e-6:
                f_front = 0.5
            else:
                f_front = (xcop - x_rear) / (x_front - x_rear)
            f_front = max(0.0, min(1.0, f_front))
            f_rear = 1.0 - f_front
            # 力矩控制: tau = -J^T * f_ground (负号: 腿向下蹬地, 地向上推身体)
            mujoco.mj_forward(model, data)
            tau_cmd = np.zeros(model.nu)
            for leg in LEG_NAMES:
                frac = (f_front if leg in ("FL", "FR") else f_rear) / 2.0
                # 前脚 pair 每只分一半; Fx 也按同样比例分
                f_world = np.array([Fx * frac, 0.0, Fz * frac])
                # 简化: 每个 front/rear pair 均分 Fx 和 Fz
                jacp = np.zeros((3, model.nv))
                pt = data.geom_xpos[foot_gid[leg]].reshape(3, 1)
                body_of_foot = int(model.geom_bodyid[foot_gid[leg]])
                mujoco.mj_jac(model, data, jacp, None, pt, body_of_foot)
                tau_leg = jacp[:, dof_by_leg[leg]].T @ (-f_world)
                # 写回对应执行器: 执行器顺序同 leg_NAMES 的 hip/knee
                idx = LEG_NAMES.index(leg) * 2
                tau_cmd[idx] = tau_leg[0]
                tau_cmd[idx + 1] = tau_leg[1]
            # 加一点关节阻尼/姿态稳定（可选）
            dq = data.qvel[[dof_by_leg[l][0] for l in LEG_NAMES] + [dof_by_leg[l][1] for l in LEG_NAMES]]
            tau_cmd = np.clip(tau_cmd, -6, 6)
            data.ctrl[:] = tau_cmd

        mujoco.mj_step(model, data)
        if k % 10 == 0:
            logs["t"].append(t)
            logs["z"].append(float(data.qpos[2]))
            logs["vx"].append(float(data.qvel[0]))
            logs["vz"].append(float(data.qvel[2]))
            logs["pitch"].append(pitch_of(data))
            logs["Fz"].append(last_u[0]); logs["Fx"].append(last_u[1]); logs["xcop"].append(last_u[2])

    res = {
        "sim_time_s": float(data.time),
        "final_pos": data.qpos[:3].tolist(),
        "z_min": float(min(logs["z"])), "z_max": float(max(logs["z"])),
        "pitch_max_rad": float(max(abs(p) for p in logs["pitch"])),
        "vx_max": float(max(abs(v) for v in logs["vx"])),
        "mpc_solves": len(logs["solve_ms"]),
        "mpc_mean_ms": float(np.mean(logs["solve_ms"])) if logs["solve_ms"] else None,
        "mpc_success_rate": float(np.mean(logs["success"])) if logs["success"] else None,
    }
    with open(os.path.join(HERE, "result_mpc_srb.json"), "w") as f:
        json.dump(res, f, indent=2)
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    ax[0].plot(logs["t"], logs["z"], label="z(m)")
    ax[0].axhline(TRUNK_Z0, color="gray", ls="--", label="z_ref")
    ax[0].axvspan(1.0, 1.3, color="red", alpha=0.1, label="push 8N")
    ax[0].set_ylabel("height"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(logs["t"], logs["vx"], label="vx")
    ax[1].plot(logs["t"], logs["pitch"], label="pitch")
    ax[1].set_ylabel("vx/pitch"); ax[1].legend(); ax[1].grid(alpha=.3)
    ax[2].plot(logs["t"], logs["Fz"], label="Fz")
    ax[2].plot(logs["t"], logs["Fx"], label="Fx")
    ax[2].set_ylabel("MPC force (N)"); ax[2].legend(); ax[2].grid(alpha=.3)
    ax[3].plot(logs["t"], logs["xcop"], label="x_cop")
    ax[3].set_ylabel("x_cop(m)"); ax[3].set_xlabel("t(s)"); ax[3].legend(); ax[3].grid(alpha=.3)
    fig.suptitle("MuJoCo demo 02: simplified SRB convex MPC (standing + push)")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "mpc_srb.png"), dpi=120)
    print(f"[汇总] 仿真3s: z范围[{res['z_min']:.3f},{res['z_max']:.3f}]m, 最大俯仰={math.degrees(res['pitch_max_rad']):.2f}°, "
          f"推力后vx_max={res['vx_max']:.3f}m/s, MPC求解{res['mpc_solves']}次, 均值{res['mpc_mean_ms']:.1f}ms, "
          f"成功{res['mpc_success_rate']*100:.0f}% (详细仅打印前3次)")

if __name__ == "__main__":
    main()
