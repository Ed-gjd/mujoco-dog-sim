#!/usr/bin/env python3
"""MuJoCo 四足图示仿真 03：3 自由度腿 (髋侧摆 abduct + 髋俯仰 + 膝) + 3D 解析 IK + trot 相位表
产物: quadruped3d.xml / phase_ik_3dof.png / result_phase_ik_3dof.json
"""
import json, math, os
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
L1 = L2 = 0.11
STAND_LEN = 0.21
TRUNK_Z0 = 0.256
LEG_NAMES = ["FL", "FR", "RL", "RR"]
HIP_POS = {
    "FL": (0.12,  0.09, -0.03),
    "FR": (0.12, -0.09, -0.03),
    "RL": (-0.12,  0.09, -0.03),
    "RR": (-0.12, -0.09, -0.03),
}

def build_xml():
    legs_xml = []
    for name in LEG_NAMES:
        x, y, z = HIP_POS[name]
        legs_xml.append(f"""
      <body name="{name}_abd" pos="{x} {y} {z}">
        <joint name="{name}_abd_joint" type="hinge" axis="1 0 0" range="-0.6 0.6" limited="true" damping="0.02"/>
        <geom name="{name}_hipgeom" type="sphere" size="0.022" mass="0.05" rgba="0.7 0.7 0.3 1"/>
        <body name="{name}_hip" pos="0 0 0">
          <joint name="{name}_hip_joint" type="hinge" axis="0 1 0" range="-1.3 1.3" limited="true" damping="0.02"/>
          <geom name="{name}_thigh" type="capsule" fromto="0 0 0 0 0 {-L1}" size="0.014" mass="0.18" rgba="0.85 0.4 0.2 1"/>
          <body name="{name}_knee" pos="0 0 {-L1}">
            <joint name="{name}_knee_joint" type="hinge" axis="0 1 0" range="-2.2 2.2" limited="true" damping="0.02"/>
            <geom name="{name}_shin" type="capsule" fromto="0 0 0 0 0 {-L2}" size="0.012" mass="0.12" rgba="0.2 0.6 0.9 1"/>
            <geom name="{name}_foot" type="sphere" pos="0 0 {-L2}" size="0.016" mass="0.04" rgba="0.1 0.1 0.1 1" friction="0.8 0.005 0.0001"/>
          </body>
        </body>
      </body>""")
    actuators = []
    for name in LEG_NAMES:
        for j in ("abd", "hip", "knee"):
            actuators.append(f'    <motor name="{name}_{j}_motor" joint="{name}_{j}_joint" gear="1" ctrllimited="true" ctrlrange="-6 6"/>')
    return f"""<mujoco model="sim_quadruped3d">
  <option timestep="0.002" gravity="0 0 -9.81" iterations="50" solver="Newton"/>
  <worldbody>
    <geom name="floor" type="plane" size="6 6 0.1" friction="0.9 0.005 0.0001" rgba="0.85 0.9 0.85 1"/>
    <light pos="0 0 3" dir="0 0 -1"/>
    <body name="trunk" pos="0 0 {TRUNK_Z0}">
      <freejoint name="root"/>
      <geom name="trunk_geom" type="box" size="0.16 0.08 0.035" mass="3.0" rgba="0.25 0.45 0.8 1"/>
      {''.join(legs_xml)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(actuators)}
  </actuator>
</mujoco>"""

def ik3(x, y, z):
    """足端相对髋 (x前, y左, z上) -> (abd, hip, knee)"""
    alpha = math.atan2(y, -z)
    r_yz = math.hypot(y, z)              # 侧摆平面内分量
    R = math.sqrt(x * x + y * y + z * z) # 髋到足端真实距离(2连杆)
    R = min(R, L1 + L2 - 1e-6)
    c = (R * R - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    gamma = math.acos(max(-1.0, min(1.0, c)))
    beta = math.atan2(-x, r_yz) - math.atan2(L2 * math.sin(gamma), L1 + L2 * math.cos(gamma))
    return alpha, beta, gamma

def fk3(alpha, beta, gamma):
    vx = -L1 * math.sin(beta) - L2 * math.sin(beta + gamma)
    r = L1 * math.cos(beta) + L2 * math.cos(beta + gamma)
    return vx, r * math.sin(alpha), -r * math.cos(alpha)

def phase_of(t, leg, T_gait=0.6, gait="trot"):
    phi = (t / T_gait) % 1.0
    if gait == "trot":
        off = 0.0 if leg in ("FL", "RR") else 0.5
    elif gait == "walk":
        off = {"FL": 0.0, "RR": 0.25, "FR": 0.5, "RL": 0.75}[leg]
    else:
        off = 0.0
    return (phi + off) % 1.0

def foot_target(t, leg, stride=0.055, lift=0.045, T_gait=0.6, duty=0.5, gait="trot"):
    phi = phase_of(t, leg, T_gait, gait)
    if phi < duty:
        s = phi / duty
        x, y, z = stride * (0.5 - s), 0.0, -STAND_LEN
        stance = True
    else:
        s = (phi - duty) / (1.0 - duty)
        x = stride * (-0.5 + s)
        y = 0.0
        z = -STAND_LEN + lift * math.sin(math.pi * s)
        stance = False
    return x, y, z, phi, stance

def main():
    print("=" * 76)
    print("【Demo 03｜3自由度腿 + 3D解析IK + trot 相位表】")
    print(f"模型参数: 大腿L1=小腿L2={L1} m, 每条腿 = 髋侧摆(abd)+髋俯仰(hip)+膝(knee) 3关节")
    print("步态参数: trot 对角步态 T=0.6s, duty=0.5, stride=0.055m, lift=0.045m, 站立距离=0.21m")
    print("3D IK 过程: ①由足端(y,z)求侧摆 α=atan2(y,-z) ②求腿平面长度 r_yz=hypot(y,z), 总距 R=√(x²+y²+z²)")
    print("            ③余弦定理求膝γ ④atan2求髋β; 反算 FK 自检")
    print("控制: PD位置环 tau=Kp(q_des-q)-Kd·dq, Kp=25, Kd=1.5, ±6Nm, 100Hz")
    print("输出说明: 只详细打印前 3 个控制周期，之后安静仿真，结束汇总")
    print("=" * 76)
    xml = build_xml()
    with open(os.path.join(HERE, "quadruped3d.xml"), "w") as f:
        f.write(xml)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    # IK 自检
    for tgt in [(0.02, 0.0, -0.20), (0.0, 0.03, -0.20), (0.0, 0.0, -0.21)]:
        a, b, g = ik3(*tgt)
        fxk, fyk, fzk = fk3(a, b, g)
        assert abs(fxk - tgt[0]) < 1e-5 and abs(fyk - tgt[1]) < 1e-5 and abs(fzk - tgt[2]) < 1e-5, (tgt, fxk, fyk, fzk)
    jadr = []
    for leg in LEG_NAMES:
        for suf in ("_abd", "_hip", "_knee"):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, leg + suf + "_joint")
            jadr.append((model.jnt_qposadr[jid], model.jnt_dofadr[jid]))
    q_init = []
    for leg in LEG_NAMES:
        a, b, g = ik3(0.0, 0.0, -STAND_LEN)
        q_init += [a, b, g]
    data.qpos[:3] = [0, 0, TRUNK_Z0]
    data.qpos[3:7] = [1, 0, 0, 0]
    for i, (qa, _) in enumerate(jadr):
        data.qpos[qa] = q_init[i]
    kp, kd = 25.0, 1.5
    T_total = 3.0
    ctrl_every = 0.01
    next_ctrl = 0.0
    logs = {"t": [], "x": [], "z": [], "vx": [], "pitch": [], "q_des": []}
    ctrl_cnt = 0
    for k in range(int(T_total / model.opt.timestep)):
        t = data.time
        if t >= next_ctrl:
            next_ctrl += ctrl_every
            q_des = []
            for leg in LEG_NAMES:
                x, y, z, phi, stance = foot_target(t, leg)
                a, b, g = ik3(x, y, z)
                q_des += [a, b, g]
            q_des = np.array(q_des)
            q = np.array([data.qpos[qa] for qa, _ in jadr])
            dq = np.array([data.qvel[qa] for _, qa in jadr])
            tau = np.clip(kp * (q_des - q) - kd * dq, -6, 6)
            data.ctrl[:] = tau
            logs["q_des"].append(q_des.tolist())
            if ctrl_cnt < 3:
                leg = LEG_NAMES[ctrl_cnt % 4]
                fx, fy, fz, phi, stance = foot_target(t, leg)
                a, b, g = ik3(fx, fy, fz)
                q = np.array([data.qpos[qa] for qa, _ in jadr])
                dq = np.array([data.qvel[qa] for _, qa in jadr])
                print(f"  [控制周期{ctrl_cnt+1}] t={t:.2f}s | {leg}: φ={phi:.2f} {'支撑' if stance else '摆动'} "
                      f"目标(x={fx:+.3f},y={fy:+.3f},z={fz:+.3f}) -> IK(abd={a:+.2f},hip={b:+.2f},knee={g:+.2f}) "
                      f"实测=({q[0]:+.2f},{q[1]:+.2f},{q[2]:+.2f}) -> τ=({tau[0]:+.2f},{tau[1]:+.2f},{tau[2]:+.2f})Nm")
            ctrl_cnt += 1
        mujoco.mj_step(model, data)
        if k % 10 == 0:
            logs["t"].append(t)
            logs["x"].append(float(data.qpos[0]))
            logs["z"].append(float(data.qpos[2]))
            logs["vx"].append(float(data.qvel[0]))
            w, x, y, z = data.qpos[3:7]
            logs["pitch"].append(float(math.asin(max(-1, min(1, 2 * (w * y - z * x))))))
    res = {
        "sim_time_s": float(data.time),
        "final_pos": data.qpos[:3].tolist(),
        "distance_x_m": float(data.qpos[0]),
        "max_abs_pitch_rad": float(max(abs(p) for p in logs["pitch"])),
        "max_abs_roll_equiv_note": "see plot",
        "n_ctrl_steps": len(logs["q_des"]),
    }
    with open(os.path.join(HERE, "result_phase_ik_3dof.json"), "w") as f:
        json.dump(res, f, indent=2)
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(logs["t"], logs["x"], label="x(m)")
    ax[0].plot(logs["t"], logs["z"], label="z(m)")
    ax[0].legend(); ax[0].grid(alpha=.3); ax[0].set_ylabel("trunk pos")
    ax[1].plot(logs["t"], logs["vx"], label="vx")
    ax[1].plot(logs["t"], logs["pitch"], label="pitch")
    ax[1].legend(); ax[1].grid(alpha=.3); ax[1].set_ylabel("vx/pitch")
    t_q = np.arange(len(logs["q_des"])) * ctrl_every
    ax[2].plot(t_q, np.array(logs["q_des"])[:, 0], label="FL_abd")
    ax[2].plot(t_q, np.array(logs["q_des"])[:, 1], label="FL_hip")
    ax[2].plot(t_q, np.array(logs["q_des"])[:, 2], label="FL_knee")
    ax[2].legend(); ax[2].grid(alpha=.3); ax[2].set_ylabel("FL joint targets(rad)"); ax[2].set_xlabel("t(s)")
    fig.suptitle("MuJoCo demo 03: 3-DOF legs + 3D analytic IK + trot")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "phase_ik_3dof.png"), dpi=120)
    print(f"[汇总] 仿真3s: 前进 x={res['distance_x_m']:.3f}m, 躯干z={res['final_pos'][2]:.3f}m, "
          f"最大俯仰={math.degrees(res['max_abs_pitch_rad']):.2f}°, 控制周期={res['n_ctrl_steps']}（详细仅打印前3次）")

if __name__ == "__main__":
    main()
