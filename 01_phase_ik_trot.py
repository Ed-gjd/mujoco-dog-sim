#!/usr/bin/env python3
"""MuJoCo 四足图示仿真 01：相位表 + 解析 IK 的 trot 行走
- 自己用 XML 搭一个 4 腿 × 2 关节(髋/膝)的简化四足
- 相位表: trot 对角腿同相 (FL+RR 一组, FR+RL 一组)
- 解析 IK: 给足端(相对髋的 x,z) -> 髋/膝角度
- 执行器: 电机 + Python 里做 PD 位置环 (模拟总线舵机的位置控制)
产物: phase_ik_trot.png / result.json
"""
import json, math, os
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
L1 = L2 = 0.11          # 大腿/小腿长度(m)
STAND_LEN = 0.21        # 站立时髋到足端垂直距离(m)
TRUNK_Z0 = 0.256        # 初始躯干高度(m, 足端球半径0.016接触地面)
LEG_NAMES = ["FL", "FR", "RL", "RR"]
# 腿的髋关节安装位置(相对躯干中心)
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
      <body name="{name}_hip" pos="{x} {y} {z}">
        <joint name="{name}_hip_joint" type="hinge" axis="0 1 0" range="-1.3 1.3" limited="true" damping="0.02"/>
        <geom name="{name}_thigh" type="capsule" fromto="0 0 0 0 0 {-L1}" size="0.014" mass="0.18" rgba="0.85 0.4 0.2 1"/>
        <body name="{name}_knee" pos="0 0 {-L1}">
          <joint name="{name}_knee_joint" type="hinge" axis="0 1 0" range="-2.2 2.2" limited="true" damping="0.02"/>
          <geom name="{name}_shin" type="capsule" fromto="0 0 0 0 0 {-L2}" size="0.012" mass="0.12" rgba="0.2 0.6 0.9 1"/>
          <geom name="{name}_foot" type="sphere" pos="0 0 {-L2}" size="0.016" mass="0.04" rgba="0.1 0.1 0.1 1" friction="0.8 0.005 0.0001"/>
        </body>
      </body>""")
    actuators = []
    for name in LEG_NAMES:
        actuators.append(f'    <motor name="{name}_hip_motor" joint="{name}_hip_joint" gear="1" ctrllimited="true" ctrlrange="-6 6"/>')
        actuators.append(f'    <motor name="{name}_knee_motor" joint="{name}_knee_joint" gear="1" ctrllimited="true" ctrlrange="-6 6"/>')
    return f"""<mujoco model="sim_quadruped">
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

def ik2(x, z):
    """2 连杆解析 IK。足端相对髋的 (x 前, z 上) -> (hip, knee) 角(rad)"""
    # 我们的几何: 关节绕 y 轴, 下垂向量在 x 方向为 -L sin(q)
    # 令 (X,Z)=(-x,-z), 则 X=L1 sin(q1)+L2 sin(q1+q2), Z=L1 cos(q1)+L2 cos(q1+q2)
    X, Z = -x, -z
    r = math.hypot(X, Z)
    r = min(r, L1 + L2 - 1e-6)
    c = (r * r - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    q2 = math.acos(max(-1.0, min(1.0, c)))      # 选膝关节正方向
    q1 = math.atan2(X, Z) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    return q1, q2

def fk2(q1, q2):
    """验证用: 返回足端相对髋(x,z)"""
    x = -L1 * math.sin(q1) - L2 * math.sin(q1 + q2)
    z = -L1 * math.cos(q1) - L2 * math.cos(q1 + q2)
    return x, z

def phase_of(t, leg, T_gait=0.6, gait="trot"):
    phi = (t / T_gait) % 1.0
    if gait == "trot":
        off = 0.0 if leg in ("FL", "RR") else 0.5   # 对角腿同相
    elif gait == "walk":
        off = {"FL": 0.0, "RR": 0.25, "FR": 0.5, "RL": 0.75}[leg]
    else:
        off = 0.0
    return (phi + off) % 1.0

def foot_target(t, leg, stride=0.055, lift=0.045, T_gait=0.6, duty=0.5,
                stand_z=-STAND_LEN, gait="trot"):
    """返回足端相对髋的 (x,z) 目标与相位"""
    phi = phase_of(t, leg, T_gait, gait)
    if phi < duty:                      # 支撑相: 脚相对身体向后划
        s = phi / duty
        x = stride * (0.5 - s)
        z = stand_z
        stance = True
    else:                               # 摆动相: 摆线抬腿从前向后? 从后(-) -> 前(+)
        s = (phi - duty) / (1.0 - duty)
        x = stride * (-0.5 + s)
        z = stand_z + lift * math.sin(math.pi * s)
        stance = False
    return x, z, phi, stance

def main():
    print("=" * 76)
    print("【Demo 01｜相位表 + 解析 IK｜trot 四足】")
    print(f"模型参数: 大腿L1=小腿L2={L1} m, 站立髋-足距离={STAND_LEN} m, 初始躯干高={TRUNK_Z0} m")
    print("步态参数: trot(对角步态)周期 T=0.6s, 支撑占比 duty=0.5, 步幅 stride=0.055m, 抬腿高 lift=0.045m")
    print("相位表: FL/RR 相位=0, FR/RL 相位=0.5; φ<duty→支撑相(脚向后划), φ>=duty→摆动相(摆线抬腿)")
    print("算法过程: ①按时间算每条腿相位φ ②查相位表得支撑/摆动+足端轨迹(x,z)")
    print("          ③解析IK把(x,z)换算成髋/膝角 ④PD位置环 tau=Kp(q_des-q)-Kd·dq (Kp=28,Kd=1.6,±6Nm)")
    print("输出说明: 仅详细打印前 3 个控制周期(重复步骤示例)，之后安静仿真，结束给汇总")
    print("=" * 76)
    xml = build_xml()
    with open(os.path.join(HERE, "quadruped.xml"), "w") as f:
        f.write(xml)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    # 初始站立姿态: 全部腿用 IK 放到 (0, stand_z)
    q_init = []
    for leg in LEG_NAMES:
        q1, q2 = ik2(0.0, -STAND_LEN)
        q_init += [q1, q2]
    # qpos: [x,y,z, qw,qx,qy,qz, 8 joint angles]
    data.qpos[:3] = [0, 0, TRUNK_Z0]
    data.qpos[3:7] = [1, 0, 0, 0]
    data.qpos[7:7 + len(q_init)] = q_init
    # 关节地址映射
    jids = {}
    for leg in LEG_NAMES:
        jids[leg + "_hip"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, leg + "_hip_joint")
        jids[leg + "_knee"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, leg + "_knee_joint")
    # 执行器映射
    act_ids = []
    for leg in LEG_NAMES:
        act_ids.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, leg + "_hip_motor"))
        act_ids.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, leg + "_knee_motor"))
    # 关节 qpos/qvel 地址
    jadr = []
    for leg in LEG_NAMES:
        for suf in ("_hip", "_knee"):
            jid = jids[leg + suf]
            jadr.append((model.jnt_qposadr[jid], model.jnt_dofadr[jid]))
    # IK 自检
    for leg in LEG_NAMES:
        q1, q2 = ik2(0.02, -0.20)
        fx, fz = fk2(q1, q2)
        assert abs(fx - 0.02) < 1e-6 and abs(fz + 0.20) < 1e-6, (fx, fz)

    kp, kd = 28.0, 1.6
    T_total = 3.0
    ctrl_every = 0.01   # 100Hz 控制器
    next_ctrl = 0.0
    logs = {"t": [], "x": [], "z": [], "vx": [], "pitch": [], "phase": {l: [] for l in LEG_NAMES},
            "stance": {l: [] for l in LEG_NAMES}, "foot_z": {l: [] for l in LEG_NAMES},
            "ctrl": [], "q_des": []}
    q_des_cur = np.array(q_init)
    ctrl_cnt = 0
    nsteps = int(T_total / model.opt.timestep)
    for k in range(nsteps):
        t = data.time
        if t >= next_ctrl:
            next_ctrl += ctrl_every
            q_des = []
            for i, leg in enumerate(LEG_NAMES):
                fx, fz, phi, stance = foot_target(t, leg)
                q1, q2 = ik2(fx, fz)
                q_des += [q1, q2]
                logs["phase"][leg].append(phi)
                logs["stance"][leg].append(stance)
                logs["foot_z"][leg].append(fz)
            q_des_cur = np.array(q_des)
            q = np.array([data.qpos[a] for a, _ in jadr])
            dq = np.array([data.qvel[a] for _, a in jadr])
            tau = kp * (q_des_cur - q) - kd * dq
            tau = np.clip(tau, -6, 6)
            data.ctrl[:] = tau
            logs["q_des"].append(q_des_cur.tolist())
            if ctrl_cnt < 3:
                leg = LEG_NAMES[ctrl_cnt % 4]
                fx, fz, phi, stance = foot_target(t, leg)
                print(f"  [控制周期{ctrl_cnt+1}] t={t:.2f}s | 示例腿 {leg}: φ={phi:.2f} "
                      f"{'支撑' if stance else '摆动'} -> 足端(x={fx:+.3f}, z={fz:+.3f})m -> "
                      f"IK(髋={q_des_cur[0]:+.2f}, 膝={q_des_cur[1]:+.2f})rad | "
                      f"实测q={q[0]:+.2f},{q[1]:+.2f} -> 力矩τ={tau[0]:+.2f},{tau[1]:+.2f}Nm")
            ctrl_cnt += 1
        mujoco.mj_step(model, data)
        # 记录 50Hz
        if k % 10 == 0:
            logs["t"].append(t)
            logs["x"].append(float(data.qpos[0]))
            logs["z"].append(float(data.qpos[2]))
            logs["vx"].append(float(data.qvel[0]))
            w, x, y, z = data.qpos[3:7]
            # pitch 近似: 取躯干 x 轴在世界的方向
            # R20 = 2(xz - wy); pitch = asin(R20) 近似小角度
            pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
            logs["pitch"].append(float(pitch))
    res = {
        "sim_time_s": float(data.time),
        "final_pos": data.qpos[:3].tolist(),
        "final_vx": float(data.qvel[0]),
        "max_abs_pitch_rad": float(max(abs(p) for p in logs["pitch"])),
        "distance_x_m": float(data.qpos[0]),
        "n_ctrl_steps": len(logs["q_des"]),
    }
    with open(os.path.join(HERE, "result_phase_ik.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"[汇总] 仿真3s: 前进 x={res['distance_x_m']:.3f}m, 躯干z={res['final_pos'][2]:.3f}m, "
          f"最大俯仰={math.degrees(res['max_abs_pitch_rad']):.2f}°, 控制周期={res['n_ctrl_steps']}（详细仅打印前3次）")
    # plotting
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(logs["t"], logs["x"], label="x(m)")
    ax[0].plot(logs["t"], logs["z"], label="z(m)")
    ax[0].set_ylabel("trunk pos (m)"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(logs["t"], logs["vx"], label="vx(m/s)")
    ax[1].plot(logs["t"], logs["pitch"], label="pitch(rad)")
    ax[1].set_ylabel("vx / pitch"); ax[1].legend(); ax[1].grid(alpha=.3)
    # phase & stance density
    t_phase = np.linspace(0, 1, 200)
    for leg in LEG_NAMES:
        ph = np.array(logs["phase"][leg])[:min(len(logs["t"]), 300)]
        ax[2].plot(np.arange(len(ph)) * ctrl_every, ph, label=leg)
    ax[2].set_ylabel("phase"); ax[2].set_xlabel("t(s)"); ax[2].legend(ncol=4); ax[2].grid(alpha=.3)
    fig.suptitle("MuJoCo demo 01: trot phase table + analytic IK")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "phase_ik_trot.png"), dpi=120)
    # print(json.dumps(res, indent=2))  # 需要原始JSON时取消注释

if __name__ == "__main__":
    main()
