#!/usr/bin/env python3
"""MuJoCo 四足图示仿真 08：换成 mujoco_menagerie 的 Unitree Go2 模型
- 加载 go2_model/scene.xml（官方 Menagerie 的 Go2 模型 + 地面场景）
- 读取 keyframe "home"（站姿），用 12 个电机做 PD 姿态保持 + 小幅下蹲演示
- 用 EGL 软件渲染 → ffmpeg 输出 demo_go2.mp4
产物: demo_go2.mp4 / frames/go2_final.png / result_go2.json
"""
import os, sys, math, json, subprocess, time
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
GO2_DIR = os.path.join(HERE, "go2_model")
SCENE = os.path.join(GO2_DIR, "scene.xml")

def main():
    print("=" * 76)
    print("【Demo 08｜Unitree Go2 (mujoco_menagerie) 模型｜站姿 PD 保持 + 下蹲】")
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    print(f"模型: nq={model.nq}, nv={model.nv}, nu={model.nu}, 总质量≈{model.body_subtreemass[1]:.2f}kg, dt={model.opt.timestep}s")
    print("说明: Go2 官方模型 12 个电机(每条腿 hip侧摆+thigh髋+cal)，初始用 keyframe home 站立姿态")
    print("控制算法: 关节 PD 保持 tau=Kp(q_des-q)-Kd·dq, Kp=80, Kd=4, 力矩限幅按电机 ctrlrange;")
    print("          下蹲步骤给膝关节目标加 +0.25·sin 波形(小幅慢速) 演示模型运动")
    print("输出说明: 只详细打印前 3 个控制周期，之后安静仿真渲染，结束汇总")
    print("=" * 76)
    if model.nkey == 0:
        raise RuntimeError("Go2 scene.xml 没有 keyframe")
    mujoco.mj_resetDataKeyframe(model, data, 0)
    # 建立 actuator -> joint 的 qpos/dof 映射
    jnames = []
    jqadr = []; jdadr = []; jrange = []
    for i in range(model.nu):
        jid = model.actuator_trnid[i, 0]
        jnames.append(model.joint(jid).name)
        jqadr.append(model.jnt_qposadr[jid])
        jdadr.append(model.jnt_dofadr[jid])
    q_home = np.array([data.qpos[a] for a in jqadr], dtype=float)
    print("关节/电机顺序:", ", ".join(jnames))
    print("home关节角(rad):", np.round(q_home, 3).tolist())
    ctrl_lo = model.actuator_ctrlrange[:, 0]; ctrl_hi = model.actuator_ctrlrange[:, 1]
    kp, kd = 80.0, 4.0
    dt_ctrl = 0.01
    next_ctrl = 0.0
    T_total = 3.0
    width, height = 480, 360
    fps = 30
    frame_every = max(1, int(round((1.0 / fps) / model.opt.timestep)))
    os.makedirs(os.path.join(HERE, "frames"), exist_ok=True)
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.25]
    cam.distance = 1.2
    cam.azimuth = 135
    cam.elevation = -18
    out_mp4 = os.path.join(HERE, "demo_go2.mp4")
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out_mp4
    ], stdin=subprocess.PIPE)
    logs = {"t": [], "z": [], "pitch": []}
    ctrl_cnt = 0; nframes = 0
    for k in range(int(T_total / model.opt.timestep)):
        t = data.time
        if t >= next_ctrl:
            next_ctrl += dt_ctrl
            q = np.array([data.qpos[a] for a in jqadr])
            dq = np.array([data.qvel[a] for a in jdadr])
            q_des = q_home.copy()
            # t=1.0~2.0s 小幅下蹲：前/后腿 knee(calf) 目标同步加一点负向弯曲
            if 1.0 <= t <= 2.0:
                s = math.sin(math.pi * (t - 1.0))
                for i, nm in enumerate(jnames):
                    if nm.endswith("calf"):
                        q_des[i] += -0.25 * s
            tau = kp * (q_des - q) - kd * dq
            data.ctrl[:] = np.clip(tau, ctrl_lo, ctrl_hi)
            if ctrl_cnt < 3:
                print(f"  [控制周期{ctrl_cnt+1}] t={t:.2f}s z={data.qpos[2]:.3f}m | "
                      f"首3关节 q={np.round(q[:3],2)} q_des={np.round(q_des[:3],2)} "
                      f"tau={np.round(tau[:3],1)}Nm")
            ctrl_cnt += 1
        mujoco.mj_step(model, data)
        if k % frame_every == 0:
            renderer.update_scene(data, camera=cam)
            img = renderer.render()
            ff.stdin.write(img.astype(np.uint8).tobytes())
            nframes += 1
        if k % 50 == 0:
            logs["t"].append(t); logs["z"].append(float(data.qpos[2]))
            w, x, y, z = data.qpos[3:7]
            logs["pitch"].append(math.asin(max(-1, min(1, 2 * (w * y - z * x)))))
    renderer.update_scene(data, camera=cam)
    Image.fromarray(renderer.render()).save(os.path.join(HERE, "frames", "go2_final.png"))
    ff.stdin.close(); ff.wait(); renderer.close()
    res = {
        "model": "mujoco_menagerie/unitree_go2",
        "nq": model.nq, "nv": model.nv, "nu": model.nu,
        "mass_kg": float(model.body_subtreemass[1]),
        "sim_time_s": float(data.time),
        "final_pos": data.qpos[:3].tolist(),
        "z_min": float(min(logs["z"])), "z_max": float(max(logs["z"])),
        "pitch_max_rad": float(max(abs(p) for p in logs["pitch"])),
        "frames": nframes, "mp4": "demo_go2.mp4",
    }
    with open(os.path.join(HERE, "result_go2.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"[汇总] Go2 仿真3s: z范围[{res['z_min']:.3f},{res['z_max']:.3f}]m, "
          f"最大俯仰={math.degrees(res['pitch_max_rad']):.2f}°, 渲染{nframes}帧 → demo_go2.mp4 ({os.path.getsize(out_mp4)}字节)")

if __name__ == "__main__":
    main()
