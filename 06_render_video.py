#!/usr/bin/env python3
"""MuJoCo mp4 渲染：3DOF 四足 trot (相位表 + 3D IK)
用 EGL 软件渲染到帧，经 ffmpeg(libx264) 编码为 mp4。
产物: demo_3dof_trot.mp4 / frames/demo_3dof_final.png
"""
import os, sys, math, subprocess, importlib
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
m03 = importlib.import_module("03_phase_ik_3dof")

def main():
    model = mujoco.MjModel.from_xml_string(m03.build_xml())
    data = mujoco.MjData(model)
    jadr = []
    for leg in m03.LEG_NAMES:
        for suf in ("_abd", "_hip", "_knee"):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, leg + suf + "_joint")
            jadr.append((model.jnt_qposadr[jid], model.jnt_dofadr[jid]))
    q_init = []
    for leg in m03.LEG_NAMES:
        a, b, g = m03.ik3(0.0, 0.0, -m03.STAND_LEN)
        q_init += [a, b, g]
    data.qpos[:3] = [0, 0, m03.TRUNK_Z0]
    data.qpos[3:7] = [1, 0, 0, 0]
    for i, (qa, _) in enumerate(jadr):
        data.qpos[qa] = q_init[i]
    kp, kd = 25.0, 1.5
    T_total = 3.0
    ctrl_every = 0.01
    next_ctrl = 0.0
    width, height = 480, 360
    fps = 30
    frame_every = max(1, int(round((1.0 / fps) / model.opt.timestep)))
    os.makedirs(os.path.join(HERE, "frames"), exist_ok=True)
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.08, 0, 0.15]
    cam.distance = 0.85
    cam.azimuth = 135
    cam.elevation = -18
    # ffmpeg pipe
    out_mp4 = os.path.join(HERE, "demo_3dof_trot.mp4")
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out_mp4
    ], stdin=subprocess.PIPE)
    nframes = 0
    for k in range(int(T_total / model.opt.timestep)):
        t = data.time
        if t >= next_ctrl:
            next_ctrl += ctrl_every
            q_des = []
            for leg in m03.LEG_NAMES:
                x, y, z, phi, st = m03.foot_target(t, leg)
                a, b, g = m03.ik3(x, y, z)
                q_des += [a, b, g]
            q = np.array([data.qpos[qa] for qa, _ in jadr])
            dq = np.array([data.qvel[qa] for _, qa in jadr])
            data.ctrl[:] = np.clip(kp * (np.array(q_des) - q) - kd * dq, -6, 6)
        mujoco.mj_step(model, data)
        if k % frame_every == 0:
            renderer.update_scene(data, camera=cam)
            img = renderer.render()
            ff.stdin.write(img.astype(np.uint8).tobytes())
            nframes += 1
            if k % (frame_every * 15) == 0:
                Image.fromarray(img).save(os.path.join(HERE, "frames", f"t{k:04d}.png"))
    renderer.update_scene(data, camera=cam)
    Image.fromarray(renderer.render()).save(os.path.join(HERE, "frames", "demo_3dof_final.png"))
    ff.stdin.close()
    ff.wait()
    renderer.close()
    print("frames", nframes, "mp4", out_mp4, os.path.getsize(out_mp4))

if __name__ == "__main__":
    main()
