#!/usr/bin/env python3
"""生成算法含义示意图（中文标注，PNG）→ diagrams/
01 IK 几何  02 步态相位图(trot/walk)  03 足端轨迹
04 控制层级(位置/速度/电流)  05 SRB-MPC 与滚动时域
"""
import os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "diagrams")
os.makedirs(OUT, exist_ok=True)
from matplotlib import font_manager as fm
# 明确加载 Windows 微软雅黑(含中文/拉丁/希腊/数学符号)，避免中文缺字变成方块
FONT_PATH = os.environ.get("CJK_FONT", "")
if FONT_PATH and os.path.exists(FONT_PATH):
    fm.fontManager.addfont(FONT_PATH)
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def fig_ik():
    L1 = L2 = 1.0
    hip = np.array([0, 0])
    # choose q1=-0.4,q2=0.9; foot pos
    q1, q2 = -0.4, 0.9
    knee = hip + np.array([-L1 * math.sin(q1), -L1 * math.cos(q1)])
    foot = knee + np.array([-L2 * math.sin(q1 + q2), -L2 * math.cos(q1 + q2)])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([hip[0], knee[0]], [hip[1], knee[1]], "o-", lw=4, color="#2b6cb0", label="大腿 L1")
    ax.plot([knee[0], foot[0]], [knee[1], foot[1]], "o-", lw=4, color="#dd6b20", label="小腿 L2")
    ax.plot([hip[0], foot[0]], [hip[1], foot[1]], "--", color="gray", label="目标向量 (x,z)")
    ax.axhline(0, color="gray", lw=0.8); ax.axvline(0, color="gray", lw=0.8)
    ax.annotate("髋关节 q1\n(hip)", hip, xytext=(0.15, 0.2), fontsize=11,
                arrowprops=dict(arrowstyle="->"))
    ax.annotate("膝关节 q2\n(knee)", knee, xytext=(knee[0] - 0.55, knee[1] + 0.2), fontsize=11,
                arrowprops=dict(arrowstyle="->"))
    ax.annotate("足端目标 (x,z)\n给定→反求q1,q2", foot, xytext=(foot[0] + 0.15, foot[1] - 0.05), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="#c53030"))
    ax.text(0.55, -0.35, "IK 核心：\ncos(q2)=(x²+z²−L1²−L2²)/(2L1L2)\nq1=atan2(x,−z)−atan2(L2 sinq2, L1+L2 cosq2)",
            fontsize=11, bbox=dict(boxstyle="round", fc="#edf2f7"))
    ax.set_xlim(-0.8, 1.6); ax.set_ylim(-1.8, 0.9); ax.set_aspect("equal")
    ax.set_title("逆运动学 IK：给足端位置 → 求关节角度", fontsize=14)
    ax.grid(alpha=.25); ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "01_IK几何.png"), dpi=130); plt.close(fig)

def fig_gait():
    t = np.linspace(0, 1, 1000)
    legs = ["FL", "FR", "RL", "RR"]
    fig, axs = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for ax, name, duty, offs in [
        (axs[0], "trot（对角小跑，duty=0.5）", 0.5, {"FL":0, "RR":0, "FR":0.5, "RL":0.5}),
        (axs[1], "walk（静态走，duty=0.75）", 0.75, {"FL":0, "RR":0.25, "FR":0.5, "RL":0.75})]:
        for i, leg in enumerate(legs):
            phi = (t + offs[leg]) % 1.0
            stance = phi < duty
            ax.fill_between(t, i, i + 0.8, where=stance, color="#3182ce", alpha=.8)
            ax.fill_between(t, i, i + 0.8, where=~stance, color="#f6ad55", alpha=.8)
            ax.text(-0.03, i + 0.35, leg, ha="right", va="center", fontsize=11)
        ax.set_ylim(-0.2, 4.2); ax.set_yticks([])
        ax.set_title(name, fontsize=13, loc="left")
        ax.set_xlim(0, 1); ax.set_xlabel("一个步态周期的相位 φ")
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color="#3182ce", label="支撑相 stance（脚着地）"),
                           Patch(color="#f6ad55", label="摆动相 swing（抬腿）")],
                  loc="upper right", ncol=2, fontsize=10)
    fig.suptitle("步态相位表：每条腿什么时候着地/抬腿", fontsize=14)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "02_步态相位表.png"), dpi=130); plt.close(fig)

def fig_traj():
    phi = np.linspace(0, 1, 500)
    duty = 0.5; stride = 0.055; lift = 0.045
    x = np.where(phi < duty, stride * (0.5 - phi / duty),
                 stride * (-0.5 + (phi - duty) / (1 - duty)))
    z = np.where(phi < duty, 0, lift * np.sin(np.pi * (phi - duty) / (1 - duty)))
    fig, axs = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    axs[0].plot(phi, x * 100, color="#2b6cb0"); axs[0].set_ylabel("足端 x (cm)")
    axs[0].axvline(duty, color="gray", ls="--"); axs[0].grid(alpha=.3)
    axs[0].set_title("足端水平轨迹：支撑相匀速后划 / 摆动相前摆")
    axs[1].plot(phi, z * 100, color="#dd6b20"); axs[1].set_ylabel("抬腿 z (cm)")
    axs[1].axvline(duty, color="gray", ls="--"); axs[1].grid(alpha=.3)
    axs[1].set_xlabel("相位 φ（0~0.5 支撑，0.5~1 摆动）")
    axs[1].set_title(f"抬腿曲线：摆线 h·sin(πs)，步幅={stride*100:.1f}cm，抬腿={lift*100:.1f}cm")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "03_足端轨迹.png"), dpi=130); plt.close(fig)

def fig_stack():
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axis("off")
    boxes = [
        (0.02, "上层规划\n速度/高度/姿态\n步态相位表·IK·MPC·WBC", "#bee3f8"),
        (0.26, "位置环\n目标角度 q_des\nP/PID + 轨迹插值", "#c6f6d5"),
        (0.50, "速度环\n目标角速度/转速\nPI + 编码器测速", "#fefcbf"),
        (0.74, "电流/力矩环\nFOC 电流 PI\nτ=Kt·Iq", "#fed7d7"),
    ]
    for x, txt, col in boxes:
        b = FancyBboxPatch((x, 0.42), 0.20, 0.34, boxstyle="round,pad=0.012",
                           fc=col, ec="#2d3748", lw=1.5)
        ax.add_patch(b); ax.text(x+0.10, 0.59, txt, ha="center", va="center", fontsize=11)
    for x in (0.22, 0.46, 0.70):
        ax.add_patch(FancyArrowPatch((x, 0.59), (x+0.04, 0.59), arrowstyle="->", mutation_scale=18))
    ax.annotate("电机/舵机 + 编码器/电位器 + IMU", xy=(0.84, 0.30), xytext=(0.52, 0.13),
                fontsize=11, arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2"))
    ax.annotate("反馈", xy=(0.30, 0.42), xytext=(0.50, 0.13), fontsize=11,
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.2"))
    ax.text(0.02, 0.20, "quadruped-Lite：只对外暴露【位置层】（motor/leg/arm 目标角）\n"
                        "舵机内部有位置 PID；速度层只有粗调 motor_speed/pace；\n"
                        "电流/力矩环 + FOC 不开放（需 ODRI/Mini Cheetah 类硬件）",
            fontsize=11, bbox=dict(boxstyle="round", fc="#fffaf0"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.9)
    ax.set_title("运控层级：从位置到速度到电流（串级闭环）", fontsize=14)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "04_控制层级.png"), dpi=130); plt.close(fig)

def fig_mpc():
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios":[1,1.4]})
    ax = axs[0]
    ax.set_aspect("equal")
    # SRB body at origin, feet contacts
    ax.add_patch(patches.Circle((0, 0.6), 0.18, fc="#bee3f8", ec="#2b6cb0", lw=2))
    ax.text(0, 0.6, "SRB\nM, I", ha="center", va="center", fontsize=11)
    ax.axhline(0, color="gray", lw=1.5)
    ax.text(1.0, 0.03, "地面", fontsize=10)
    for fx in (-0.8, -0.3, 0.3, 0.8):
        ax.annotate("", xy=(fx, 0.48), xytext=(fx, 0.05),
                    arrowprops=dict(arrowstyle="->", lw=2, color="#c53030"))
        ax.text(fx, 0.52, f"F{['1','2','3','4'][int((fx+0.8)/0.3)%4]}", fontsize=10, ha="center")
    # friction cone
    for s in (-1, 1):
        ax.plot([0.8, 0.8 + 0.18*s], [0, 0.25], color="#718096", ls="--")
    ax.text(-1.1, 1.05, "SRB 单刚体模型：\n• M·a = ΣF + Mg\n• I·θ'' = Σ(r×F)（角加速度）\n• 约束：Fz≥0, |Fx|≤μFz\n• 只算 6D 状态+接触力",
            fontsize=10, bbox=dict(boxstyle="round", fc="#edf2f7"))
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-0.1, 1.5)
    ax.set_title("单刚体 SRB 近似（脚只看成接触力）", fontsize=12)
    # right: receding horizon
    ax = axs[1]
    for row in range(3):
        t0 = row * 1.2
        ax.plot([t0, t0+6], [row, row], "-", color="#a0aec0", lw=6, solid_capstyle="butt")
        ax.plot([t0, t0+1.2], [row, row], "-", color="#3182ce", lw=8, solid_capstyle="butt")
        ax.plot([t0+1.2, t0+2.0], [row, row], "-", color="#e53e3e", lw=8, solid_capstyle="butt")
        ax.text(t0-0.3, row, f"t={row*0.02:.2f}s", ha="right", va="center", fontsize=9)
        ax.text(t0+1.6, row+0.25, "只执行第一拍", fontsize=9, color="#e53e3e")
        ax.text(t0+3.5, row+0.25, "预测 N=8 步 → 丢掉，下一步重算", fontsize=9, color="#4a5568")
    ax.set_xlim(-1, 8); ax.set_ylim(-0.8, 2.9); ax.set_yticks([])
    ax.set_xlabel("时间 (每步 dt=0.02s，滚动前移)")
    ax.set_title("MPC 滚动时域：看 8 步，只做第 1 步，再重算", fontsize=12)
    ax.grid(axis="x", alpha=.3)
    fig.suptitle("模型预测控制 MPC：用简化模型向前预测 + 约束优化 + 滚动执行", fontsize=14)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "05_SRB_MPC滚动时域.png"), dpi=130); plt.close(fig)

if __name__ == "__main__":
    fig_ik(); fig_gait(); fig_traj(); fig_stack(); fig_mpc()
    print("diagrams written to", OUT)
    for f in sorted(os.listdir(OUT)): print(" ", f)
