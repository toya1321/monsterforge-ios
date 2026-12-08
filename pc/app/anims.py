"""Procedural animation clips for the three skeleton templates.

A pose is {bone: (x, y, z) degrees}: the bone turns by Ry(y)·Rx(x)·Rz(z) about axes of the *base pose*
(arms lowered), so  x<0 swings a downward limb forward,  z>0 lifts a left limb sideways (mirror for right),
x>0 bends a knee back / leans an upward bone forward.
"""
import math
import numpy as np

FPS = 30


# ---------------------------------------------------------------- quaternions (x, y, z, w)
def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def qconj(q): return np.array([-q[0], -q[1], -q[2], q[3]])


def qaxis(axis, deg):
    a = math.radians(deg) / 2; axis = np.asarray(axis, float); axis = axis / (np.linalg.norm(axis) + 1e-12)
    return np.array([*(axis * math.sin(a)), math.cos(a)])


def qbetween(u, v):
    u = u / (np.linalg.norm(u) + 1e-12); v = v / (np.linalg.norm(v) + 1e-12)
    d = float(np.dot(u, v))
    if d < -0.9999:
        ax = np.cross(u, [1, 0, 0]);
        if np.linalg.norm(ax) < 1e-6:
            ax = np.cross(u, [0, 0, 1])
        return qaxis(ax, 180)
    c = np.cross(u, v); q = np.array([*c, 1 + d]); return q / np.linalg.norm(q)


def qeuler(x, y, z):
    return qmul(qaxis([0, 1, 0], y), qmul(qaxis([1, 0, 0], x), qaxis([0, 0, 1], z)))


# ---------------------------------------------------------------- helpers
def S(t): return t * t * (3 - 2 * t)


def mirror(pose):
    out = dict(pose)
    for k, v in pose.items():
        if "Left" in k:
            r = k.replace("Left", "Right")
            if r not in pose:
                out[r] = (v[0], -v[1], -v[2])
    return out


def keys(t, ks):
    """ks: [(time 0..1, pose, root(dx,dy,dz), scale or None)] smooth piecewise interpolation"""
    for i in range(len(ks) - 1):
        t0, t1 = ks[i][0], ks[i + 1][0]
        if t0 <= t <= t1:
            u = S((t - t0) / max(t1 - t0, 1e-9)); a, b = ks[i], ks[i + 1]
            names = set(a[1]) | set(b[1]); pose = {}
            for n in names:
                pa = np.array(a[1].get(n, (0, 0, 0)), float); pb = np.array(b[1].get(n, (0, 0, 0)), float)
                pose[n] = tuple(pa + (pb - pa) * u)
            root = tuple(np.array(a[2]) + (np.array(b[2]) - np.array(a[2])) * u)
            sc = None
            if a[3] is not None or b[3] is not None:
                sa = np.array(a[3] or (1, 1, 1), float); sb = np.array(b[3] or (1, 1, 1), float); sc = tuple(sa + (sb - sa) * u)
            return pose, root, sc
    last = ks[-1]
    return dict(last[1]), last[2], last[3]


def wing_pose(pose, flap, fold=0.0):
    pose["LeftWing1"] = (0, fold, flap); pose["LeftWing2"] = (0, fold * 0.5, flap * 0.6)
    pose["RightWing1"] = (0, -fold, -flap); pose["RightWing2"] = (0, -fold * 0.5, -flap * 0.6)


def tail_pose(pose, sway, lift=0.0):
    pose["Tail1"] = (lift, sway, 0); pose["Tail2"] = (lift * 0.5, sway * 1.4, 0)


# ---------------------------------------------------------------- humanoid
def humanoid_clips(wings, tail):
    C = []
    W = (lambda p, t, f=8, fold=0: wing_pose(p, f * math.sin(2 * math.pi * t), fold)) if wings else (lambda *a, **k: None)
    T = (lambda p, t, s=12: tail_pose(p, s * math.sin(2 * math.pi * t))) if tail else (lambda *a, **k: None)

    def idle(t):
        ph = 2 * math.pi * t; p = {"Chest": (2 * math.sin(ph), 0, 0), "Neck": (0, 4 * math.sin(ph * 0.5 + 1), 0),
                                   "Head": (-1.5 * math.sin(ph), 0, 0),
                                   "LeftUpperArm": (2 * math.sin(ph), 0, 4 + 1.5 * math.sin(ph)), "LeftLowerArm": (-10, 0, 0)}
        p = mirror(p); W(p, t, 5, 10); T(p, t)
        return p, (0, 0.004 * math.sin(ph), 0), None
    C.append(("Idle", 3.0, idle))

    def walk(t, run=False):
        ph = 2 * math.pi * t; A = 34 if run else 24; p = {}
        for side, s, off in (("Left", 1, 0.0), ("Right", -1, math.pi)):
            f = math.sin(ph + off)                          # >0: leg forward
            swing = max(0.0, math.cos(ph + off))            # leg travelling forward
            p[side + "UpperLeg"] = (-A * f - (10 if run else 0), 0, 0)
            p[side + "LowerLeg"] = ((60 if run else 42) * swing ** 1.5 + 5, 0, 0)
            p[side + "Foot"] = (-10 * f, 0, 0)
            p[side + "UpperArm"] = ((A * 0.9 if run else A * 0.8) * f, 0, 5 * s)
            p[side + "LowerArm"] = (-(75 if run else 18) - 10 * max(0, -f), 0, 0)
        p["Hips"] = (8 if run else 0, 6 * math.sin(ph), 0)
        p["Spine"] = ((6 if run else 2), -4 * math.sin(ph), 0)
        p["Chest"] = (0, -4 * math.sin(ph), 0)
        p["Head"] = (-(8 if run else 2), 0, 0)
        W(p, t * 2, 6, 15); T(p, t * 2, 10)
        bob = (0.025 if run else 0.012) * (math.cos(2 * ph)) - (0.03 if run else 0.0)
        return p, (0, bob, 0), None
    C.append(("Walk", 1.1, walk))
    C.append(("Run", 0.7, lambda t: walk(t, True)))

    crouch = mirror({"Hips": (15, 0, 0), "LeftUpperLeg": (-55, 0, 0), "LeftLowerLeg": (85, 0, 0), "LeftFoot": (-30, 0, 0),
                     "LeftUpperArm": (25, 0, 10), "LeftLowerArm": (-30, 0, 0), "Spine": (10, 0, 0)})
    air = mirror({"LeftUpperLeg": (-30, 0, 0), "LeftLowerLeg": (50, 0, 0), "LeftUpperArm": (-60, 0, 40), "LeftLowerArm": (-20, 0, 0),
                  "Spine": (-5, 0, 0)})
    stretch = mirror({"LeftUpperArm": (-40, 0, 30), "LeftFoot": (25, 0, 0)})
    C.append(("Jump", 1.3, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.2, crouch, (0, -0.12, 0), None),
                                                 (0.33, stretch, (0, 0.1, 0), None), (0.55, air, (0, 0.35, 0), None),
                                                 (0.78, crouch, (0, -0.1, 0), None), (1.0, {}, (0, 0, 0), None)])))
    guard = mirror({"LeftUpperArm": (-45, 0, 15), "LeftLowerArm": (-100, 0, 0), "LeftUpperLeg": (-10, 0, 0), "LeftLowerLeg": (15, 0, 0)})
    wind = dict(guard); wind.update({"Spine": (0, 25, 0), "Chest": (0, 15, 0), "RightUpperArm": (20, 0, -30), "RightLowerArm": (-120, 0, 0)})
    hit = dict(guard); hit.update({"Spine": (8, -25, 0), "Chest": (0, -15, 0), "RightUpperArm": (-90, 0, -5), "RightLowerArm": (-5, 0, 0),
                                   "LeftUpperArm": (10, 0, 20)})
    C.append(("Attack", 0.9, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.25, wind, (0, -0.02, 0), None), (0.42, hit, (0, -0.02, 0.04), None),
                                                  (0.62, hit, (0, -0.02, 0.04), None), (1.0, {}, (0, 0, 0), None)])))
    kick_a = mirror({"LeftUpperArm": (-30, 0, 30), "LeftLowerArm": (-60, 0, 0)}); kick_a.update({"RightUpperLeg": (-30, 0, 0), "RightLowerLeg": (90, 0, 0), "Spine": (-8, 0, 0)})
    kick_b = dict(kick_a); kick_b.update({"RightUpperLeg": (-85, 0, 0), "RightLowerLeg": (5, 0, 0), "Spine": (-15, 0, 0), "LeftLowerLeg": (10, 0, 0)})
    C.append(("Kick", 1.0, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.25, kick_a, (0, 0, 0), None), (0.42, kick_b, (0, 0, 0), None),
                                                (0.6, kick_b, (0, 0, 0), None), (1.0, {}, (0, 0, 0), None)])))
    raise_ = mirror({"LeftUpperArm": (-130, 0, 25), "LeftLowerArm": (-20, 0, 0), "Spine": (-6, 0, 0), "Head": (-10, 0, 0)})
    thrust = mirror({"LeftUpperArm": (-85, 0, 8), "LeftLowerArm": (0, 0, 0), "Spine": (8, 0, 0), "Head": (0, 0, 0)})
    C.append(("Cast", 1.6, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.35, raise_, (0, 0.01, 0), None), (0.5, thrust, (0, -0.01, 0.02), None),
                                                (0.75, thrust, (0, -0.01, 0.02), None), (1.0, {}, (0, 0, 0), None)])))
    hurt = mirror({"Spine": (-14, 0, 0), "Chest": (-8, 0, 0), "Head": (-15, 0, 0), "LeftUpperArm": (10, 0, 25), "LeftLowerArm": (-30, 0, 0)})
    C.append(("Hit", 0.6, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.2, hurt, (0, 0, -0.05), None), (1.0, {}, (0, 0, 0), None)])))
    kneel = mirror({"LeftUpperLeg": (-60, 0, 0), "LeftLowerLeg": (100, 0, 0), "Spine": (25, 0, 0), "Head": (20, 0, 0), "LeftUpperArm": (0, 0, 10)})
    lie = mirror({"Hips": (-85, 0, 0), "LeftUpperLeg": (-10, 0, 0), "LeftLowerLeg": (10, 0, 0), "LeftUpperArm": (-20, 0, 45), "Head": (-10, 0, 0)})
    C.append(("Death", 2.0, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.3, kneel, (0, -0.25, 0), None), (0.7, lie, (0, -0.42, -0.1), None),
                                                 (1.0, lie, (0, -0.42, -0.1), None)])))

    def wave(t):
        ph = 2 * math.pi * t * 2
        p = {"RightUpperArm": (-10, 0, -150), "RightLowerArm": (0, 0, -25 * math.sin(ph) - 10), "Head": (0, -8, 0),
             "LeftUpperArm": (0, 0, 4)}
        p["LeftLowerArm"] = (-10, 0, 0); W(p, t, 4); T(p, t)
        return p, (0, 0, 0), None
    C.append(("Wave", 2.0, wave))

    def victory(t):
        u = math.sin(math.pi * min(1, t * 2)) if t < 0.5 else 0.6 + 0.4 * math.cos(2 * math.pi * (t - 0.5) * 2)
        p = mirror({"LeftUpperArm": (-20 * u, 0, 160 * u), "LeftLowerArm": (0, 0, 10 * u), "Head": (-12 * u, 0, 0), "Spine": (-6 * u, 0, 0)})
        W(p, t, 15); T(p, t, 25)
        return p, (0, 0.06 * abs(math.sin(2 * math.pi * t * 2)), 0), None
    C.append(("Victory", 2.0, victory))

    def dance(t):
        ph = 2 * math.pi * t * 2
        p = {"Hips": (0, 15 * math.sin(ph / 2), 8 * math.sin(ph)), "Spine": (0, 0, -10 * math.sin(ph)),
             "Head": (0, 10 * math.sin(ph / 2), 6 * math.sin(ph)),
             "LeftUpperArm": (-60 + 30 * math.sin(ph), 0, 40), "LeftLowerArm": (-80, 0, 0),
             "RightUpperArm": (-60 - 30 * math.sin(ph), 0, -40), "RightLowerArm": (-80, 0, 0),
             "LeftUpperLeg": (-20 * max(0, math.sin(ph)), 0, 0), "LeftLowerLeg": (35 * max(0, math.sin(ph)), 0, 0),
             "RightUpperLeg": (-20 * max(0, -math.sin(ph)), 0, 0), "RightLowerLeg": (35 * max(0, -math.sin(ph)), 0, 0)}
        W(p, t * 2, 12); T(p, t * 2, 25)
        return p, (0.03 * math.sin(ph / 2), 0.02 * abs(math.sin(ph)), 0), None
    C.append(("Dance", 2.4, dance))
    if wings:
        def fly(t):
            ph = 2 * math.pi * t * 2
            p = mirror({"Spine": (12, 0, 0), "LeftUpperLeg": (-15, 0, 0), "LeftLowerLeg": (35, 0, 0), "LeftFoot": (25, 0, 0),
                        "LeftUpperArm": (15, 0, 18), "LeftLowerArm": (-20, 0, 0), "Head": (-12, 0, 0)})
            wing_pose(p, 40 * math.sin(ph), -10 + 15 * math.cos(ph)); T(p, t, 18)
            return p, (0, 0.25 + 0.04 * math.sin(ph + 1.2), 0), None
        C.append(("Fly", 1.2, fly))
    return C


# ---------------------------------------------------------------- quadruped
def quadruped_clips(wings, tail):
    C = []
    W = (lambda p, t, f=8, fold=0: wing_pose(p, f * math.sin(2 * math.pi * t), fold)) if wings else (lambda *a, **k: None)
    T = (lambda p, t, s=15, l=0: tail_pose(p, s * math.sin(2 * math.pi * t), l)) if tail else (lambda *a, **k: None)

    def legs(p, ph, A, lift):
        for name, off in (("LeftFront", 0), ("RightBack", 0.0), ("RightFront", math.pi), ("LeftBack", math.pi)):
            f = math.sin(ph + off); up = max(0, math.cos(ph + off)) ** 1.5
            if "Front" in name:
                p[name + "Upper"] = (-A * f, 0, 0); p[name + "Lower"] = (lift * 0.4 * up, 0, 0); p[name + "Foot"] = (lift * up, 0, 0)
            else:
                p[name + "Upper"] = (-A * f, 0, 0); p[name + "Lower"] = (lift * up, 0, 0); p[name + "Foot"] = (-lift * 0.8 * up, 0, 0)

    def idle(t):
        ph = 2 * math.pi * t; p = {"Chest": (1.5 * math.sin(ph), 0, 0), "Neck": (-3 * math.sin(ph), 6 * math.sin(ph / 2), 0),
                                   "Head": (2 * math.sin(ph + 1), 0, 0)}
        W(p, t, 5, 10); T(p, t * 2, 18)
        return p, (0, 0.004 * math.sin(ph), 0), None
    C.append(("Idle", 3.0, idle))

    def walk(t, run=False):
        ph = 2 * math.pi * t; p = {}
        legs(p, ph, 28 if run else 20, 55 if run else 35)
        p["Spine"] = ((5 if run else 0) * math.sin(2 * ph), 4 * math.sin(ph), 0)
        p["Neck"] = (4 * math.sin(2 * ph), 0, 0)
        W(p, t * 2, 6, 15); T(p, t * 2, 12, 10 if run else 0)
        return p, (0, (0.03 if run else 0.012) * math.cos(2 * ph), 0), None
    C.append(("Walk", 1.2, walk))
    C.append(("Run", 0.6, lambda t: walk(t, True)))
    crouch = {"Hips": (0, 0, 0), "LeftBackUpper": (-25, 0, 0), "RightBackUpper": (-25, 0, 0), "LeftBackLower": (40, 0, 0),
              "RightBackLower": (40, 0, 0), "LeftFrontUpper": (20, 0, 0), "RightFrontUpper": (20, 0, 0), "LeftFrontLower": (25, 0, 0),
              "RightFrontLower": (25, 0, 0), "Neck": (15, 0, 0)}
    leap = {"Hips": (-15, 0, 0), "LeftFrontUpper": (-50, 0, 0), "RightFrontUpper": (-50, 0, 0), "LeftBackUpper": (40, 0, 0),
            "RightBackUpper": (40, 0, 0), "Neck": (-15, 0, 0)}
    C.append(("Jump", 1.2, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.25, crouch, (0, -0.08, 0), None), (0.5, leap, (0, 0.3, 0.1), None),
                                                (0.75, crouch, (0, -0.05, 0.15), None), (1.0, {}, (0, 0, 0), None)])))
    lunge = {"Spine": (8, 0, 0), "Neck": (20, 0, 0), "Head": (-25, 0, 0), "LeftFrontUpper": (-30, 0, 0), "RightFrontUpper": (-25, 0, 0),
             "LeftBackUpper": (25, 0, 0), "RightBackUpper": (25, 0, 0)}
    C.append(("Attack", 0.9, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.25, crouch, (0, -0.06, -0.05), None), (0.45, lunge, (0, 0, 0.15), None),
                                                  (0.6, lunge, (0, 0, 0.15), None), (1.0, {}, (0, 0, 0), None)])))
    hurt = {"Spine": (-8, 10, 0), "Neck": (-20, 15, 0), "Head": (-10, 0, 0)}
    C.append(("Hit", 0.6, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.2, hurt, (0, 0, -0.06), None), (1.0, {}, (0, 0, 0), None)])))
    side = {"Hips": (0, 0, 85), "Neck": (0, 0, -10), "Head": (10, 0, 0), "LeftFrontUpper": (-20, 0, 0), "LeftBackUpper": (20, 0, 0)}
    C.append(("Death", 1.8, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.3, crouch, (0, -0.1, 0), None), (0.7, side, (0.1, -0.2, 0), None),
                                                 (1.0, side, (0.1, -0.2, 0), None)])))
    howl = {"Neck": (-45, 0, 0), "Head": (-25, 0, 0), "Spine": (-6, 0, 0), "LeftBackUpper": (-10, 0, 0), "RightBackUpper": (-10, 0, 0)}
    C.append(("Roar", 2.0, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.25, howl, (0, 0.02, 0), None), (0.8, howl, (0, 0.02, 0), None),
                                                (1.0, {}, (0, 0, 0), None)])))
    sit = {"Hips": (-32, 0, 0), "LeftBackUpper": (-55, 0, 0), "RightBackUpper": (-55, 0, 0), "LeftBackLower": (95, 0, 0),
           "RightBackLower": (95, 0, 0), "LeftBackFoot": (-45, 0, 0), "RightBackFoot": (-45, 0, 0), "LeftFrontUpper": (32, 0, 0),
           "RightFrontUpper": (32, 0, 0), "Neck": (10, 0, 0)}
    C.append(("Sit", 2.0, lambda t: keys(t, [(0, {}, (0, 0, 0), None), (0.4, sit, (0, -0.15, -0.05), None), (1.0, sit, (0, -0.15, -0.05), None)])))
    if wings:
        def fly(t):
            ph = 2 * math.pi * t * 2; p = {"LeftFrontUpper": (40, 0, 0), "RightFrontUpper": (40, 0, 0), "LeftBackUpper": (50, 0, 0),
                                           "RightBackUpper": (50, 0, 0), "LeftFrontLower": (40, 0, 0), "RightFrontLower": (40, 0, 0)}
            wing_pose(p, 40 * math.sin(ph), -10 + 15 * math.cos(ph)); T(p, t, 15)
            return p, (0, 0.3 + 0.04 * math.sin(ph + 1.2), 0), None
        C.append(("Fly", 1.2, fly))
    return C


# ---------------------------------------------------------------- blob
def blob_clips(wings, tail):
    C = []
    W = (lambda p, t, f=8, fold=0: wing_pose(p, f * math.sin(2 * math.pi * t), fold)) if wings else (lambda *a, **k: None)
    T = (lambda p, t, s=15: tail_pose(p, s * math.sin(2 * math.pi * t))) if tail else (lambda *a, **k: None)

    def idle(t):
        s = 0.03 * math.sin(2 * math.pi * t); p = {"Top": (2 * math.sin(2 * math.pi * t + 1), 0, 2 * math.sin(2 * math.pi * t))}
        W(p, t, 6); T(p, t)
        return p, (0, 0, 0), (1 + s, 1 - s, 1 + s)

    C.append(("Idle", 2.0, idle))

    def hop(t, big=1.0):
        # squash, launch, air, land
        if t < 0.2:
            s = 0.18 * S(t / 0.2); y = 0
        elif t < 0.35:
            u = (t - 0.2) / 0.15; s = 0.18 - 0.38 * S(u); y = 0.2 * big * S(u)
        elif t < 0.75:
            u = (t - 0.35) / 0.4; s = -0.2 + 0.2 * S(u); y = 0.2 * big + 0.12 * big * math.sin(math.pi * u) - 0.2 * big * S(u)
        else:
            u = (t - 0.75) / 0.25; s = 0.15 * math.sin(math.pi * u); y = 0
        p = {"Top": (8 * math.sin(2 * math.pi * t), 0, 0)}; W(p, t * 2, 20); T(p, t)
        return p, (0, y, 0), (1 + s, 1 - s, 1 + s)
    C.append(("Walk", 0.9, hop))
    C.append(("Run", 0.6, lambda t: hop(t, 1.3)))
    C.append(("Jump", 1.2, lambda t: hop(t, 2.5)))

    def attack(t):
        pose, root, sc = keys(t, [(0, {}, (0, 0, 0), (1, 1, 1)), (0.3, {"Body": (-10, 0, 0), "Top": (-15, 0, 0)}, (0, 0, -0.05), (1.2, 0.8, 1.2)),
                                  (0.45, {"Body": (25, 0, 0), "Top": (20, 0, 0)}, (0, 0.05, 0.25), (0.85, 1.1, 1.3)),
                                  (0.65, {"Body": (10, 0, 0)}, (0, 0, 0.15), (1, 1, 1)), (1.0, {}, (0, 0, 0), (1, 1, 1))])
        W(pose, t * 2, 25)
        return pose, root, sc
    C.append(("Attack", 1.0, attack))
    C.append(("Hit", 0.6, lambda t: keys(t, [(0, {}, (0, 0, 0), (1, 1, 1)), (0.15, {"Body": (-15, 0, 0), "Top": (-10, 0, 0)}, (0, 0, -0.06), (1.25, 0.7, 1.25)),
                                               (0.45, {"Body": (5, 0, 0)}, (0, 0, -0.03), (0.92, 1.1, 0.92)), (1.0, {}, (0, 0, 0), (1, 1, 1))])))
    C.append(("Death", 1.8, lambda t: keys(t, [(0, {}, (0, 0, 0), (1, 1, 1)), (0.2, {}, (0, 0.05, 0), (0.9, 1.15, 0.9)),
                                                 (0.8, {"Top": (0, 0, 0)}, (0, 0, 0), (1.6, 0.18, 1.6)), (1.0, {}, (0, 0, 0), (1.6, 0.15, 1.6))])))

    def happy(t):
        pose, root, sc = hop((t * 2) % 1, 1.2)
        pose["Body"] = (0, 360 * t, 0)
        return pose, root, sc
    C.append(("Happy", 1.6, happy))
    if wings:
        def fly(t):
            ph = 2 * math.pi * t * 2; p = {"Body": (8, 0, 0)}; wing_pose(p, 40 * math.sin(ph)); T(p, t)
            s = 0.04 * math.sin(ph)
            return p, (0, 0.3 + 0.04 * math.sin(ph + 1.2), 0), (1 - s, 1 + s, 1 - s)
        C.append(("Fly", 1.0, fly))
    return C


# ---------------------------------------------------------------- baking
def base_pose(skel, kind):
    """local base rotations: humanoid arms lowered beside the body"""
    B = [np.array([0, 0, 0, 1.0]) for _ in skel]
    if kind == "humanoid":
        for i, b in enumerate(skel):
            if b["name"] in ("LeftUpperArm", "RightUpperArm"):
                s = 1 if b["name"].startswith("Left") else -1
                d = b["tail"] - b["head"]
                d = d / (np.linalg.norm(d) + 1e-12)
                if d[1] > -0.45:      # T-pose-like arm: lower it; an arm already pointing down keeps the drawn pose
                    B[i] = qbetween(d, np.array([0.3 * s, -1, 0.04]))
    return B


LEG_BONES = ("UpperLeg", "LowerLeg", "Foot")


def make_clips(skel, kind, wings, tail, height, skirt=False):
    names = [b["name"] for b in skel]
    gen = {"humanoid": humanoid_clips, "quadruped": quadruped_clips, "blob": blob_clips}[kind](wings, tail)
    B = base_pose(skel, kind)
    Wb = []
    for i, b in enumerate(skel):
        Wb.append(qmul(Wb[b["parent"]], B[i]) if b["parent"] >= 0 else B[i])
    A = [Wb[b["parent"]] if b["parent"] >= 0 else np.array([0, 0, 0, 1.0]) for b in skel]
    root = names[0]
    clips = []
    for cname, dur, fn in gen:
        nf = max(2, int(round(dur * FPS)) + 1)
        times = np.linspace(0, dur, nf)
        rot = {n: np.zeros((nf, 4), np.float32) for n in names}
        tr = np.zeros((nf, 3), np.float32); sc = None
        for f in range(nf):
            pose, r, s = fn(f / (nf - 1) if cname in ("Jump", "Attack", "Kick", "Cast", "Hit", "Death", "Roar", "Sit") else (f / (nf - 1)) % 1.0)
            for i, n in enumerate(names):
                e = pose.get(n)
                if skirt and e is not None and n.endswith(LEG_BONES):
                    e = tuple(v * 0.35 for v in e)
                d = qeuler(*e) if e is not None else np.array([0, 0, 0, 1.0])
                q = qmul(qmul(qconj(A[i]), qmul(d, A[i])), B[i])
                if f and np.dot(q, rot[n][f - 1]) < 0:
                    q = -q
                rot[n][f] = q
            tr[f] = np.array(r) * height
            if s is not None:
                if sc is None:
                    sc = np.ones((nf, 3), np.float32)
                sc[f] = s
        clip = {"name": cname, "times": times, "rot": rot, "trans": {root: tr}}
        if sc is not None:
            clip["scale"] = {root: sc}
        clips.append(clip)
    return clips
