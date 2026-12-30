"""nEEG4speed film: one neuron, a group, the brain, the heart, the computer: Python, then nEEG4speed.

30 s, 1920x1080, 24 fps, Blender EEVEE. Each shot has its own corner of the world, so nothing
overlaps; all text and read-outs are drawn on top afterwards by film_overlay.py.

  1-108    one neuron: dendrites, myelinated axon, terminals; an impulse runs down the axon
  109-216  a group: six neurons, each axon ending on the next cell; the impulse hops along the chain
  217-312  the brain, its EEG electrodes pulsing
  313-408  pull back: the heart beats below the brain, each beat travels up to it
  409-456  the EEG and ECG cables lead to a chip
  457-568  the Python stack runs the job: one core, slow data
  569-640  nEEG4speed runs the same job: every core, fast data
  641-720  title (overlay)

    python docs/video/blender/prepare_assets.py
    xvfb-run -a blender -b --python docs/video/blender/film.py -- OUT_DIR [first last | @f1,f2,...]
"""
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
A = json.load(open(HERE / "assets.json"))
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = Path(argv[0]) if argv else HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
PICK = [int(x) for x in argv[1][1:].split(",")] if len(argv) == 2 and argv[1].startswith("@") else None
FIRST, LAST = (int(argv[1]), int(argv[2])) if len(argv) >= 3 else (1, 720)
rng = random.Random(3)

BLUE = (0.345, 0.769, 0.867)
ORANGE = (0.957, 0.447, 0.188)
VIOLET = (0.62, 0.55, 1.0)
RED = (0.85, 0.12, 0.16)


def lin(c):
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.frame_start, S.frame_end, S.render.fps = 1, 720, 24
S.render.engine = "BLENDER_EEVEE"
E = S.eevee
E.taa_render_samples = 24
E.use_bloom, E.bloom_threshold, E.bloom_intensity, E.bloom_radius = True, 0.9, 0.05, 5.0
E.use_gtao = True
E.use_ssr = True
E.use_soft_shadows = True
S.render.resolution_x, S.render.resolution_y = 1920, 1080
S.render.image_settings.file_format = "PNG"
S.view_settings.view_transform = "AgX"
S.view_settings.look = "AgX - Medium High Contrast"
W = bpy.data.worlds.new("W")
S.world = W
W.use_nodes = True
W.node_tree.nodes["Background"].inputs["Color"].default_value = lin((0.01, 0.013, 0.024))


def link(o):
    S.collection.objects.link(o)
    return o


def mat(name, color, rough=0.4, metal=0.0, emit=None, strength=0.0, sss=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = lin(color)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Subsurface Weight"].default_value = sss
    if emit is not None:
        p.inputs["Emission Color"].default_value = lin(emit)
        p.inputs["Emission Strength"].default_value = strength
    return m, p


def glow(name, color, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = lin(color)
    e.inputs["Strength"].default_value = strength
    nt.links.new(e.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    return m, e.inputs["Strength"]


def keys(socket, pairs, interp="BEZIER"):
    """Keyframe a socket's default_value through (frame, value) pairs."""
    for f, v in pairs:
        socket.default_value = v
        socket.keyframe_insert("default_value", frame=f)


def area(name, loc, at, size, energy, color=(1, 0.97, 0.92)):
    d = bpy.data.lights.new(name, "AREA")
    d.shape, d.size, d.energy, d.color = "DISK", size, energy, color
    o = link(bpy.data.objects.new(name, d))
    o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


def bezier_pts(ctrl, n):
    """Points on a cubic Bezier through four control points."""
    p0, p1, p2, p3 = [Vector(c) for c in ctrl]
    out = []
    for i in range(n):
        t = i / (n - 1)
        out.append((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3)
    return out


def tube(points, radius, material, taper=(1.0, 1.0), name="tube", path=False):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth, cu.bevel_resolution = radius, 3
    cu.use_path = path
    sp = cu.splines.new("POLY")
    sp.points.add(len(points) - 1)
    for i, (pt, q) in enumerate(zip(sp.points, points)):
        pt.co = (q.x, q.y, q.z, 1.0)
        pt.radius = taper[0] + (taper[1] - taper[0]) * i / max(len(points) - 1, 1)
    o = link(bpy.data.objects.new(name, cu))
    o.data.materials.append(material)
    return o


def sphere(loc, r, material, sub=3, name="sphere"):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=r, location=loc)
    o = bpy.context.object
    o.name = name
    bpy.ops.object.shade_smooth()
    o.data.materials.append(material)
    return o


def rand_dir():
    return Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()


# ============================================================================ neurons
m_cell, _ = mat("cell", (0.55, 0.5, 0.95), rough=0.35, emit=VIOLET, strength=0.35, sss=0.2, coat=0.3)
m_myelin, _ = mat("myelin", (0.85, 0.85, 0.95), rough=0.3, coat=0.5)
m_pulse, _ = glow("pulse", (0.8, 0.95, 1.0), 60.0)


def dendrite(p, d, length, radius, depth, avoid=None):
    pts = [p.copy()]
    q, dd = p.copy(), d.copy()
    for _ in range(6):
        dd = (dd + 0.25 * rand_dir()).normalized()
        q = q + dd * length / 6
        pts.append(q.copy())
    tube(pts, radius, m_cell, (1.0, 0.55), "dend")
    if depth > 0:
        for s in (-1, 1):
            nd = (dd + s * 0.7 * dd.orthogonal().normalized() + 0.3 * rand_dir()).normalized()
            if avoid is not None and nd.dot(avoid) > 0.55:
                nd = (nd - avoid).normalized()
            dendrite(q, nd, length * 0.65, radius * 0.55, depth - 1, avoid)


def neuron(center, axon_end, r=0.12, avoid_in=None, flash_frames=(), name="n"):
    """Soma, dendrites, a myelinated axon from the soma to axon_end, and terminal boutons there.
    Returns the axon curve (a path) and the soma's emission socket."""
    center, axon_end = Vector(center), Vector(axon_end)
    out_dir = (axon_end - center).normalized()
    m_soma, p_soma = mat("soma_" + name, (0.62, 0.56, 1.0), rough=0.3, emit=VIOLET, strength=0.8, sss=0.3, coat=0.4)
    soma = sphere(center, r, m_soma, 4, "soma")
    soma.scale = (1.0, 1.1, 0.9)
    for k in range(7):                                   # primary dendrites, away from the axon
        d = rand_dir()
        if d.dot(out_dir) > 0.2:
            d = (d - 1.2 * out_dir).normalized()
        dendrite(center + d * r * 0.9, d, 0.42, 0.028, 2, avoid_in)
    side = out_dir.orthogonal().normalized()
    L = (axon_end - center).length
    ctrl = [center + out_dir * r, center + out_dir * L * 0.33 + side * L * 0.12,
            center + out_dir * L * 0.66 - side * L * 0.12, axon_end - out_dir * 0.18]
    pts = bezier_pts(ctrl, 70)
    axon = tube(pts, 0.012, m_cell, (1.0, 0.8), "axon", path=True)
    for i in range(8, 62, 7):                            # myelin sheaths with nodes of Ranvier between them
        a, b = pts[i], pts[i + 5]
        mid, ax = (a + b) / 2, (b - a)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.03, depth=ax.length, location=mid)
        cyl = bpy.context.object
        cyl.rotation_euler = ax.to_track_quat("Z", "Y").to_euler()
        bv = cyl.modifiers.new("b", "BEVEL")
        bv.width, bv.segments = 0.012, 4
        bpy.ops.object.shade_smooth()
        cyl.data.materials.append(m_myelin)
    tip = pts[-1]
    for k in range(3):                                   # terminal branches ending in boutons on the target
        e = axon_end + (rand_dir() * 0.07)
        tube([tip, tip.lerp(e, 0.5) + rand_dir() * 0.02, e], 0.008, m_cell, (1, 0.7), "term")
        sphere(e, 0.03, m_soma, 2, "bouton")
    if flash_frames:
        for f in flash_frames:                           # the soma lights up when it fires
            keys(p_soma.inputs["Emission Strength"], [(f - 2, 0.8), (f + 2, 9.0), (f + 14, 0.8)])
    return axon


def spike(axon, f0, dur):
    """An action potential: a bright bead running down the axon from f0 for dur frames."""
    s = sphere((0, 0, 0), 0.045, m_pulse, 2, "spike")
    fp = s.constraints.new("FOLLOW_PATH")
    fp.target, fp.use_fixed_location = axon, True
    s.scale = (0, 0, 0)
    s.keyframe_insert("scale", frame=f0 - 1)
    s.scale = (1, 1, 1)
    s.keyframe_insert("scale", frame=f0)
    s.keyframe_insert("scale", frame=f0 + dur)
    s.scale = (0, 0, 0)
    s.keyframe_insert("scale", frame=f0 + dur + 1)
    fp.offset_factor = 0.0
    fp.keyframe_insert("offset_factor", frame=f0)
    fp.offset_factor = 1.0
    fp.keyframe_insert("offset_factor", frame=f0 + dur)
    for fc in s.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR" if fc.data_path.endswith("offset_factor") else "CONSTANT"


# ---- shot 1: one neuron (around the origin)
N1 = Vector((0, 0, 0))
ax1 = neuron(N1, N1 + Vector((2.6, 0.4, -0.3)), 0.14, flash_frames=(18, 66), name="one")
spike(ax1, 22, 30)
spike(ax1, 70, 30)
area("k1", (1.5, -4.0, 3.0), (1.0, 0, 0), 4.0, 600)
area("r1", (0.0, 3.5, 1.5), (1.0, 0, 0), 4.0, 400, (0.6, 0.7, 1.0))

# ---- shot 2: a group of six, each axon ending on the next soma (around x = 40)
G = Vector((40, 0, 0))
somas = [G + Vector((-3.2 + 1.3 * i, 0.5 * math.sin(i * 1.3), 0.6 * math.cos(i * 1.1))) for i in range(7)]
HOP = 14                                                 # frames for the impulse to cross one axon
for i in range(6):
    a, b = somas[i], somas[i + 1]
    target = b - (b - a).normalized() * 0.15             # boutons sit on the next cell body
    t_fire = 120 + i * (HOP + 2)
    ax = neuron(a, target, 0.12, avoid_in=None if i == 0 else (somas[i - 1] - a).normalized(),
                flash_frames=(t_fire,), name=f"g{i}")
    spike(ax, t_fire + 2, HOP)
last = somas[6]                                          # the seventh cell receives the chain's output
m_soma_last, p_last = mat("soma_last", (0.62, 0.56, 1.0), rough=0.3, emit=VIOLET, strength=0.8, sss=0.3)
sphere(last, 0.12, m_soma_last, 4, "soma")
for k in range(6):
    d = rand_dir()
    if d.dot((somas[5] - last).normalized()) > 0.3:
        d = -d
    dendrite(last + d * 0.11, d, 0.42, 0.028, 2)
keys(p_last.inputs["Emission Strength"], [(120 + 6 * (HOP + 2) - 2, 0.8), (120 + 6 * (HOP + 2) + 2, 9.0), (120 + 6 * (HOP + 2) + 16, 0.8)])
area("k2", (40, -6.0, 4.0), (40, 0, 0), 6.0, 900)
area("r2", (40, 5.0, 2.0), (40, 0, 0), 6.0, 500, (0.6, 0.7, 1.0))

# ============================================================================ brain and heart (around x = 80)
B = Vector((80, 0, 2.5))
SC = 3.2
me = bpy.data.meshes.new("cortex")
me.from_pydata([tuple(SC * x for x in v) for v in A["brain_v"]], [], [tuple(f) for f in A["brain_f"]])
for p in me.polygons:
    p.use_smooth = True
brain = link(bpy.data.objects.new("cortex", me))
brain.location = B
brain.modifiers.new("sub", "SUBSURF").render_levels = 1
m_brain, p_brain = mat("brain", (0.78, 0.66, 0.72), rough=0.45, emit=(0.6, 0.55, 1.0), strength=0.15, sss=0.25, coat=0.4)
brain.data.materials.append(m_brain)
brain.rotation_euler = (0, 0, math.radians(-20))
brain.keyframe_insert("rotation_euler", frame=217)
brain.rotation_euler = (0, 0, math.radians(25))
brain.keyframe_insert("rotation_euler", frame=420)
verts = [Vector(v) * SC for v in A["brain_v"]]
m_gold, _ = mat("gold", (1.0, 0.78, 0.36), rough=0.2, metal=1.0)
for k, e in enumerate(A["elec"]):                        # electrodes ride with the brain and pulse in turn
    d = Vector(e).normalized()
    r = max(verts, key=lambda v: v.normalized().dot(d)).length + 0.05
    m_e, s_e = glow(f"elec{k}", BLUE, 0.0)
    el = sphere(B + d * r, 0.09, m_e, 2, "elec")
    el.parent = brain
    el.location = d * r
    t0 = 235 + (k * 7) % 50
    keys(s_e, [(217, 0.5), (t0, 0.5), (t0 + 4, 25.0), (t0 + 16, 3.0)])
area("kb", (84, -9, 9), B, 7.0, 2600)
area("rb", (74, 7, 6), B, 7.0, 1600, (0.6, 0.7, 1.0))

# heart: two lobes and a tapering point from metaballs, then vessels on top; beats at 75 per minute
H = Vector((80, 0, -3.6))
mb = bpy.data.metaballs.new("heart")
mb.resolution = 0.04
mb.render_resolution = 0.03
for loc, rad, stiff in (((-0.45, 0, 0.35), 0.95, 2.0), ((0.45, 0, 0.35), 0.95, 2.0), ((0, 0, -0.55), 0.8, 2.0), ((0, 0, -1.15), 0.35, 2.0)):
    el = mb.elements.new()
    el.co, el.radius, el.stiffness = loc, rad, stiff
heart = link(bpy.data.objects.new("heart", mb))
heart.location = H
heart.scale = (1.25, 1.25, 1.25)
m_heart, p_heart = mat("heart", (0.62, 0.06, 0.09), rough=0.28, emit=RED, strength=0.2, sss=0.35, coat=0.8)
mb.materials.append(m_heart)
m_vessel, _ = mat("vessel", (0.7, 0.08, 0.12), rough=0.3, sss=0.3, coat=0.6)
for ctrl in (((0.1, 0, 0.8), (0.2, 0, 1.6), (0.9, 0, 1.9), (1.0, 0, 1.2)),
             ((-0.35, 0.1, 0.8), (-0.5, 0.1, 1.5), (-0.4, 0.1, 1.9), (-0.3, 0.1, 2.1))):
    tube([H + p for p in bezier_pts(ctrl, 24)], 0.16, m_vessel, (1.0, 0.85), "vessel")
BEAT = 19                                                # 24 fps * 60 / 75
for f in range(300, 470, BEAT):
    for df, s_ in ((0, 1.0), (3, 0.9), (7, 1.03), (11, 1.0)):
        heart.scale = (1.25 * s_,) * 3
        heart.keyframe_insert("scale", frame=f + df)
    keys(p_heart.inputs["Emission Strength"], [(f, 0.2), (f + 3, 2.5), (f + 10, 0.2)])
# each beat runs up a vessel to the brain
up = bezier_pts([H + Vector((-0.3, 0.1, 2.1)), H + Vector((-0.6, 0.6, 3.5)), B + Vector((0.4, 0.5, -3.6)), B + Vector((0.2, 0.2, -1.6))], 50)
m_line, _ = mat("heartline", (0.5, 0.06, 0.1), rough=0.3, emit=RED, strength=0.6)
hl = tube(up, 0.05, m_line, (1, 1), "heartline", path=True)
m_beat, _ = glow("beat", (1.0, 0.35, 0.35), 40.0)
for f in range(322, 470, BEAT):
    s = sphere((0, 0, 0), 0.09, m_beat, 2, "beat")
    fp = s.constraints.new("FOLLOW_PATH")
    fp.target, fp.use_fixed_location = hl, True
    s.scale = (0, 0, 0)
    s.keyframe_insert("scale", frame=f - 1)
    s.scale = (1, 1, 1)
    s.keyframe_insert("scale", frame=f)
    s.keyframe_insert("scale", frame=f + 18)
    s.scale = (0, 0, 0)
    s.keyframe_insert("scale", frame=f + 19)
    fp.offset_factor = 0.0
    fp.keyframe_insert("offset_factor", frame=f)
    fp.offset_factor = 1.0
    fp.keyframe_insert("offset_factor", frame=f + 18)
    for fc in s.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"
area("kh", (84, -7, -3), H, 5.0, 1400)
area("rh", (76, 5, -6), H, 5.0, 900, (1.0, 0.6, 0.6))

# ============================================================================ the computer (around x = 96)
C = Vector((96, 0, -7.0))
bpy.ops.mesh.primitive_plane_add(size=1, location=C - Vector((0, 0, 0.2)))
pcb = bpy.context.object
pcb.scale = (16, 12, 1)
pcb.data.materials.append(mat("pcb", (0.02, 0.05, 0.06), rough=0.75)[0])


def flow_mat(name, color, strength, phases):
    """Emission bands travelling along +x; phases: (frame, bands per second) changes of speed."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    e = nt.nodes.new("ShaderNodeEmission")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    wv = nt.nodes.new("ShaderNodeTexWave")
    rp = nt.nodes.new("ShaderNodeValToRGB")
    mul = nt.nodes.new("ShaderNodeMath")
    wv.bands_direction = "X"
    wv.inputs["Scale"].default_value = 1.2
    rp.color_ramp.elements[0].position, rp.color_ramp.elements[0].color = 0.6, (0.05, 0.05, 0.05, 1)
    rp.color_ramp.elements[1].position = 0.92
    mul.operation, mul.inputs[1].default_value = "MULTIPLY", strength
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wv.inputs["Vector"])
    nt.links.new(wv.outputs["Fac"], rp.inputs["Fac"])
    nt.links.new(rp.outputs["Color"], mul.inputs[0])
    nt.links.new(mul.outputs[0], e.inputs["Strength"])
    e.inputs["Color"].default_value = lin(color)
    nt.links.new(e.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    loc = mp.inputs["Location"]
    pos, prev_f, prev_v = 0.0, phases[0][0], phases[0][1]
    for f, v in phases:
        pos -= prev_v * (f - prev_f) / 24.0
        loc.default_value[0] = pos
        loc.keyframe_insert("default_value", index=0, frame=f)
        prev_f, prev_v = f, v
    for fc in nt.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"
    return m


PHASES = [(1, 0.8), (457, 0.8), (461, 0.25), (568, 0.25), (572, 6.0), (600, 6.0), (606, 1.0), (720, 1.0)]
m_eeg_cable = flow_mat("eegcable", BLUE, 12.0, PHASES)
m_ecg_cable = flow_mat("ecgcable", (1.0, 0.35, 0.35), 12.0, PHASES)
tube(bezier_pts([B + Vector((1.5, -0.3, -1.6)), B + Vector((6, -0.5, -2)), C + Vector((-6, -1.2, 3)), C + Vector((-1.7, -0.25, 0.05))], 80),
     0.06, m_eeg_cable, (1, 1), "eegcable")
tube(bezier_pts([H + Vector((1.0, 0, 1.2)), H + Vector((4, 0.2, 0.5)), C + Vector((-6, 0.6, 1.5)), C + Vector((-1.7, 0.25, 0.05))], 80),
     0.06, m_ecg_cable, (1, 1), "ecgcable")
m_sub, _ = mat("substrate", (0.03, 0.12, 0.08), rough=0.45)
m_ihs, _ = mat("ihs", (0.72, 0.73, 0.76), rough=0.22, metal=1.0)


def box(loc, dims, material, bevel=0.02):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.object
    o.dimensions = dims
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        b = o.modifiers.new("b", "BEVEL")
        b.width, b.segments = bevel, 3
    bpy.ops.object.shade_smooth()
    o.data.materials.append(material)
    return o


box(C + Vector((0, 0, -0.1)), (3.4, 3.4, 0.16), m_sub, 0.03)
box(C + Vector((0, 0, 0.06)), (2.6, 2.6, 0.16), m_ihs, 0.06)
pad = box(C + Vector((-1.5, -1.62, -0.17)), (0.1, 0.16, 0.03), m_gold, 0)
arr = pad.modifiers.new("arr", "ARRAY")
arr.count, arr.relative_offset_displace = 16, (2.0, 0, 0)
pad2 = box(C + Vector((-1.5, 1.62, -0.17)), (0.1, 0.16, 0.03), m_gold, 0)
arr = pad2.modifiers.new("arr", "ARRAY")
arr.count, arr.relative_offset_displace = 16, (2.0, 0, 0)
cores = []
for i, (dx, dy) in enumerate(((-0.55, -0.55), (0.55, -0.55), (-0.55, 0.55), (0.55, 0.55))):
    m_core = bpy.data.materials.new(f"core{i}")
    m_core.use_nodes = True
    nt = m_core.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    box(C + Vector((dx, dy, 0.15)), (0.95, 0.95, 0.02), m_core, 0)
    col, st = em.inputs["Color"], em.inputs["Strength"]
    keys(col, [(1, lin((0.3, 0.32, 0.36)))])
    keys(st, [(1, 0.3), (459, 0.3)])
    if i == 0:                                           # Python: one core busy, slowly
        keys(col, [(459, lin(ORANGE))])
        for f in range(461, 566, 12):
            keys(st, [(f, 6.0), (f + 6, 3.5)])
    keys(st, [(566, 0.3)])
    keys(col, [(569, lin(BLUE))])                        # nEEG4speed: every core
    keys(st, [(569, 0.3), (573, 14.0), (590, 14.0), (600, 3.0), (720, 3.0)])
    for fc in m_core.node_tree.animation_data.action.fcurves:
        if fc.data_path.endswith("Color\"].default_value") or "inputs[0]" in fc.data_path:
            for k in fc.keyframe_points:
                k.interpolation = "CONSTANT"
area("kc", (99, -6, -1.5), C, 6.0, 1500)
area("rc", (92, 5, -3), C, 6.0, 900, (0.6, 0.7, 1.0))

# ============================================================================ camera
cd = bpy.data.cameras.new("cam")
cd.lens = 40
cd.dof.use_dof = True
cd.dof.aperture_fstop = 4.0
cam = link(bpy.data.objects.new("cam", cd))
S.camera = cam
tgt = link(bpy.data.objects.new("tgt", None))
c = cam.constraints.new("TRACK_TO")
c.target, c.track_axis, c.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
cd.dof.focus_object = tgt
SHOTS = [  # frame, camera, target, lens, cut (jump to this key)
    (1, (0.5, -4.6, 1.0), (1.0, 0, 0), 40, False),
    (108, (2.0, -4.0, 0.6), (1.3, 0.1, -0.1), 40, False),
    (109, (37.0, -6.2, 1.6), (37.6, 0, 0), 40, True),
    (216, (42.5, -5.8, 1.2), (41.8, 0, 0), 40, False),
    (217, (83.0, -14.5, 4.8), B, 42, True),
    (300, (80.0, -14.0, 3.8), B, 42, False),
    (360, (82.5, -20.5, 0.8), (80, 0, -0.4), 40, False),
    (408, (81.5, -20.0, 0.4), (80, 0, -0.5), 40, False),
    (448, (95.5, -9.5, -3.6), C - Vector((0, 0, 1.3)), 40, False),
    (568, (96.6, -8.2, -4.2), C - Vector((0, 0, 1.3)), 40, False),
    (640, (95.8, -7.8, -4.4), C - Vector((0, 0, 1.3)), 40, False),
    (720, (96.0, -9.0, -3.8), C - Vector((0, 0, 1.3)), 40, False),
]
for f, cl, tl, lens, cut in SHOTS:
    cam.location, tgt.location, cd.lens = cl, tl, lens
    for ob, path in ((cam, "location"), (tgt, "location")):
        ob.keyframe_insert(path, frame=f)
    cd.keyframe_insert("lens", frame=f)
for ob in (cam, tgt):
    for fc in ob.animation_data.action.fcurves:
        pts = fc.keyframe_points
        for i, k in enumerate(pts):
            k.interpolation = "BEZIER"
            k.handle_left_type = k.handle_right_type = "AUTO_CLAMPED"
        for i, (f, *_, cut) in enumerate(SHOTS):     # a cut: hold the old shot up to the cut frame
            if cut and i > 0:
                pts[i - 1].interpolation = "CONSTANT"

# ============================================================================ save and render
if FIRST == 1 or PICK:
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "film.blend"))
if PICK:
    S.render.resolution_percentage = 40
    E.taa_render_samples = 12
for f in (PICK or (range(FIRST, LAST + 1) if FIRST <= LAST else range(FIRST, LAST - 1, -1))):
    S.frame_set(f)
    S.render.filepath = str(OUT / f"f_{f:04d}.png")
    if not Path(S.render.filepath).exists():         # two workers meet in the middle and skip finished frames
        bpy.ops.render.render(write_still=True)
print("done", FIRST, LAST)
