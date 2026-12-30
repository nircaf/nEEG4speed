"""nEEG4speed: a 30-second 3-D film, built and rendered in Blender (EEVEE, bloom, motion blur).

  0-6 s    inside the brain: a field of neurons, action potentials racing along the axons
  6-11 s   pull out through the cortex (fsaverage pial surface, holographic shell, electrodes)
  11-16 s  the signal leaves along glowing cables; the recording's own EEG morphs raw -> clean
  16-22 s  two chips on a circuit board race the same job: Python stack vs nEEG4speed
  22-26 s  8.1x faster, 3.4x less CPU, 2x less memory
  26-30 s  name, accuracy, link

    python docs/video/blender/prepare_assets.py            # -> assets.json (brain, EEG, benchmarks)
    xvfb-run -a blender -b --python docs/video/blender/film.py -- OUT_DIR [first last]

Builds the scene, saves OUT_DIR/film.blend and renders OUT_DIR/f_####.png. Every number on screen
comes from assets.json (nEEG4speed runs and bench/ results). Timers run on one shared time scale.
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
FONTS = Path("/usr/share/fonts/opentype/inter")
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = Path(argv[0]) if argv else HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
FIRST, LAST = (int(argv[1]), int(argv[2])) if len(argv) >= 3 else (1, 720)
PICK = [int(x) for x in argv[1][1:].split(",")] if len(argv) == 2 and argv[1].startswith("@") else None   # preview: @40,200,...
rng = random.Random(7)

BLUE = (0.345, 0.769, 0.867)
ORANGE = (0.957, 0.447, 0.188)
YELLOW = (1.0, 0.847, 0.4)
INK = (0.93, 0.93, 0.95)
GREY = (0.6, 0.62, 0.66)
VIOLET = (0.55, 0.45, 1.0)


def lin(c):
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


# ============================================================================ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.frame_start, S.frame_end = 1, 720
S.render.fps = 24
S.render.engine = "BLENDER_EEVEE"
E = S.eevee
E.taa_render_samples = 24
E.use_bloom = True
E.bloom_threshold = 0.9
E.bloom_intensity = 0.06
E.bloom_radius = 6.0
E.use_gtao = True
E.use_ssr = True
E.use_soft_shadows = True
E.use_motion_blur = True
E.motion_blur_shutter = 0.5
S.render.resolution_x, S.render.resolution_y = 1920, 1080
S.render.image_settings.file_format = "PNG"
S.view_settings.view_transform = "AgX"
S.view_settings.look = "AgX - Medium High Contrast"
W = bpy.data.worlds.new("W")
S.world = W
W.use_nodes = True
W.node_tree.nodes["Background"].inputs["Color"].default_value = lin((0.012, 0.016, 0.03))
W.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0


def link(ob):
    S.collection.objects.link(ob)
    return ob


def mat(name, color, rough=0.4, metal=0.0, emit=None, strength=0.0, alpha=1.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = lin(color)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Coat Weight"].default_value = coat
    if emit is not None:
        p.inputs["Emission Color"].default_value = lin(emit)
        p.inputs["Emission Strength"].default_value = strength
    if alpha < 1:
        p.inputs["Alpha"].default_value = alpha
        m.blend_method = "HASHED"
        m.shadow_method = "NONE"
    return m


def glow(name, color, strength):
    """Pure emission; returns the material and its strength socket for keyframing."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = lin(color)
    e.inputs["Strength"].default_value = strength
    nt.links.new(e.outputs[0], o.inputs[0])
    return m, e.inputs["Strength"]


def flow(name, color, strength, scale=3.0, speed=0.0, frames=(1, 720)):
    """Emission in travelling bands along +x: data moving along cables and traces."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    wv = nt.nodes.new("ShaderNodeTexWave")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    wv.bands_direction = "X"
    wv.inputs["Scale"].default_value = scale
    wv.inputs["Distortion"].default_value = 0.0
    ramp.color_ramp.elements[0].position = 0.55
    ramp.color_ramp.elements[0].color = (0.04, 0.04, 0.04, 1)
    ramp.color_ramp.elements[1].position = 0.9
    ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = strength
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wv.inputs["Vector"])
    nt.links.new(wv.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mul.inputs[0])
    nt.links.new(mul.outputs[0], e.inputs["Strength"])
    e.inputs["Color"].default_value = lin(color)
    nt.links.new(e.outputs[0], o.inputs[0])
    loc = mp.inputs["Location"]
    loc.default_value[0] = 0.0
    loc.keyframe_insert("default_value", index=0, frame=frames[0])
    loc.default_value[0] = -speed * (frames[1] - frames[0]) / 24.0
    loc.keyframe_insert("default_value", index=0, frame=frames[1])
    for fc in nt.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"
    return m


def ease(ob):
    if ob.animation_data and ob.animation_data.action:
        for fc in ob.animation_data.action.fcurves:
            for k in fc.keyframe_points:
                k.interpolation = "BEZIER"
                k.handle_left_type = k.handle_right_type = "AUTO_CLAMPED"


def pop(ob, f_in, f_out=None, s=1.0, dur=10):
    for f, v in ((f_in - 1, 0.0), (f_in + dur, s)) + (((f_out, s), (f_out + 8, 0.0)) if f_out else ()):
        ob.scale = (v, v, v)
        ob.keyframe_insert("scale", frame=f)
    for fc in ob.animation_data.action.fcurves:
        if fc.data_path == "scale":
            for k in fc.keyframe_points:
                k.interpolation = "BACK" if k.co[1] > 0 and int(k.co[0]) == f_in + dur else "BEZIER"


_fonts = {}


def text(body, size, material, weight="Bold", extrude=0.02, align="CENTER", loc=(0, 0, 0), rot=(math.radians(90), 0, 0)):
    if weight not in _fonts:
        _fonts[weight] = bpy.data.fonts.load(str(FONTS / f"Inter-{weight}.otf"))
    cu = bpy.data.curves.new("t", "FONT")
    cu.body, cu.font, cu.size = body, _fonts[weight], size
    cu.extrude, cu.bevel_depth, cu.bevel_resolution = extrude, extrude * 0.3, 2
    cu.align_x, cu.align_y = align, "CENTER"
    ob = link(bpy.data.objects.new("t_" + body[:16], cu))
    ob.data.materials.append(material)
    ob.location, ob.rotation_euler = loc, rot
    return ob


def tube(points, radius, material, name="tube", taper=False, res=6):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 2
    cu.resolution_u = res
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(points) - 1)
    for bp, p in zip(sp.bezier_points, points):
        bp.co = p
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    if taper:
        for i, bp in enumerate(sp.bezier_points):
            bp.radius = 1.0 - 0.85 * i / max(len(points) - 1, 1)
    ob = link(bpy.data.objects.new(name, cu))
    ob.data.materials.append(material)
    return ob


def area(name, loc, at, size, energy, color=(1, 0.97, 0.92)):
    d = bpy.data.lights.new(name, "AREA")
    d.shape, d.size, d.energy, d.color = "DISK", size, energy, color
    o = link(bpy.data.objects.new(name, d))
    o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return o


# ============================================================================ camera
cd = bpy.data.cameras.new("cam")
cd.lens = 28
cd.clip_start = 0.02
cd.dof.use_dof = True
cd.dof.aperture_fstop = 2.8
cam = link(bpy.data.objects.new("cam", cd))
S.camera = cam
tgt = link(bpy.data.objects.new("tgt", None))
c = cam.constraints.new("TRACK_TO")
c.target, c.track_axis, c.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
cd.dof.focus_object = tgt
KEYS = [  # frame, camera, target, lens
    (1, (0.6, -0.9, 4.3), (1.6, 2.2, 4.0), 24),
    (70, (-0.9, 0.5, 4.7), (0.4, 2.6, 3.7), 24),
    (140, (0.2, -1.8, 4.1), (0.0, 0.6, 4.0), 24),
    (238, (4.5, -12.5, 6.2), (0.4, 0.0, 4.0), 32),
    (296, (11.5, -8.0, 4.4), (13.6, 0.0, 3.4), 30),
    (352, (15.6, -7.2, 4.0), (14.6, 0.0, 3.4), 30),
    (394, (30.0, -12.0, 5.6), (30.0, 0.0, 1.2), 30),
    (470, (30.4, -9.4, 3.6), (30.0, 0.0, 1.5), 32),
    (560, (29.6, -10.0, 4.6), (30.0, 0.0, 3.0), 30),
    (640, (30.0, -10.0, 6.4), (30.0, 0.0, 5.6), 32),
    (720, (30.0, -8.8, 6.0), (30.0, 0.0, 5.6), 34),
]
for f, cl, tl, lens in KEYS:
    cam.location, tgt.location, cd.lens = cl, tl, lens
    cam.keyframe_insert("location", frame=f)
    tgt.keyframe_insert("location", frame=f)
    cd.keyframe_insert("lens", frame=f)
ease(cam)
ease(tgt)


holder = link(bpy.data.objects.new("caption_holder", None))
holder.parent = cam
for path, idx, expr in (("location", 2, "-d"), ("location", 1, "-0.24*d"), ("scale", 0, "d"), ("scale", 1, "d"), ("scale", 2, "d")):
    drv = holder.driver_add(path, idx).driver
    drv.type = "SCRIPTED"
    v = drv.variables.new()
    v.name, v.type = "d", "LOC_DIFF"
    v.targets[0].id, v.targets[1].id = cam, tgt
    drv.expression = expr


def caption(body, f_in, f_out, color=INK, size=0.047):
    """Text fixed to the camera, like a lower third, but lit and bloomed with the scene."""
    m, _ = glow("cap_" + body[:10], color, 2.2)
    t = text(body, size, m, "SemiBold", extrude=0.0015, loc=(0, 0, 0), rot=(0, 0, 0))
    t.parent = holder
    pop(t, f_in, f_out, dur=8)
    return t


# ============================================================================ 1-2 brain and neurons
BC = Vector((0, 0, 4.0))
SC = 4.0
me = bpy.data.meshes.new("cortex")
me.from_pydata([tuple(SC * x for x in v) for v in A["brain_v"]], [], [tuple(f) for f in A["brain_f"]])
for p in me.polygons:
    p.use_smooth = True
brain = link(bpy.data.objects.new("cortex", me))
brain.location = BC
brain.modifiers.new("sub", "SUBSURF").render_levels = 1
# holographic shell: transparent face-on, glowing at grazing angles, faint gyral shading
mb = bpy.data.materials.new("holo")
mb.use_nodes = True
mb.blend_method = "HASHED"
mb.shadow_method = "NONE"
nt = mb.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
lw = nt.nodes.new("ShaderNodeLayerWeight")
lw.inputs["Blend"].default_value = 0.35
em = nt.nodes.new("ShaderNodeEmission")
em.inputs["Color"].default_value = lin(BLUE)
tr = nt.nodes.new("ShaderNodeBsdfTransparent")
gl = nt.nodes.new("ShaderNodeBsdfGlossy")
gl.inputs["Roughness"].default_value = 0.25
add = nt.nodes.new("ShaderNodeAddShader")
mix = nt.nodes.new("ShaderNodeMixShader")
pw = nt.nodes.new("ShaderNodeMath")
pw.operation = "POWER"
pw.inputs[1].default_value = 1.6
em_str = nt.nodes.new("ShaderNodeMath")
em_str.operation = "MULTIPLY"
em_str.inputs[1].default_value = 3.0
nt.links.new(lw.outputs["Facing"], pw.inputs[0])
nt.links.new(pw.outputs[0], em_str.inputs[0])
nt.links.new(em_str.outputs[0], em.inputs["Strength"])
nt.links.new(em.outputs[0], add.inputs[0])
nt.links.new(gl.outputs[0], add.inputs[1])
vis = nt.nodes.new("ShaderNodeMath")
vis.operation = "MULTIPLY"
nt.links.new(pw.outputs[0], vis.inputs[0])
nt.links.new(vis.outputs[0], mix.inputs[0])
shell_vis = vis.inputs[1]
shell_vis.default_value = 0.0
shell_vis.keyframe_insert("default_value", frame=118)
shell_vis.default_value = 1.0
shell_vis.keyframe_insert("default_value", frame=175)
nt.links.new(tr.outputs[0], mix.inputs[1])
nt.links.new(add.outputs[0], mix.inputs[2])
nt.links.new(mix.outputs[0], out.inputs[0])
holo_strength = em_str.inputs[1]
holo_strength.default_value = 0.0
holo_strength.keyframe_insert("default_value", frame=120)
holo_strength.default_value = 3.0
holo_strength.keyframe_insert("default_value", frame=190)
brain.data.materials.append(mb)
brain.rotation_euler = (0, 0, 0)
brain.keyframe_insert("rotation_euler", frame=150)
brain.rotation_euler = (0, 0, math.radians(14))
brain.keyframe_insert("rotation_euler", frame=330)

# neurons: somas, branching dendrites, axons between neighbours, action potentials racing along them
RAD = Vector((1.9, 2.4, 1.6))
somas = []
while len(somas) < 70:
    p = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
    if p.length <= 1.0:
        somas.append(BC + Vector((p.x * RAD.x, p.y * RAD.y, p.z * RAD.z)))
m_soma = mat("soma", (0.9, 0.85, 1.0), rough=0.3, emit=VIOLET, strength=3.0)
m_dend = mat("dend", (0.5, 0.45, 0.8), rough=0.4, emit=VIOLET, strength=0.6)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.0)
soma_mesh = bpy.context.object.data
bpy.data.objects.remove(bpy.context.object)
soma_mesh.materials.append(m_soma)
for p in somas:
    o = link(bpy.data.objects.new("soma", soma_mesh))
    o.location = p
    s = rng.uniform(0.05, 0.085)
    o.scale = (s, s * rng.uniform(0.8, 1.2), s * rng.uniform(0.8, 1.3))
    for _ in range(rng.randint(5, 8)):            # dendrites: random walks that thin out
        d = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
        q, pts = p.copy(), [p.copy()]
        for _ in range(rng.randint(4, 7)):
            d = (d + 0.6 * Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))).normalized()
            q = q + d * rng.uniform(0.08, 0.16)
            pts.append(q.copy())
        tube(pts, 0.012, m_dend, "dend", taper=True, res=4)
m_axon = mat("axon", (0.35, 0.4, 0.7), rough=0.4, emit=(0.4, 0.45, 0.9), strength=0.35)
m_ap, _ = glow("ap", (0.75, 0.9, 1.0), 40.0)
bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.03)
ap_mesh = bpy.context.object.data
bpy.data.objects.remove(bpy.context.object)
ap_mesh.materials.append(m_ap)
for i, p in enumerate(somas):
    near = sorted(range(len(somas)), key=lambda j: (somas[j] - p).length)[1:3]
    for j in near:
        if j < i and (somas[j] - p).length < 1.6:
            continue
        q = somas[j]
        mid = (p + q) / 2 + Vector((rng.gauss(0, 0.25), rng.gauss(0, 0.25), rng.gauss(0, 0.25)))
        ax = tube([p, mid, q], 0.007, m_axon, "axon", res=10)
        for k in range(2):                        # two spikes per axon, cycling at random phases
            sp = link(bpy.data.objects.new("ap", ap_mesh))
            fp = sp.constraints.new("FOLLOW_PATH")
            fp.target, fp.use_fixed_location = ax, True
            period = rng.randint(30, 60)
            start = rng.randint(1, period)
            fp.offset_factor = 0.0
            fp.keyframe_insert("offset_factor", frame=start)
            fp.offset_factor = 1.0
            fp.keyframe_insert("offset_factor", frame=start + rng.randint(9, 16))
            fc = sp.animation_data.action.fcurves[0]
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            cyc = fc.modifiers.new("CYCLES")
            fc.keyframe_points.insert(start + period, 1.0)
            fc.keyframe_points[-1].interpolation = "CONSTANT"

# electrodes on the scalp side of the cortex, and the cables that carry the signal out
m_gold = mat("gold", (1.0, 0.78, 0.36), rough=0.2, metal=1.0)
m_cable = flow("cable", BLUE, 14.0, scale=2.2, speed=2.5)
cs = [n for n in m_cable.node_tree.nodes if n.bl_idname == "ShaderNodeMath"][0].inputs[1]
cs.default_value = 0.0
cs.keyframe_insert("default_value", frame=130)
cs.default_value = 14.0
cs.keyframe_insert("default_value", frame=185)
verts = [Vector(v) * SC for v in A["brain_v"]]
hub = Vector((9.0, 0.0, 3.2))
for k, e in enumerate(A["elec"]):
    d = Vector(e).normalized()
    r = max(v.dot(d) for v in verts) * 1.04
    p = BC + d * r
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, segments=32, ring_count=16, location=p)
    bpy.ops.object.shade_smooth()
    bpy.context.object.data.materials.append(m_gold)
    out_pt = p + d * 0.9
    tube([p, out_pt, hub + Vector((0, rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25))),
          Vector((22.0, (k - 9) * 0.06, 0.25))], 0.018, m_cable, "cable", res=16)
area("key_b", (5.0, -9.0, 10.0), BC, 6.0, 2500)
area("rim_b", (-6.0, 6.0, 7.0), BC, 6.0, 2000, (0.55, 0.75, 1.0))
# dust: tiny points of light filling the dark world
m_dust, _ = glow("dust", (0.6, 0.7, 1.0), 6.0)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.012)
dust_mesh = bpy.context.object.data
bpy.data.objects.remove(bpy.context.object)
dust_mesh.materials.append(m_dust)
for _ in range(500):
    o = link(bpy.data.objects.new("dust", dust_mesh))
    o.location = (rng.uniform(-12, 40), rng.uniform(-6, 22), rng.uniform(0.5, 12))
    s = rng.uniform(0.5, 2.0)
    o.scale = (s, s, s)

caption("an EEG is millions of neurons firing", 14, 128)
caption("nEEG4speed reads that signal from the scalp", 170, 282, BLUE)

# ============================================================================ 3 the recording, raw -> clean
m_eeg = bpy.data.materials.new("eeg")
m_eeg.use_nodes = True
en = m_eeg.node_tree
en.nodes.clear()
eo = en.nodes.new("ShaderNodeOutputMaterial")
ee = en.nodes.new("ShaderNodeEmission")
cm = en.nodes.new("ShaderNodeMix")
cm.data_type = "RGBA"
cm.inputs[6].default_value = lin((0.85, 0.86, 0.9))
cm.inputs[7].default_value = lin(BLUE)
en.links.new(cm.outputs[2], ee.inputs["Color"])
ee.inputs["Strength"].default_value = 5.0
en.links.new(ee.outputs[0], eo.inputs[0])
cm.inputs[0].default_value = 0.0
cm.inputs[0].keyframe_insert("default_value", frame=318)
cm.inputs[0].default_value = 1.0
cm.inputs[0].keyframe_insert("default_value", frame=352)
n, npts = len(A["eeg_raw"]), len(A["eeg_raw"][0])
X0, X1, Z0 = 11.0, 17.0, 2.4
for i in range(n):
    z = Z0 + (n - 1 - i) * 0.22
    cu = bpy.data.curves.new("eeg", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.008
    cu.bevel_resolution = 2
    sp = cu.splines.new("POLY")
    sp.points.add(npts - 1)
    for k, v in enumerate(A["eeg_raw"][i]):
        sp.points[k].co = (X0 + (X1 - X0) * k / (npts - 1), 0.6, z + 0.0022 * v, 1.0)
    ob = link(bpy.data.objects.new("eeg", cu))
    ob.data.materials.append(m_eeg)
    ob.shape_key_add(name="raw")
    kc = ob.shape_key_add(name="clean")
    for k, v in enumerate(A["eeg_clean"][i]):
        kc.data[k].co = (X0 + (X1 - X0) * k / (npts - 1), 0.6, z + 0.0045 * v)
    kc.value = 0.0
    kc.keyframe_insert("value", frame=318 + 2 * i)
    kc.value = 1.0
    kc.keyframe_insert("value", frame=340 + 2 * i)
caption("raw EEG in  →  clean EEG, features and statistics out", 292, 366)

# ============================================================================ 4 the race on the circuit board
CX = 30.0
bpy.ops.mesh.primitive_plane_add(size=1, location=(CX, 2.0, 0))
pcb = bpy.context.object
pcb.scale = (18, 12, 1)
pcb.data.materials.append(mat("pcb", (0.02, 0.05, 0.06), rough=0.3, coat=0.5))
m_trace = flow("trace", BLUE, 9.0, scale=1.6, speed=1.6)
m_trace_dim = mat("trace_dim", (0.08, 0.2, 0.22), rough=0.35, metal=0.6)
for k in range(46):                                   # Manhattan traces fanning out from the two sockets
    side = -1 if k % 2 else 1
    y = rng.uniform(-3.0, 7.0)
    x0 = CX + side * rng.uniform(1.9, 2.4) - (3.0 if side < 0 else -3.0) * 0
    x1 = CX + side * rng.uniform(4.5, 8.5)
    z = 0.012
    pts = [Vector((x0, y, z)), Vector(((x0 + x1) / 2, y, z)), Vector(((x0 + x1) / 2 + side * 0.6, y + rng.choice((-0.6, 0.6)), z)), Vector((x1, y + rng.choice((-0.6, 0.6)), z))]
    cu = bpy.data.curves.new("trace", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.014
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p_, q in zip(sp.points, pts):
        p_.co = (q.x, q.y, q.z, 1)
    ob = link(bpy.data.objects.new("trace", cu))
    ob.data.materials.append(m_trace if k % 3 else m_trace_dim)

m_sub = mat("substrate", (0.03, 0.12, 0.08), rough=0.45)
m_ihs = mat("ihs", (0.72, 0.73, 0.76), rough=0.22, metal=1.0)
m_pin = mat("pin", (1.0, 0.78, 0.36), rough=0.25, metal=1.0)


def box(loc, dims, material, bevel=0.02, name="box"):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.object
    o.name = name
    o.dimensions = dims
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        b = o.modifiers.new("bev", "BEVEL")
        b.width, b.segments = bevel, 3
    o.data.materials.append(material)
    bpy.ops.object.shade_smooth()
    return o


RACE0, RS_DONE = 400, 436                     # nEEG4speed finishes 39 s of work in 36 frames
WALL_PY, WALL_RS = A["wall"]
SPEED = WALL_RS / (RS_DONE - RACE0)            # simulated seconds per frame, shared by both timers
timers = []
for side, (name, color, wall, cores_on) in enumerate((("Python stack", ORANGE, WALL_PY, (0,)),
                                                      ("nEEG4speed", BLUE, WALL_RS, (0, 1, 2, 3)))):
    x = CX - 2.6 + 5.2 * side
    box((x, 0, 0.1), (3.0, 3.0, 0.16), m_sub, 0.03, "substrate")
    box((x, 0, 0.26), (2.3, 2.3, 0.14), m_ihs, 0.05, "ihs")
    for k in range(-6, 7):                        # gold pads along the substrate edge
        for (dx, dy) in ((k * 0.2, -1.55), (k * 0.2, 1.55), (-1.55, k * 0.2), (1.55, k * 0.2)):
            box((x + dx, dy, 0.03), (0.1 if abs(dy) > 1 else 0.14, 0.14 if abs(dy) > 1 else 0.1, 0.04), m_pin, 0, "pad")
    text(name, 0.2, mat("lbl" + name, INK if side else INK, rough=0.3, emit=color, strength=1.5), "Bold", 0.01,
         loc=(x, -0.2, 0.36), rot=(0, 0, 0))
    # the die, lifted out of the package: four cores, each with its cache grid
    for ci in range(4):
        cx = x + (-0.48 if ci % 2 == 0 else 0.48)
        cz = 0.95 + (0.48 if ci < 2 else -0.48) + 0.5
        m_core, strength = glow(f"core{side}{ci}", color, 0.0)
        core = box((cx, 0.0, cz), (0.82, 0.12, 0.82), mat(f"coreframe{side}{ci}", (0.08, 0.09, 0.1), rough=0.3, metal=0.8), 0.015, "core")
        pane = box((cx, -0.065, cz), (0.7, 0.01, 0.7), m_core, 0, "pane")
        for g in range(1, 4):
            box((cx - 0.35 + 0.175 * g, -0.072, cz), (0.012, 0.004, 0.7), m_trace_dim, 0, "grid")
            box((cx, -0.072, cz - 0.35 + 0.175 * g), (0.7, 0.004, 0.012), m_trace_dim, 0, "grid")
        on = ci in cores_on
        strength.default_value = 0.0
        strength.keyframe_insert("default_value", frame=RACE0 - 2)
        level = 9.0 if on else (2.5 if (side == 0 and ci == 1) else 0.0)     # Python: one core, a second one at times
        strength.default_value = level
        strength.keyframe_insert("default_value", frame=RACE0 + 4)
        if side == 1:                               # nEEG4speed is done and idles
            strength.keyframe_insert("default_value", frame=RS_DONE)
            strength.default_value = 1.0
            strength.keyframe_insert("default_value", frame=RS_DONE + 10)
        if side == 0 and ci == 1:                   # the second Python core flickers on and off
            for f in range(RACE0 + 8, 560, 14):
                strength.default_value = 0.0 if (f // 14) % 2 else 2.5
                strength.keyframe_insert("default_value", frame=f)
    # progress track, fill and timer above each chip
    ty = 2.7
    box((x, 0.06, ty + 0.5), (2.8, 0.08, 0.1), mat("track", (0.1, 0.11, 0.13), rough=0.3), 0.03, "track")
    m_fill, _ = glow("fill" + name, color, 6.0)
    h = 0.07                                          # a bar of length 1 that grows from its left end
    fm = bpy.data.meshes.new("fill")
    fm.from_pydata([(x_, y_, z_) for x_ in (0, 1) for y_ in (-h, h) for z_ in (-h, h)], [],
                   [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    fill = link(bpy.data.objects.new("fill", fm))
    fill.location = (x - 1.36, -0.06, ty + 0.5)
    fill.data.materials.append(m_fill)
    fill.scale = (0.0001, 1, 1)
    fill.keyframe_insert("scale", frame=RACE0)
    done_frame = RACE0 + wall / SPEED
    fill.scale = (2.72 * min(1.0, (560 - RACE0) / (done_frame - RACE0)), 1, 1)
    fill.keyframe_insert("scale", frame=min(560, done_frame))
    for fc in fill.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"
    m_t, _ = glow("timer" + name, INK, 2.5)
    t = text("0 s", 0.3, m_t, "SemiBold", 0.01, loc=(x + 0.9, -0.05, ty + 0.95))
    nm = text(name, 0.3, mat("nm" + name, color, rough=0.3, emit=color, strength=2.0), "Bold", 0.012, "LEFT", loc=(x - 1.4, -0.05, ty + 0.95))
    timers.append((t, wall))
caption("same job, same machine", 384, 458)

# the timers count simulated seconds on one shared time scale
def set_timers(scene, *_):
    f = scene.frame_current
    for t, wall in timers:
        sec = max(0.0, min(wall, (f - RACE0) * SPEED))
        t.data.body = f"{sec:.0f} s" + ("  ✓" if sec >= wall else "")


bpy.app.handlers.frame_change_pre.append(set_timers)
area("key_c", (CX + 3.0, -8.0, 9.0), (CX, 0, 1.0), 8.0, 1700)
area("rim_c", (CX - 6.0, 7.0, 6.0), (CX, 0, 1.0), 8.0, 1800, (0.55, 0.75, 1.0))

# ============================================================================ 5 results
py_cpu, rs_cpu = A["cpu"]
py_mem, rs_mem = A["mem"]
cards = [(f"{WALL_PY / WALL_RS:.1f}×", "faster"), (f"{py_cpu / rs_cpu:.1f}×", "less CPU time"), (f"{py_mem / rs_mem:.1f}×", "less memory")]
m_glass = mat("glass", (0.12, 0.16, 0.22), rough=0.15, alpha=0.55, coat=1.0)
m_big, _ = glow("big", BLUE, 4.0)
m_small, _ = glow("small", INK, 1.8)
m_edge, _ = glow("edge", BLUE, 5.0)
for k, (big, small) in enumerate(cards):
    root = link(bpy.data.objects.new("card", None))
    root.location = (CX - 2.7 + 2.7 * k, -1.2, 3.1)
    pane = box((0, 0, 0), (2.3, 0.05, 1.35), m_glass, 0.08, "card")
    pane.parent = root
    edge = box((0, 0.03, -0.62), (2.0, 0.02, 0.025), m_edge, 0, "edge")
    edge.parent = root
    a = text(big, 0.5, m_big, "Black", 0.03, loc=(0, -0.05, 0.12))
    a.parent = root
    b = text(small, 0.16, m_small, "SemiBold", 0.008, loc=(0, -0.05, -0.36))
    b.parent = root
    f0 = 532 + 10 * k
    root.rotation_euler = (0, 0, math.radians(-80))
    root.scale = (0.001, 0.001, 0.001)
    root.keyframe_insert("rotation_euler", frame=f0)
    root.keyframe_insert("scale", frame=f0)
    root.rotation_euler = (0, 0, 0)
    root.scale = (1, 1, 1)
    root.keyframe_insert("rotation_euler", frame=f0 + 18)
    root.keyframe_insert("scale", frame=f0 + 18)
    root.keyframe_insert("scale", frame=604 + 3 * k)
    root.scale = (0.001, 0.001, 0.001)
    root.keyframe_insert("scale", frame=616 + 3 * k)
    ease(root)

# ============================================================================ 6 title
TZ = 5.6
parts = [("n", BLUE), ("EEG", INK), ("4", YELLOW), ("speed", INK)]
objs = []
for s_, col in parts:
    m_t = mat("title" + s_, col, rough=0.25, metal=0.3, emit=col, strength=1.2 if col != INK else 0.4, coat=1.0)
    objs.append(text(s_, 1.0, m_t, "Black", 0.14, "LEFT", loc=(0, 0, TZ)))
bpy.context.view_layer.update()
widths = [o.dimensions.x for o in objs]
x = CX - (sum(widths) + 0.05 * 3) / 2
for o, w in zip(objs, widths):
    o.location.x = x
    x += w + 0.05
for i, o in enumerate(objs):
    z = o.location.z
    o.location.z = z + 1.5
    o.keyframe_insert("location", frame=618 + 5 * i)
    o.location.z = z
    o.keyframe_insert("location", frame=636 + 5 * i)
    ease(o)
    pop(o, 618 + 5 * i, dur=16)
m_sub_t, _ = glow("subt", GREY, 1.6)
st = text("native EEG for speed  ·  one Rust binary  ·  open source", 0.2, m_sub_t, "Regular", 0.004, loc=(CX, 0, TZ - 0.85))
pop(st, 650)
m_acc, _ = glow("acc", YELLOW, 2.2)
ac = text(f"{A['values_compared'] / 1e6:.0f} million values checked against Python  ·  worst difference {A['worst_rel'] * 100:.3f} %",
          0.17, m_acc, "SemiBold", 0.004, loc=(CX, 0, TZ - 1.25))
pop(ac, 662)
m_url, _ = glow("url", BLUE, 3.0)
ur = text("github.com/nircaf/nEEG4speed", 0.3, m_url, "Bold", 0.01, loc=(CX, 0, TZ - 1.8))
pop(ur, 674)

# ============================================================================ save and render
if FIRST == 1 or PICK:
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "film.blend"))
if PICK:
    S.render.resolution_percentage = 40
    E.taa_render_samples = 12
for f in (PICK or (range(FIRST, LAST + 1) if FIRST <= LAST else range(FIRST, LAST - 1, -1))):     # backwards when FIRST > LAST
    S.frame_set(f)
    S.render.filepath = str(OUT / f"f_{f:04d}.png")
    if not Path(S.render.filepath).exists():           # two workers meet in the middle and skip finished frames
        bpy.ops.render.render(write_still=True)
print("done", FIRST, LAST)
