"""nEEG4speed teaser, built in Blender (Cycles): about 30 s, 1920x1080, 24 fps.

One camera flies through four stations on a glossy floor:
  1. the cortex (high-poly fsaverage pial surface), coloured by the heart's electric field (CFA r2),
     then by what is left after nEEG4speed's patient-specific cleaning
  2. ten EEG channels as glowing tubes, morphing from raw (with an artifact burst) to clean
  3. 3-D bars: total time, CPU time and peak memory, Python stack against nEEG4speed
  4. the name, the accuracy figure and the repository link

    python docs/video/blender/prepare_assets.py                        # -> assets.json
    blender -b --python docs/video/blender/teaser.py -- teaser.blend   # build the scene
    blender -b teaser.blend -o /tmp/frames/f_#### -a                   # render the frames
    ffmpeg -framerate 24 -i /tmp/frames/f_%04d.png -c:v libx264 -crf 18 -pix_fmt yuv420p teaser.mp4

Every number comes from assets.json, i.e. from nEEG4speed runs and bench/ results.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
A = json.load(open(HERE / "assets.json"))
FONT_DIR = Path("/usr/share/fonts/opentype/inter")
FPS = 24
END = 720

BLUE = (0.345, 0.769, 0.867)       # nEEG4speed  #58C4DD
ORANGE = (0.957, 0.447, 0.188)     # Python      #F47230
YELLOW = (1.0, 0.847, 0.4)
TEAL = (0.361, 0.816, 0.702)
INK = (0.93, 0.93, 0.93)
GREY = (0.55, 0.57, 0.6)
VIRIDIS = [(0.267, 0.005, 0.329), (0.231, 0.322, 0.545), (0.129, 0.569, 0.549), (0.369, 0.788, 0.384), (0.992, 0.906, 0.145)]


def srgb_to_lin(c):
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


def lin(c):
    return srgb_to_lin(c) + (1.0,)


def viridis(x):
    x = min(max(x, 0.0), 1.0) * (len(VIRIDIS) - 1)
    i = min(int(x), len(VIRIDIS) - 2)
    t = x - i
    return tuple(VIRIDIS[i][k] * (1 - t) + VIRIDIS[i + 1][k] * t for k in range(3))


def mix(a, b, t):
    return tuple(a[k] * (1 - t) + b[k] * t for k in range(3))


# ---------------------------------------------------------------------------- scene setup
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, END
scene.render.fps = FPS
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 64
scene.cycles.adaptive_threshold = 0.03
try:                                          # OIDN is missing from some distro builds of Blender
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.use_denoising = True
except TypeError:
    scene.cycles.use_denoising = False
scene.cycles.max_bounces = 6
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 3
scene.cycles.transmission_bounces = 2
scene.cycles.caustics_reflective = False
scene.cycles.caustics_refractive = False
scene.render.use_persistent_data = True
scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"

world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = lin((0.035, 0.04, 0.055))
bg.inputs["Strength"].default_value = 0.35


def material(name, color, rough=0.4, metal=0.0, emit=None, emit_strength=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = lin(color)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Coat Weight"].default_value = coat
    if emit is not None:
        p.inputs["Emission Color"].default_value = lin(emit)
        p.inputs["Emission Strength"].default_value = emit_strength
    return m


def link(obj):
    bpy.context.collection.objects.link(obj)
    return obj


def key_scale(obj, frame, s, interp="BACK"):
    obj.scale = (s, s, s)
    obj.keyframe_insert("scale", frame=frame)
    for fc in obj.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            if int(kp.co[0]) == frame:
                kp.interpolation = interp
                kp.easing = "EASE_OUT"


# floor: dark, glossy, catches reflections and soft shadows
bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
floor = bpy.context.object
floor.data.materials.append(material("floor", (0.018, 0.02, 0.026), rough=0.22, coat=0.4))

# camera, flying between stations, aimed at a moving target
cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 40
cam_data.dof.use_dof = True
cam_data.dof.aperture_fstop = 4.0
cam = link(bpy.data.objects.new("cam", cam_data))
scene.camera = cam
target = link(bpy.data.objects.new("target", None))
c = cam.constraints.new("TRACK_TO")
c.target, c.track_axis, c.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
cam_data.dof.focus_object = target


def shot(frame, cam_loc, tgt_loc):
    cam.location = cam_loc
    cam.keyframe_insert("location", frame=frame)
    target.location = tgt_loc
    target.keyframe_insert("location", frame=frame)


# text that always faces the camera
FONTS = {}


def font(weight):
    if weight not in FONTS:
        FONTS[weight] = bpy.data.fonts.load(str(FONT_DIR / f"Inter-{weight}.otf"))
    return FONTS[weight]


def text(body, size, mat, weight="Bold", extrude=0.02, align="CENTER"):
    cu = bpy.data.curves.new(body[:20], "FONT")
    cu.body = body
    cu.font = font(weight)
    cu.size = size
    cu.extrude = extrude
    cu.bevel_depth = extrude * 0.25
    cu.bevel_resolution = 2
    cu.align_x = align
    cu.align_y = "CENTER"
    ob = link(bpy.data.objects.new(body[:20], cu))
    ob.data.materials.append(mat)
    return ob


def billboard(loc):
    e = link(bpy.data.objects.new("board", None))
    e.location = loc
    t = e.constraints.new("TRACK_TO")
    t.target, t.track_axis, t.up_axis = cam, "TRACK_Z", "UP_Y"
    return e


def pop(obj, f_in, f_out=None, s=1.0):
    key_scale(obj, f_in - 1, 0.0)
    key_scale(obj, f_in + 10, s)
    if f_out is not None:
        key_scale(obj, f_out, s, "BEZIER")
        key_scale(obj, f_out + 8, 0.0, "BEZIER")


def area_light(name, loc, rot, size, energy, color):
    d = bpy.data.lights.new(name, "AREA")
    d.shape, d.size, d.energy, d.color = "DISK", size, energy, color
    o = link(bpy.data.objects.new(name, d))
    o.location, o.rotation_euler = loc, rot
    return o


def aim(o, at):
    o.rotation_euler = (Vector(at) - o.location).to_track_quat("-Z", "Y").to_euler()


m_ink = material("ink", (0.8, 0.8, 0.8), rough=0.35, emit=INK, emit_strength=0.12)
m_grey = material("grey", GREY, rough=0.5, emit=GREY, emit_strength=0.1)
m_blue = material("blue_txt", BLUE, rough=0.3, emit=BLUE, emit_strength=0.7)
m_orange = material("orange_txt", ORANGE, rough=0.3, emit=ORANGE, emit_strength=0.5)
m_yellow = material("yellow_txt", YELLOW, rough=0.3, emit=YELLOW, emit_strength=0.5)

# ---------------------------------------------------------------------------- 1 cortex
BR = Vector((0, 0, 1.45))
V, F = A["brain_v"], A["brain_f"]
me = bpy.data.meshes.new("cortex")
me.from_pydata([(v[0], v[1], v[2]) for v in V], [], [tuple(f) for f in F])
me.update()
for p in me.polygons:
    p.use_smooth = True
sulc = A["brain_sulc"]


def cortex_colours(vals):
    out = []
    for s, x in zip(sulc, vals):
        gray = mix((0.86, 0.85, 0.84), (0.42, 0.41, 0.41), s)
        out.append(mix(gray, viridis(x), min(max(x * 1.3, 0), 0.92)))
    return out


for name, vals in (("raw", A["brain_r2_raw"]), ("clean", A["brain_r2_clean"])):
    at = me.color_attributes.new(name, "FLOAT_COLOR", "POINT")
    for i, col in enumerate(cortex_colours(vals)):
        at.data[i].color = srgb_to_lin(col) + (1.0,)
brain = link(bpy.data.objects.new("cortex", me))
brain.location = BR
sub = brain.modifiers.new("subdiv", "SUBSURF")
sub.levels, sub.render_levels = 1, 2                       # 655,360 faces at render time
mb = bpy.data.materials.new("cortex")
mb.use_nodes = True
nt = mb.node_tree
p = nt.nodes["Principled BSDF"]
p.inputs["Roughness"].default_value = 0.42
p.inputs["Coat Weight"].default_value = 0.35
p.inputs["Coat Roughness"].default_value = 0.2
p.inputs["Subsurface Weight"].default_value = 0.0
a_raw, a_cln = nt.nodes.new("ShaderNodeAttribute"), nt.nodes.new("ShaderNodeAttribute")
a_raw.attribute_name, a_cln.attribute_name = "raw", "clean"
mx = nt.nodes.new("ShaderNodeMix")
mx.data_type = "RGBA"
nt.links.new(a_raw.outputs["Color"], mx.inputs[6])
nt.links.new(a_cln.outputs["Color"], mx.inputs[7])
nt.links.new(mx.outputs[2], p.inputs["Base Color"])
fac = mx.inputs[0]
fac.default_value = 0.0
fac.keyframe_insert("default_value", frame=112)
fac.default_value = 1.0
fac.keyframe_insert("default_value", frame=158)
brain.data.materials.append(mb)

# electrodes: small gold spheres just outside the cortex, each along its own direction
m_gold = material("gold", (1.0, 0.78, 0.36), rough=0.22, metal=1.0)
verts = [Vector(v) for v in V]
for e in A["elec"]:
    d = Vector(e).normalized()
    r = max(v.dot(d) for v in verts) * 1.06
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.028, segments=32, ring_count=16, location=BR + d * r)
    s = bpy.context.object
    bpy.ops.object.shade_smooth()
    s.data.materials.append(m_gold)

# slow spin of the brain itself, so the light rakes across the gyri
brain.rotation_euler = (0, 0, math.radians(-35))
brain.keyframe_insert("rotation_euler", frame=1)
brain.rotation_euler = (0, 0, math.radians(35))
brain.keyframe_insert("rotation_euler", frame=230)

area_light("key1", (2.5, 3.0, 4.2), (0, 0, 0), 3.0, 380, (1.0, 0.96, 0.9))
aim(bpy.data.objects["key1"], BR)
area_light("rim1", (-2.4, -2.6, 2.6), (0, 0, 0), 2.0, 380, (0.55, 0.8, 1.0))
aim(bpy.data.objects["rim1"], BR)
area_light("fill1", (-3.0, 3.0, 1.2), (0, 0, 0), 3.0, 140, (1.0, 0.7, 0.5))
aim(bpy.data.objects["fill1"], BR)

b1 = billboard(BR + Vector((0, 0, 0.92)))
t1 = text("the heart's field on the cortex", 0.16, m_ink, "SemiBold")
t1.parent = b1
pop(t1, 22, 104)
t1b = text(f"removed per patient  ·  r² {A['r2_mean'][0]:.2f} → {A['r2_mean'][1]:.2f}", 0.16, m_blue, "SemiBold")
t1b.parent = b1
pop(t1b, 118, 214)

# ---------------------------------------------------------------------------- 2 EEG tubes
EX, EZ0 = 8.0, 0.55
n = len(A["eeg_raw"])
npts = len(A["eeg_raw"][0])
m_trace = bpy.data.materials.new("trace")
m_trace.use_nodes = True
tn = m_trace.node_tree
tp = tn.nodes["Principled BSDF"]
tp.inputs["Roughness"].default_value = 0.3
tp.inputs["Emission Strength"].default_value = 1.2
cm = tn.nodes.new("ShaderNodeMix")
cm.data_type = "RGBA"
cm.inputs[6].default_value = lin((0.75, 0.76, 0.8))
cm.inputs[7].default_value = lin(BLUE)
tn.links.new(cm.outputs[2], tp.inputs["Base Color"])
tn.links.new(cm.outputs[2], tp.inputs["Emission Color"])
cm.inputs[0].default_value = 0.0
cm.inputs[0].keyframe_insert("default_value", frame=292)
cm.inputs[0].default_value = 1.0
cm.inputs[0].keyframe_insert("default_value", frame=330)

KR = 0.0016                                  # units per µV
for i in range(n):
    z = EZ0 + (n - 1 - i) * 0.18
    cu = bpy.data.curves.new(f"eeg{i}", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.006
    cu.bevel_resolution = 3
    sp = cu.splines.new("POLY")
    sp.points.add(npts - 1)
    for k, v in enumerate(A["eeg_raw"][i]):
        x = EX + 1.75 - 3.5 * k / (npts - 1)         # time runs left -> right as seen from +y
        sp.points[k].co = (x, 0.0, z + KR * v, 1.0)
    ob = link(bpy.data.objects.new(f"eeg{i}", cu))
    ob.data.materials.append(m_trace)
    ob.shape_key_add(name="raw")
    kc = ob.shape_key_add(name="clean")
    for k, v in enumerate(A["eeg_clean"][i]):
        x = EX + 1.75 - 3.5 * k / (npts - 1)
        kc.data[k].co = (x, 0.0, z + KR * 2.2 * v)
    kc.value = 0.0
    kc.keyframe_insert("value", frame=292 + i * 2)
    kc.value = 1.0
    kc.keyframe_insert("value", frame=322 + i * 2)

# scan plane sweeping across the recording as it is cleaned
bpy.ops.mesh.primitive_plane_add(size=1, location=(EX + 1.85, 0, EZ0 + 0.8))
scan = bpy.context.object
scan.scale = (0.012, 1, 2.0)
scan.rotation_euler = (math.radians(90), 0, 0)
scan.data.materials.append(material("scan", BLUE, emit=BLUE, emit_strength=12.0))
scan.keyframe_insert("location", frame=290)
scan.location.x = EX - 1.85
scan.keyframe_insert("location", frame=332)

area_light("key2", (EX + 1.5, 3.5, 3.5), (0, 0, 0), 4.0, 220, (1.0, 0.96, 0.9))
aim(bpy.data.objects["key2"], (EX, 0, 1.2))
b2 = billboard((EX, 0, EZ0 + n * 0.18 + 0.35))
t2 = text("raw EEG in", 0.2, m_ink, "SemiBold")
t2.parent = b2
pop(t2, 246, 284)
t2b = text("clean EEG out", 0.2, m_blue, "SemiBold")
t2b.parent = b2
pop(t2b, 300, 398)

# ---------------------------------------------------------------------------- 3 bars
CX = 16.0
metrics = [("total time", A["wall"], "{:.0f} s", "faster"), ("CPU time", A["cpu"], "{:.0f} s", "less CPU"), ("peak memory", A["mem"], "{:.1f} GB", "less memory")]
m_bar_py = material("bar_py", ORANGE, rough=0.28, coat=0.6)
m_bar_rs = material("bar_rs", BLUE, rough=0.28, coat=0.6, emit=BLUE, emit_strength=0.25)
HMAX = 2.3
for j, (label, (py, rs), fmt, word) in enumerate(metrics):
    gx = CX + 1.5 - 1.5 * j                           # left -> right as seen from +y
    for k, (val, mat) in enumerate(((py, m_bar_py), (rs, m_bar_rs))):
        h = HMAX * val / max(py, rs)
        bx = gx + 0.24 - 0.48 * k
        bpy.ops.mesh.primitive_cube_add(size=1, location=(bx, 0, 0))
        bar = bpy.context.object
        bar.dimensions = (0.4, 0.4, h)
        bpy.ops.object.transform_apply(scale=True)
        for v in bar.data.vertices:
            v.co.z += h / 2
        bev = bar.modifiers.new("bevel", "BEVEL")
        bev.width, bev.segments = 0.04, 5
        bar.data.materials.append(mat)
        bpy.ops.object.shade_smooth()
        f0 = 440 + j * 10 + k * 4
        bar.scale = (1, 1, 0.001)
        bar.keyframe_insert("scale", frame=f0)
        bar.scale = (1, 1, 1)
        bar.keyframe_insert("scale", frame=f0 + 26)
        vb = billboard((bx, 0, h + 0.17))
        vt = text(fmt.format(val), 0.11, m_ink, "SemiBold")
        vt.parent = vb
        pop(vt, f0 + 24)
    lb = billboard((gx, 0.5, 0.06))
    lt = text(label, 0.13, m_grey, "SemiBold")
    lt.parent = lb
    pop(lt, 436 + j * 10)
    rb = billboard((gx, 0, HMAX + 0.62))
    rt = text(f"{py / rs:.1f}×", 0.32, m_blue, "Black")
    rt.parent = rb
    rt.location = (0, 0.08, 0)
    rw = text(word, 0.12, m_ink, "SemiBold")
    rw.parent = rb
    rw.location = (0, -0.22, 0)
    pop(rt, 486 + j * 12)
    pop(rw, 490 + j * 12)
leg = billboard((CX, 0, HMAX + 1.28))
lp = text("Python stack", 0.13, m_orange, "SemiBold")
lp.parent = leg
lp.location = (-0.75, 0, 0)
lr = text("nEEG4speed", 0.13, m_blue, "Bold")
lr.parent = leg
lr.location = (0.75, 0, 0)
pop(lp, 432)
pop(lr, 436)
area_light("key3", (CX + 2.0, 4.0, 4.5), (0, 0, 0), 5.0, 330, (1.0, 0.96, 0.9))
aim(bpy.data.objects["key3"], (CX, 0, 1.0))
area_light("rim3", (CX - 1.0, -3.0, 3.0), (0, 0, 0), 4.0, 300, (0.55, 0.8, 1.0))
aim(bpy.data.objects["rim3"], (CX, 0, 1.0))

# ---------------------------------------------------------------------------- 4 name, accuracy, link
TX = 24.0
title = billboard((TX, 0, 1.55))
parts = [("n", m_blue), ("EEG", m_ink), ("4", m_yellow), ("speed", m_ink)]
widths = [0.34, 0.95, 0.36, 1.48]                         # Inter Black at size 0.62, measured below
objs = []
for (s, m), w in zip(parts, widths):
    o = text(s, 0.62, m, "Black", extrude=0.09, align="LEFT")
    o.parent = title
    objs.append(o)
bpy.context.view_layer.update()
x = 0.0
real = []
for o in objs:
    real.append(o.dimensions.x)
total = sum(real) + 0.03 * (len(real) - 1)
x = -total / 2
for o, w in zip(objs, real):
    o.location = (x, 0, 0)
    x += w + 0.03
for i, o in enumerate(objs):
    pop(o, 604 + i * 6)
sub_b = billboard((TX, 0, 1.0))
st = text("native EEG for speed  ·  open source  ·  for researchers and AI agents", 0.11, m_grey, "Regular", extrude=0.005)
st.parent = sub_b
pop(st, 632)
acc_b = billboard((TX, 0, 0.72))
at_ = text(f"{A['values_compared'] / 1e6:.0f} million values checked against Python  ·  worst difference {A['worst_rel'] * 100:.3f} %", 0.11, m_yellow, "SemiBold", extrude=0.005)
at_.parent = acc_b
pop(at_, 644)
url_b = billboard((TX, 0, 0.36))
ut = text("github.com/nircaf/nEEG4speed", 0.17, m_blue, "Bold", extrude=0.01)
ut.parent = url_b
pop(ut, 656)
area_light("key4", (TX + 1.0, 4.5, 3.8), (0, 0, 0), 6.0, 200, (1.0, 0.96, 0.9))
aim(bpy.data.objects["key4"], (TX, 0, 1.0))
area_light("rim4", (TX, -2.5, 3.5), (0, 0, 0), 5.0, 220, (0.55, 0.8, 1.0))
aim(bpy.data.objects["rim4"], (TX, 0, 1.2))

# ---------------------------------------------------------------------------- camera path
shot(1, (3.9, 1.9, 2.2), BR)
shot(110, (1.2, 4.0, 2.1), BR)
shot(212, (-2.9, 2.9, 2.3), BR)
shot(250, (EX + 0.9, 6.2, 2.2), (EX, 0, 1.4))
shot(380, (EX - 0.7, 5.3, 1.8), (EX, 0, 1.4))
shot(430, (CX + 2.2, 7.8, 3.7), (CX, 0, 1.6))
shot(570, (CX - 0.9, 6.8, 3.0), (CX, 0, 1.7))
shot(612, (TX + 0.3, 5.0, 1.5), (TX, 0, 1.05))
shot(END, (TX - 0.1, 4.4, 1.3), (TX, 0, 1.0))
for ob in (cam, target):
    for fc in ob.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"
            kp.handle_left_type = kp.handle_right_type = "AUTO_CLAMPED"

out = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else str(HERE / "teaser.blend")
bpy.ops.wm.save_as_mainfile(filepath=out)
print("saved", out)
