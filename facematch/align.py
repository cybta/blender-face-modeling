"""Auto Align: find the face in each photo and put the anchors on it."""
import json
import os
import subprocess
import sys

import bpy
import numpy as np

from . import model, solver

BINARY = os.path.join(os.path.dirname(__file__), "bin", "facedetect")
# dots along the nose that are read off the outline in the two side photos
OUTLINE = ("bridge", "noseBoneTop", "noseBone", "noseMid", "noseSupra", "noseTip", "noseUnderTip")
REACH = 70             # search distance either side of the mesh outline, in pixels of a 4608 px high photo


def available():
    return sys.platform == "darwin" and os.path.exists(BINARY)


def detect(images):
    """One dict per image; without "nose" when no face was found."""
    os.chmod(BINARY, 0o755)                # zip installs can lose the executable flag
    paths = [bpy.path.abspath(i.filepath, library=i.library) for i in images]
    run = subprocess.run([BINARY, *paths], capture_output=True, timeout=60)
    if run.returncode:
        raise RuntimeError("The face detector could not run: " + run.stderr.decode(errors="replace")[-200:])
    return json.loads(run.stdout)


def anchors_from(face, mirrored, key):
    """{anchor: (u, v, weight)}. A weight of 1 is as trusted as a hand-placed pin."""
    p = {k: np.array(v) for k, v in face.items() if isinstance(v, list)}
    if mirrored:
        for v in p.values():
            v[:, 0] = 1 - v[:, 0]
    # the detector's "left" is the left edge of the file, which is the subject's right
    a, b = ("L", "R") if mirrored else ("R", "L")
    out = {}

    def put(name, point, weight):
        out[name] = (float(point[0]), float(point[1]), weight)

    for s, eye, brow in ((a, "leftEye", "leftBrow"), (b, "rightEye", "rightBrow")):
        put("eyeOut" + s, p[eye][0], 0.9)
        put("eyeIn" + s, p[eye][3], 0.9)
        put("eyeTop" + s, (p[eye][1] + p[eye][2]) / 2, 0.6)
        put("eyeBottom" + s, (p[eye][4] + p[eye][5]) / 2, 0.6)
        put("browMid" + s, (p[brow][1] + p[brow][4]) / 2, 0.4)
        put("browIn" + s, (p[brow][2] + p[brow][3]) / 2, 0.4)
    c = p["contour"]
    for s, ala, lip, jaw, low, ear in ((a, 2, 13, 12, 10, 15), (b, 6, 7, 4, 6, 1)):
        put("ala" + s, p["nose"][ala], 0.6 if key == "F" else 0.3)
        put("mouth" + s, p["lips"][lip], 0.8)
        put("earFront" + s, c[ear], 0.3)
        put("jaw" + s, c[jaw], 0.4)
        put("jawLow" + s, c[low], 0.3)
    if key == "F":                         # elsewhere these would fight the traced outline
        put("alaTop" + a, p["nose"][1], 0.4)
        put("alaTop" + b, p["nose"][7], 0.4)
        put("bridge", p["noseCrest"][0], 0.4)
        put("noseMid", p["noseCrest"][2], 0.4)
    put("noseTip", p["noseCrest"][3], 0.8 if key == "F" else 0.3)
    put("noseBase", p["nose"][4], 0.8)
    put("lipTop", p["lips"][3], 0.6)
    put("lipBottom", p["lips"][10], 0.6)
    put("chin", c[8], 0.5)

    if key != "F":                         # the far side is hidden or guessed
        far = "R" if key.endswith("L") else "L"
        out = {k: v for k, v in out.items() if not k.endswith(far) and not k.startswith("jaw")}
    return {k: v for k, v in out.items() if 0 < v[0] < 1 and 0 < v[1] < 1}


def photo_edge(px, start, inward, reach):
    """Distance from `start` along `inward` at which the plain backdrop ends, or None."""
    h, w = px.shape[:2]
    steps = np.arange(int(2 * reach))
    across = np.array([-inward[1], inward[0]])
    total = 0
    for k in range(-3, 4):                 # a few parallel lines, to calm the noise
        xy = start + across * k + inward * steps[:, None]
        x = np.clip(xy[:, 0].astype(int), 0, w - 1)
        y = np.clip(xy[:, 1].astype(int), 0, h - 1)
        total = total + px[y, x]
    line = total / 7
    wall = np.median(line[:12], axis=0)
    differs = np.linalg.norm(line - wall, axis=1) > 0.11
    run = np.convolve(differs, np.ones(5), "valid") == 5
    found = np.flatnonzero(run)
    return float(found[0]) if len(found) and found[0] > 6 else None


def mesh_edge(segments, start, direction):
    """Furthest point of the projected mesh along the line start + s * direction."""
    a, b = segments[:, 0], segments[:, 1]
    e = b - a
    det = direction[0] * -e[:, 1] + e[:, 0] * direction[1]
    ok = np.abs(det) > 1e-9
    r = a[ok] - start
    s = (r[:, 0] * -e[ok, 1] + e[ok, 0] * r[:, 1]) / det[ok]
    t = (direction[0] * r[:, 1] - direction[1] * r[:, 0]) / det[ok]
    hit = (t >= 0) & (t <= 1) & (np.abs(s) < 60)
    return float(s[hit].max()) if hit.any() else None


def trace_outline(scene, head, pins, state, key, px):
    """Move the nose dots of one side view onto the outline seen in the photo."""
    lib = model.library()
    V = head.deformed(pins, state)
    me = head.obj.data
    me.calc_loop_triangles()
    tris = lib["tris"]
    normals = np.zeros_like(V)
    fn = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
    for k in range(3):
        np.add.at(normals, tris[:, k], fn)

    R, t = solver.camera_matrix(model.YAW[key], state["cams"][key])
    h, w = px.shape[:2]
    size = np.array([w, h])
    edges = lib["edges"][lib["profile"][lib["edges"]].all(1)]
    segments = solver.project(V, R, t, state["F"], w / h)[edges] * size
    reach = REACH * h / 4608

    moved = 0
    for pin in pins:
        if pin.get("name") not in OUTLINE or (key in pin["obs"] and key not in pin.get("auto", {})):
            continue                       # leave hand-placed dots alone
        v = pin["tri"][0]
        at = solver.project(V[[v]], R, t, state["F"], w / h)[0] * size
        n = (R @ normals[v])[:2]           # points out of the face, in the picture plane
        n /= max(np.linalg.norm(n), 1e-9)
        on_mesh = mesh_edge(segments, at, n)
        if on_mesh is None:
            continue
        edge = photo_edge(px, at + n * (on_mesh + reach), -n, reach)
        if edge is None:
            continue
        shift = reach - edge               # positive: the photo's outline is further out
        uv = (at + n * shift) / size
        pin["obs"][key] = [float(uv[0]), float(uv[1])]
        pin.setdefault("auto", {})[key] = 1.0 if pin["name"] == "noseUnderTip" else 2.0
        moved += 1
    return moved


def sort_photos(scene, faces):
    """Give each photo the slot that matches where the face points. Returns {image: slot}."""
    fm = scene.facematch
    before = {v.key: v.image for v in fm.views if v.image}
    wanted = []
    for key, image in before.items():
        face = faces[image.name]
        if "nose" in face:
            yaw = np.degrees(face["yaw"]) * (1 if fm.mirrored else -1)
            wanted += [(abs(yaw - np.degrees(model.YAW[slot])), slot != key, slot, image) for slot in model.YAW]
    slots = {}
    for off, _, slot, image in sorted(wanted, key=lambda w: w[:2]):
        if off < 40 and slot not in slots.values() and image not in slots:
            slots[image] = slot
    free = [k for k in model.YAW if k not in slots.values()]
    for key, image in before.items():      # no face found: stay put if possible
        if image not in slots:
            slots[image] = key if key in free else free[0]
            free.remove(slots[image])

    move = {key: slots[image] for key, image in before.items()}
    if any(k != s for k, s in move.items()):
        for v in fm.views:
            v.image = None
        for image, slot in slots.items():
            model.view_of(scene, slot).image = image
        pins, _ = model.load(scene)
        for p in pins:
            for field in ("obs", "auto"):
                p[field] = {move[k]: x for k, x in p.get(field, {}).items() if k in move}
        model.save(scene, pins, None)
    return slots


def auto_align(context):
    """Returns the names of photos in which no face was found."""
    scene = context.scene
    fm = scene.facematch
    images = [v.image for v in fm.views if v.image]
    faces = {i.name: f for i, f in zip(images, detect(images))}
    slots = sort_photos(scene, faces)

    head = model.Head(fm.target)
    pins, _ = model.load(scene)
    model.with_anchors(pins, head)
    missed = []
    for image, key in slots.items():
        for p in pins:                     # forget earlier automatic positions, keep manual ones
            if key in p.get("auto", {}):
                p["obs"].pop(key, None)
                p["auto"].pop(key)
        if "nose" not in faces[image.name]:
            missed.append(image.name)
            continue
        found = anchors_from(faces[image.name], fm.mirrored, key)
        for p in pins:
            hit = found.get(p.get("name"))
            if hit and key not in p["obs"]:
                p["obs"][key] = [hit[0], hit[1]]
                p.setdefault("auto", {})[key] = hit[2]
    model.save(scene, pins, None)
    model.ensure_cameras(scene)
    state = model.refit(scene, head, fresh=True)

    sides = {k: model.pixels(model.view_of(scene, k).image, fm.mirrored)
             for i, k in slots.items() if k in ("L", "R") and "nose" in faces[i.name]}
    for _ in range(3):                     # each pass starts from a better fit
        pins, state = model.load(scene)
        if sum(trace_outline(scene, head, pins, state, k, px) for k, px in sides.items()):
            model.save(scene, pins, state)
            model.refit(scene, head)
    return missed
