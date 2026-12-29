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
OUTLINE = ("bridge", "noseBoneTop", "noseBone", "noseMid", "noseSupra", "noseTip", "noseUnderTip",
           "forehead", "lipTop", "lipBottom", "chinDip", "chin")
NOSE = ("bridge", "noseBoneTop", "noseBone", "noseMid", "noseSupra", "noseTip")
SKULL = {"skullTop": 13, "skullUp": 11, "skullBack": 10, "skullLow": 1, "neckFront": 0}     # mm of short hair there
EAR = ("earOutTop", "earOutUp", "earOutMid", "earOutLow")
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
        put(("faceSide" if key == "F" else "earFront") + s, c[ear], 0.3)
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
    put("chinFront" if key == "F" else "chin", c[8], 0.5)

    if key in ("L", "R"):                  # in profile the front of the eye is all there is to see of the lids
        for s, eye in ((a, "leftEye"), (b, "rightEye")):
            tip, corner = p[eye][3], p[eye][0]
            put("lidFront" + s, (tip[0] + 0.12 * (corner[0] - tip[0]), (p[eye][1] + p[eye][2])[1] / 2), 0.6)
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


def mesh_edge(segments, start, direction, limit=60):
    """Furthest point of the projected mesh along the line start + s * direction."""
    a, b = segments[:, 0], segments[:, 1]
    e = b - a
    det = direction[0] * -e[:, 1] + e[:, 0] * direction[1]
    ok = np.abs(det) > 1e-9
    r = a[ok] - start
    s = (r[:, 0] * -e[ok, 1] + e[ok, 0] * r[:, 1]) / det[ok]
    t = (direction[0] * r[:, 1] - direction[1] * r[:, 0]) / det[ok]
    hit = (t >= 0) & (t <= 1) & (np.abs(s) < limit)
    return float(s[hit].max()) if hit.any() else None


def trace_outline(scene, head, pins, contour, state, key, px, reach=REACH):
    """Move the dots and hidden points on the middle of the face onto the outline seen in one side photo."""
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
    edges = lib["edges"][lib["midline"][lib["edges"]].all(1)]
    segments = solver.project(V, R, t, state["F"], w / h)[edges] * size
    reach = reach * h / 4608

    skin = None
    nose = next((p for p in pins if p.get("name") == "noseMid"), None)
    if nose:                               # a patch of bare skin, to tell hair and brows from forehead
        x, y = (solver.project(V[[nose["tri"][0]]], R, t, state["F"], w / h)[0] * size).astype(int)
        inwards = int(np.sign((R @ np.array([0, 1, 0]))[0]) * 60 * h / 4608)
        patch = px[max(y - 15, 0):y + 15, max(x + inwards - 15, 0):x + inwards + 15]
        skin = float(np.median(patch.mean(2))) if patch.size else None

    moved = 0
    for pin in pins + contour:
        name = pin.get("name")
        if name not in OUTLINE and not pin.get("contour"):
            continue
        if key in pin["obs"] and key not in pin.get("auto", {}):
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
        high = head.base[v][2] > head.centre[2]
        if high and skin is not None:
            inside = (at + n * shift - n * 12 * h / 4608).astype(int)
            if not (0 <= inside[0] < w and 0 <= inside[1] < h) or px[inside[1], inside[0]].mean() < 0.6 * skin:
                pin["obs"].pop(key, None)
                pin.setdefault("auto", {}).pop(key, None)
                continue                   # hair or a brow sticks out there, not skin
        uv = (at + n * shift) / size
        pin["obs"][key] = [float(uv[0]), float(uv[1])]
        pin.setdefault("auto", {})[key] = 2.0 if name in NOSE else 1.0
        moved += 1
    return moved


def trace_throat(head, pins, state, key, px):
    """The corner between chin and neck in a side photo: there the plain wall reaches furthest in."""
    pin = next((p for p in pins if p.get("name") == "throat" + key), None)
    if not pin or (key in pin["obs"] and key not in pin.get("auto", {})):
        return
    for field in ("obs", "auto"):
        pin.setdefault(field, {}).pop(key, None)
    h, w = px.shape[:2]
    size, unit = np.array([w, h]), h / 4608
    R, t = solver.camera_matrix(model.YAW[key], state["cams"][key])
    chin = next(p["tri"][0] for p in pins if p.get("name") == "chin")
    P = solver.project(head.deformed(pins, state), R, t, state["F"], w / h) * size
    at, tip = P[pin["tri"][0]], P[chin]
    face = float(np.sign(tip[0] - at[0]))
    step = max(int(4 * unit), 1)
    # a window below the chin, from its tip to well inside the neck
    ahead, inside = abs(tip[0] - at[0]) * 0.75, 260 * unit
    x0, x1 = sorted((at[0] + face * ahead, at[0] - face * inside))
    x0, x1 = int(max(x0, 0)), int(min(x1, w - 1))
    y0, y1 = int(max(at[1] - 220 * unit, 0)), int(min(at[1] + 260 * unit, h - 1))
    if x1 - x0 < 20 * step or y1 - y0 < 20 * step:
        return
    small = px[y0:y1, x0:x1]
    small = small[:small.shape[0] // step * step, :small.shape[1] // step * step]
    small = small.reshape(small.shape[0] // step, step, small.shape[1] // step, step, 3).mean((1, 3))
    rows, cols = small.shape[:2]
    corner = small[-rows // 6:, -cols // 6:] if face > 0 else small[-rows // 6:, :cols // 6]
    like = np.linalg.norm(small - np.median(corner.reshape(-1, 3), axis=0), axis=2) < 0.11
    wall = np.zeros_like(like)             # the part of it that hangs together with that corner
    wall[-1, -1 if face > 0 else 0] = True
    while True:
        new = wall.copy()
        new[1:] |= wall[:-1]
        new[:-1] |= wall[1:]
        new[:, 1:] |= wall[:, :-1]
        new[:, :-1] |= wall[:, 1:]
        new &= like
        if np.array_equal(new, wall):
            break
        wall = new
    y, x = np.nonzero(wall)
    if len(x) < 0.05 * wall.size:
        return
    best = np.argmax(-face * x - y)
    if y[best] == 0 or x[best] in (0, cols - 1):
        return                             # ran out of the window: no corner here
    corner = np.array([x[best], y[best]]) * step + step / 2 + [x0, y0]
    # it is the outline of the mesh that belongs there, and the dot lies a little inside of it
    lib = model.library()
    near = np.linalg.norm(P - at, axis=1) < 160 * unit
    edges = lib["edges"][(near & lib["visible"] & (head.mask > 0.5))[lib["edges"]].all(1)]
    out = np.array([face, 1.0]) / np.sqrt(2)
    beyond = mesh_edge(P[edges], at, out, 100 * unit) if len(edges) else None
    uv = (corner - out * (beyond or 0)) / size
    pin["obs"][key], pin["auto"][key] = [float(uv[0]), float(uv[1])], 1.0


def level_throat(scene, head, pins, state):
    """Lift the middle of the throat to the height of its two sides, or it hangs like loose skin.
    No photo shows it: the near side is in front of it."""
    names = {p["name"]: p for p in pins if p.get("name")}
    middle, sides = names.get("throatMid"), [names.get("throatL"), names.get("throatR")]
    if not middle or middle["obs"] or not all(p and p["obs"] for p in sides):
        return False
    key = "L"
    view = model.view_of(scene, key)
    if key not in state["cams"] or not view or not view.image:
        return False
    V = head.deformed(pins, state, np.array([p["tri"][0] for p in (middle, *sides)]))
    goal = np.array([[V[0, 0], V[0, 1], V[1:, 2].mean()]])
    R, t = solver.camera_matrix(model.YAW[key], state["cams"][key])
    uv = solver.project(goal, R, t, state["F"], model.aspect_of(view.image))[0]
    middle["obs"], middle["auto"] = {key: [float(uv[0]), float(uv[1])]}, {key: 1.0}
    return True


def trace_far(head, pins, state, key, px):
    """Dots on the outline of the hair and the neck in the side photos and of the ears in the front photo."""
    lib = model.library()
    V = head.deformed(pins, state)
    h, w = px.shape[:2]
    size, unit = np.array([w, h]), h / 4608
    R, t = solver.camera_matrix(model.YAW[key], state["cams"][key])
    edges = lib["edges"][(lib["visible"] & (head.mask > 0.5))[lib["edges"]].all(1)]
    P = solver.project(V, R, t, state["F"], w / h) * size
    segments = P[edges]
    middle = P[[p["tri"][0] for p in pins if p.get("name") == "noseMid"][0]].astype(int)
    nose = px[max(middle[1] - 15, 0):middle[1] + 15, max(middle[0] - 40, 0):middle[0] + 40]
    skin = float(np.median(nose.mean(2))) if nose.size else 0.6
    centre = P[lib["visible"] & (head.mask > 0.9)].mean(0)
    for pin in pins:
        name = pin.get("name", "")
        if name[:-1] not in (EAR if key == "F" else SKULL) or not model.shown_in(pin, key):
            continue
        if key in pin["obs"] and key not in pin.get("auto", {}):
            continue
        for field in ("obs", "auto"):
            pin.setdefault(field, {}).pop(key, None)
        at = P[pin["tri"][0]]
        slide = lib["anchors"][name].get("slide")
        if name[:-1] == "earOutTop":       # from above; from the side the line could pass over the ear
            n = np.array([0.0, -1.0])
        elif slide:                        # straight away from the outline
            n = (R @ slide)[1::-1] * [1, -1]
        else:
            n = np.array([float(np.sign(at[0] - centre[0])), 0.0])
        n = n / np.linalg.norm(n)
        n = n if n @ (at - centre) > 0 else -n
        reach = (350 if name[:-1] in SKULL else 130) * unit
        on_mesh = mesh_edge(segments, at, n, reach)
        if on_mesh is None:
            continue
        inwards = np.array([float(np.sign(centre[0] - at[0])), 0.0]) * unit
        edge, shift, columns = None, None, 0            # the ear may be narrower than the mesh: look further in, take its highest point
        for step in (range(0, 105, 15) if name[:-1] == "earOutTop" else (0,)):
            start = at + n * (on_mesh + reach) + inwards * step
            if step and shift is not None and not shift.any():
                break                      # found right away; hair may stick out further in
            if columns < 4 and 0 <= start[0] < w and 0 <= start[1] < h:
                found = photo_edge(px, start, -n, reach)
                columns += columns > 0 or found is not None
                if found is not None and (edge is None or found < edge):
                    edge, shift = found, inwards * step
        if edge is None:
            continue
        out = on_mesh + reach - edge
        if name[:-1] in SKULL:
            x, y = np.clip(at + n * (out - 45 * unit), 0, size - 1).astype(int)
            r = max(int(20 * unit), 1)     # a patch, as single hairs can be bright
            patch = px[max(y - r, 0):y + r, max(x - r, 0):x + r]
            hair = SKULL[name[:-1]] if patch.mean() < 0.8 * skin else 0
            out -= hair / 1000 * state["F"] * h / float(V[pin["tri"][0]] @ R[2] + t[2])
        out -= on_mesh                     # the dot lies a little inside the outline of the mesh
        uv = (at + shift + n * out) / size
        pin["obs"][key] = [float(uv[0]), float(uv[1])]
        pin["auto"][key] = 0.6


def trace_sides(scene, head, pins, state, key, px):
    """Hidden points on the outline of cheeks and jaw: the far side at 45 degrees, both sides from the front."""
    lib = model.library()
    rest = lib["male"][:, 2]               # heights on the male head, same vertices on both
    if key == "F":                         # higher up the ears are the outline, not the cheeks
        ids = np.flatnonzero(lib["face"] & (rest < 1.543))
    else:                                  # lashes and brows blur the outline around the eye
        ids = np.flatnonzero(lib["face"] & ((rest < 1.594) | (rest > 1.624)))
    V = head.deformed(pins, state)
    h, w = px.shape[:2]
    size = np.array([w, h])
    R, t = solver.camera_matrix(model.YAW[key], state["cams"][key])
    P = solver.project(V[ids], R, t, state["F"], w / h) * size
    reach = REACH * h / 4608
    wall = np.median(px[:h // 20].reshape(-1, 3), axis=0)
    nose = next(p["tri"][0] for p in pins if p.get("name") == "noseMid")
    middle = solver.project(V[[nose]], R, t, state["F"], w / h)[0] * size
    x, y = middle.astype(int)
    skin = float(np.median(px[max(y - 15, 0):y + 15, max(x - 15, 0):x + 15].mean(2)))

    # far side of the face: to the right of the picture for the subject's left view, and the other way round
    sides = {"F": (-1, 1), "45L": (-1,), "45R": (1,)}[key]
    out = []
    level = V[ids, 2]
    for s in sides:
        rim = []
        for z in np.linspace(level.min() + 0.004, level.max() - 0.004, 20):
            row = np.flatnonzero(np.abs(level - z) < 0.004)
            if len(row):
                rim.append(row[np.argmax(P[row, 0] * s)])
        if len(rim) < 3:
            continue
        rim = np.array(rim)
        line = P[rim]
        for i in range(1, len(rim) - 1):
            if max(np.abs(np.diff(level[rim[i - 1:i + 2]]))) > 0.02:
                continue                   # next to the gap at the eye
            along = line[i + 1] - line[i - 1]
            n = np.array([-along[1], along[0]])
            n = n / max(np.linalg.norm(n), 1e-9)
            n = n if n[0] * s > 0 else -n
            if abs(n[0]) < 0.35:
                continue                   # the underside of the chin: neck behind it, not wall
            start = line[i] + n * reach
            sx, sy = np.clip(start, 0, size - 1).astype(int)
            if np.linalg.norm(px[sy, sx] - wall) > 0.22:
                continue                   # an ear, the neck or clothes are behind this spot
            edge = photo_edge(px, start, -n, reach)
            if edge is None:
                continue
            uv = line[i] + n * (reach - edge)
            ix, iy = np.clip(uv - n * 14 * h / 4608, 0, size - 1).astype(int)
            if level[rim[i]] > V[nose, 2] and px[iy, ix].mean() < 0.6 * skin:
                continue                   # hair or a brow
            out.append({"tri": [int(ids[rim[i]])] * 3, "bary": [1.0, 0.0, 0.0], "contour": True,
                        "obs": {key: (uv / size).tolist()}, "auto": {key: 1.0}})
    return out


def sort_photos(scene, faces):
    """Give each photo the slot that matches where the face points. Returns {image: slot}."""
    fm = scene.facematch
    before = {v.key: v.image for v in fm.views if v.image}
    wanted = []
    for key, image in before.items():
        face = faces[image.name]
        if "nose" in face:
            yaw = np.degrees(face["yaw"]) * (1 if fm.mirrored else -1)
            wanted += [(abs(yaw - np.degrees(model.view_yaw(v))), v.key != key, v.key, image)
                       for v in scene.facematch.views]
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
            if hit and model.shown_in(p, key) and key not in p["obs"]:
                p["obs"][key] = [hit[0], hit[1]]
                p.setdefault("auto", {})[key] = hit[2]
    model.save(scene, pins, None)
    lib = model.library()
    contour = [{"tri": [int(v)] * 3, "bary": [1.0, 0.0, 0.0], "obs": {}, "auto": {}, "contour": True}
               for v in lib["contour"]]
    fm.contour_json = ""
    model.ensure_cameras(scene)
    state = model.refit(scene, head, fresh=True)

    sides = {k: model.pixels(model.view_of(scene, k).image, fm.mirrored)
             for i, k in slots.items() if "nose" in faces[i.name]}
    for wide in (1.7, 1.2, 1):             # each pass starts from a better fit
        pins, state = model.load(scene)
        rims = []
        for k, px in sides.items():
            if k in ("L", "R"):
                trace_outline(scene, head, pins, contour, state, k, px, REACH * wide)
                trace_throat(head, pins, state, k, px)
                trace_far(head, pins, state, k, px)
            else:
                rims += trace_sides(scene, head, pins, state, k, px)
                if k == "F":
                    trace_far(head, pins, state, k, px)
        if sides:
            model.save(scene, pins, state)
            fm.contour_json = json.dumps(contour + rims)
            model.refit(scene, head)
    pins, state = model.load(scene)
    if level_throat(scene, head, pins, state):
        model.save(scene, pins, state)
        model.refit(scene, head)
    return missed
