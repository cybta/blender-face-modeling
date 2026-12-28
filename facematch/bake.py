"""UV unwrap the head and project the photos onto it."""
import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import align, eyes, model, solver

UV_NAME = "FaceMatchUV"
LAYOUT = 2             # bump when unwrap() changes


# ---------------------------------------------------------------- UV unwrap

def unwrap(context, head):
    obj = head.obj
    me = obj.data
    head_faces = np.array([all(head.mask[i] > 0 for i in p.vertices) for p in me.polygons])
    if UV_NAME in me.uv_layers and obj.get("facematch_uv") == LAYOUT:
        return head_faces

    if UV_NAME in me.uv_layers:            # made by an older version, with folds of the ear on top of each other
        context.scene.facematch.export_path = ""       # exported files belong to the old layout
    else:
        me.uv_layers.new(name=UV_NAME)
    obj["facematch_uv"] = LAYOUT
    me.uv_layers.active = me.uv_layers[UV_NAME]
    for o in context.view_layer.objects:
        o.select_set(False)
    obj.hide_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    context.tool_settings.mesh_select_mode = (False, False, True)
    bm = bmesh.from_edit_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        f.select_set(False)
    for f in bm.faces:
        if head_faces[f.index]:
            f.select_set(True)

    bmesh.update_edit_mesh(me)
    # smart project copes with the separate eye and mouth shells of character meshes
    bpy.ops.uv.smart_project(angle_limit=np.radians(72), island_margin=0.004)
    bpy.ops.object.mode_set(mode="OBJECT")
    _separate_folds(context, head, head_faces)

    # pack the head into the 0..1 square and park the rest in a corner
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[UV_NAME].uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    in_head = np.zeros(len(me.loops), bool)
    for p in me.polygons:
        if head_faces[p.index]:
            in_head[p.loop_start:p.loop_start + p.loop_total] = True
    lo, hi = uv[in_head].min(0), uv[in_head].max(0)
    uv = (uv - lo) / (hi - lo).max() * 0.98 + 0.01
    uv[~in_head] = 0.0
    me.uv_layers[UV_NAME].uv.foreach_set("vector", uv.ravel())
    return head_faces


def _separate_folds(context, head, head_faces):
    """Where a fold, such as the rim of the ear, lies over other faces in the layout, give the lower faces
    a place of their own."""
    me = head.obj.data
    faces = np.flatnonzero(head_faces)
    loops = np.array([list(me.polygons[f].loop_indices)[:3] for f in faces])
    verts = np.array([me.polygons[f].vertices[:3] for f in faces])
    depth = np.linalg.norm(head.base[verts].mean(1) - head.centre, axis=1)
    layer = me.uv_layers[UV_NAME].uv
    uv = np.empty(len(me.loops) * 2, np.float32)
    layer.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    spots = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]]) / np.array([[3], [6], [6], [6]])
    down = Vector((0, 0, -1))
    moved = False
    for shift in range(1, 5):
        tri = uv[loops].astype(np.float64)
        height = depth + np.arange(len(faces)) * 1e-9
        flat = np.concatenate([tri, np.repeat(height[:, None, None], 3, 1)], 2)
        tree = BVHTree.FromPolygons(flat.reshape(-1, 3).tolist(), np.arange(len(faces) * 3).reshape(-1, 3).tolist())
        area = np.abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
        covered = np.zeros(len(faces), bool)
        for w in spots:
            for i, (x, y) in enumerate(np.einsum("j,ijk->ik", w, tri)):
                if area[i] > 1e-10 and not covered[i]:
                    covered[i] = tree.ray_cast(Vector((x, y, 1.0)), down)[2] not in (i, None)
        if not covered.any():
            break
        uv[loops[covered]] += [2.0 * shift, 0]
        moved = True
    if not moved:
        return
    layer.foreach_set("vector", uv.ravel())
    bpy.ops.object.mode_set(mode="EDIT")   # the faces of the head are still selected
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=False, margin=0.003)
    bpy.ops.object.mode_set(mode="OBJECT")


# ---------------------------------------------------------------- helpers

def _rasterise(tri_uv, size):
    """Per texel: which triangle covers it and its barycentric coordinates."""
    owner = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    p = tri_uv * size - 0.5
    for i, (a, b, c) in enumerate(p):
        lo = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int), 0)
        hi = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int), size - 1)
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-9 or np.any(hi < lo):
            continue
        x, y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        w1 = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / det
        w2 = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / det
        w0 = 1 - w1 - w2
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        owner[y[inside], x[inside]] = i
        bary[y[inside], x[inside]] = np.stack([w0[inside], w1[inside], w2[inside]], axis=1)
    return owner, bary


def _box(a, r):
    """Box blur of an (H, W, C) array using a summed area table."""
    k = 2 * r + 1
    for axis in (0, 1):
        pad = [(r + 1, r) if i == axis else (0, 0) for i in range(a.ndim)]
        s = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
        n = a.shape[axis]
        a = ((np.take(s, range(k, k + n), axis=axis) - np.take(s, range(0, n), axis=axis)) / k)
    return a.astype(np.float32)


def _fill(colour, weight):
    """Push-pull fill of texels that have no colour."""
    if colour.shape[0] <= 1:
        return colour
    w = weight[..., None]
    h, n = colour.shape[0] // 2, colour.shape[2]
    cw = (colour * w).reshape(h, 2, h, 2, n).sum((1, 3))
    ws = weight.reshape(h, 2, h, 2).sum((1, 3))
    small = cw / np.maximum(ws, 1e-8)[..., None]
    small = _fill(small, np.minimum(ws, 1.0))
    up = _box(np.repeat(np.repeat(small, 2, 0), 2, 1), 1)
    a = np.clip(w, 0, 1)
    return colour * a + up * (1 - a)


def _sample(image, uv, mirrored):
    w, h = image.size
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[::-1, :, :3]      # top row first
    if mirrored:
        px = px[:, ::-1]
    backdrop = _backdrop(px)
    x = np.clip(uv[:, 0] * w - 0.5, 0, w - 1.001)
    y = np.clip(uv[:, 1] * h - 0.5, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    top = px[y0, x0] * (1 - fx) + px[y0, x0 + 1] * fx
    bot = px[y0 + 1, x0] * (1 - fx) + px[y0 + 1, x0 + 1] * fx
    behind = backdrop[(y // 8).astype(int), (x // 8).astype(int)]
    cloth = _clothes(px)[(y // 8).astype(int), (x // 8).astype(int)]
    return top * (1 - fy) + bot * fy, behind, cloth


def _backdrop(px):
    """Plain wall behind the subject, at 1/8 scale: similar to the top border and connected to it."""
    small = px[::8, ::8]
    wall = np.median(small[:max(len(small) // 20, 1)].reshape(-1, 3), axis=0)
    # allow for softer light lower down: any bright pixel as colourless as the wall counts
    hi = small.max(axis=2)
    sat = (hi - small.min(axis=2)) / np.maximum(hi, 1e-6)
    wall_sat = (wall.max() - wall.min()) / max(wall.max(), 1e-6)
    like = (np.linalg.norm(small - wall, axis=2) < 0.13) | ((sat < wall_sat + 0.07) & (hi > 0.65 * wall.max()))
    reach = np.zeros_like(like)
    reach[0], reach[:, 0], reach[:, -1] = like[0], like[:, 0], like[:, -1]

    def grow(a):
        b = a.copy()
        b[1:] |= a[:-1]
        b[:-1] |= a[1:]
        b[:, 1:] |= a[:, :-1]
        b[:, :-1] |= a[:, 1:]
        return b

    while True:
        new = grow(reach) & like
        if np.array_equal(new, reach):
            break
        reach = new
    return grow(grow(reach))          # also drop the soft fringe around the outline


def _clothes(px):
    """Anything that is not skin or hair coloured, with a margin, at 1/8 scale. For use below the chin."""
    small = px[::8, ::8]
    cloth = (small[..., 0] - small[..., 2] < 0.06) | (small[..., 0] < 0.24)
    r = 5
    return _box(cloth[..., None].astype(np.float32), r)[..., 0] > 0.12


def _even(tris, tv, bary, colour, trust, hairless, skin, count, amount=0.65):
    """Per vertex gain that takes out the uneven light of the photos, so that neck, ears and face match."""
    total, weight = np.zeros((count, 3)), np.zeros(count)
    level = colour.mean(1) / skin.mean()
    ok = (trust > 0.5) & (hairless > 0.9) & (level > 0.72) & (level < 1.6)      # bare skin only
    for k in range(3):
        np.add.at(total, tv[ok, k], colour[ok] * bary[ok, k, None])
        np.add.at(weight, tv[ok, k], bary[ok, k])
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    for _ in range(90):                    # wide blur over the surface; holes fill from their surroundings
        total = total + np.stack([np.bincount(edges[:, 0], total[edges[:, 1], c], count) for c in range(3)], 1) / 6
        weight = weight + np.bincount(edges[:, 0], weight[edges[:, 1]], count) / 6
        big = max(weight.max(), 1e-9)
        total, weight = total / big, weight / big
    mean = np.where(weight[:, None] > 1e-7, total / np.maximum(weight, 1e-12)[:, None], skin)
    return np.clip((skin / np.maximum(mean, 1e-3)) ** amount, 0.72, 1.35)


def _spread(tris, tv, bary, colour, trust, count, default, rounds=200):
    """Vertex colours: known where trusted, diffused over the mesh elsewhere."""
    total = np.zeros((count, 3))
    weight = np.zeros(count)
    for k in range(3):
        w = bary[:, k] * trust ** 2
        np.add.at(total, tv[:, k], colour * w[:, None])
        np.add.at(weight, tv[:, k], w)
    known = weight > 0.2
    default = np.broadcast_to(np.asarray(default, np.float64), (count, 3))
    out = default.copy()
    out[known] = total[known] / weight[known, None]
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    degree = np.maximum(np.bincount(edges[:, 0], minlength=count), 1)[:, None]
    for _ in range(rounds):
        mean = np.stack([np.bincount(edges[:, 0], out[edges[:, 1], c], count) for c in range(3)], 1) / degree
        out[~known] = mean[~known] * 0.98 + default[~known] * 0.02
    return out


def _small_shells(tris, count):
    """True for vertices that are not part of the largest connected piece."""
    label = np.arange(count)
    while True:
        low = label[tris].min(1)
        new = label.copy()
        for k in range(3):
            np.minimum.at(new, tris[:, k], low)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    return label != np.bincount(label).argmax()


# ---------------------------------------------------------------- baking

def bake(context, size=2048, sharpness=4.0):
    scene = context.scene
    fm = scene.facematch
    head = model.Head(fm.target)
    obj = head.obj
    me = obj.data
    model.up_to_date(scene, head)
    pins, state = model.load(scene)
    if state:
        model.apply_shape(head, pins, state)       # scenes from an older version still have stretched eyes
    head_faces = unwrap(context, head)
    eyes.write_uv(head, me.uv_layers[UV_NAME])
    first = np.array([p.vertices[0] for p in me.polygons])
    eye_faces = eyes.parts(head)[first]
    head_faces &= eye_faces == 0           # the photos only paint skin
    verts = head.deformed(pins, state)

    me.calc_loop_triangles()
    tris = np.array([t.vertices for t in me.loop_triangles])
    loops = np.array([t.loops for t in me.loop_triangles])
    in_head = head_faces[[t.polygon_index for t in me.loop_triangles]]

    normals = np.zeros_like(verts)
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    for k in range(3):
        np.add.at(normals, tris[:, k], fn)
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]

    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[UV_NAME].uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    htris = tris[in_head]
    owner, bary = _rasterise(uv[loops[in_head]].astype(np.float64), size)
    covered = owner >= 0
    tv = htris[owner[covered]]
    b = bary[covered]
    pos = (verts[tv] * b[..., None]).sum(1)
    nrm = (normals[tv] * b[..., None]).sum(1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]

    # texels on small separate shells (eyeballs, teeth) should come from one view only
    extra = _small_shells(tris, len(verts))[tv[:, 0]]
    below_chin = pos[:, 2] < verts[np.unique(htris), 2].max() - 0.215

    bvh = BVHTree.FromPolygons(verts.tolist(), tris.tolist())
    used = np.unique(htris)
    # eyelids need the exact edge of each eye, which the four dots only roughly give
    part = eyes.parts(head)
    near_eye, faces = {}, {}
    soft = np.zeros(len(tv))               # fades out around the eyes, so that no edge shows
    if part.any():
        rest = (head.base[tv] * b[..., None]).sum(1)
        for name, sign in (("L", 1), ("R", -1)):
            ball = head.base[(part == 2) & ((head.base[:, 0] - head.centre[0]) * sign > 0)]
            middle = (ball.min(0) + ball.max(0)) / 2
            away = np.linalg.norm((rest - middle) / [1.35, 1.35, 1], axis=1)
            near_eye[name] = away < 0.024
            soft = np.maximum(soft, np.clip((0.024 - away) / 0.011, 0, 1))
        images = [v.image for v in fm.views if v.image]
        if align.available():
            try:
                faces = {i.name: f for i, f in zip(images, align.detect(images))}
            except (RuntimeError, OSError, ValueError):
                pass                       # fall back to the dots
    lib = model.library() if head.known else None
    on_ear = (np.where(lib["ear"][tv] > 0.02, 1.0, 0.0) * b).sum(1) if lib else np.zeros(len(tv))
    scalp = (lib["scalp"][tv] * b).sum(1) if lib else np.zeros(len(tv))
    side_photos = all(any(v.key == k and v.image for v in fm.views) and k in (state or {}).get("cams", {}) for k in "LR")
    layers, weights = [], []
    keys = []
    for v in fm.views:
        if not v.image or not state or v.key not in state["cams"]:
            continue
        if not any(v.key in p["obs"] for p in pins):
            continue                       # never aligned, would only smear
        R, t = solver.camera_matrix(model.YAW[v.key], state["cams"][v.key])
        eye = -R.T @ t
        visible = np.zeros(len(verts), np.float32)
        eye_v = Vector(eye)
        for i in used:
            d = Vector(verts[i]) - eye_v
            length = d.length
            hit = bvh.ray_cast(eye_v, d.normalized(), length - 0.002)
            visible[i] = hit[0] is None
        vis = (visible[tv] * b).sum(1)
        to_eye = eye - pos
        to_eye /= np.linalg.norm(to_eye, axis=1)[:, None]
        cos = np.clip((nrm * to_eye).sum(1), 0, 1)
        p2 = solver.project(pos, R, t, state["F"], model.aspect_of(v.image))
        aspect = model.aspect_of(v.image)
        shift = model.Warp().update(scene, head, pins, state, v.key).offset(head.base) / [aspect, 1]
        p2 = p2 + (shift[tv] * b[..., None]).sum(1)
        curves = eyes.openings(faces.get(v.image.name), pins, v.key, fm.mirrored, aspect)
        p2, doubt = eyes.match_lids(p2, near_eye, vis > 0.5, curves, aspect)
        edge = np.clip(np.minimum(p2, 1 - p2).min(1) / 0.03, 0, 1)
        square = np.clip((cos - 0.2) / 0.8, 0, 1) ** sharpness
        if v.key in "LR":                  # the rim curves away, yet no other photo shows it better
            square = np.maximum(square, on_ear * np.clip((cos - 0.02) / 0.3, 0, 1))
        w = vis * square * edge
        if v.key == "F":
            w *= 1.5
        img = np.zeros((size, size, 3), np.float32)
        wm = np.zeros((size, size), np.float32)
        c, behind, cloth = _sample(v.image, p2, fm.mirrored)
        img[covered] = c
        w = np.where(behind, 0, w)
        w = np.where(doubt, w * (1 - 0.98 * soft), w)
        # under the chin only warm tones (skin, beard) count, so clothing is left out
        warm = np.clip((c[:, 0] - c[:, 2] - 0.04) / 0.08, 0, 1) * np.clip((c[:, 0] - 0.2) / 0.15, 0, 1)
        w = np.where(below_chin, w * warm * ~cloth, w)
        w = w * (1 - on_ear * (1 - np.clip((vis - 0.75) / 0.25, 0, 1)))      # nothing printed on the skin behind it
        grey = (c[:, 0] - c[:, 2] < 0.33 * c[:, 0]) & (c.mean(1) < 0.55)
        w = np.where((on_ear > 0.5) & (((cos < 0.5) & (c.mean(1) < 0.36)) | ((cos < 0.85) & grey)), 0, w)      # hair showing past the rim
        if v.key not in "LR" and side_photos:
            w = w * (1 - 0.99 * on_ear)    # from the front the wall shows through behind the rim
        if v.key != "F" and "F" in [x.key for x in fm.views if x.image]:
            w = np.where(extra, w * 0.02, w)
        wm[covered] = w
        layers.append(img)
        weights.append(wm)
        keys.append(v.key)
    if not layers:
        raise RuntimeError("Place at least one pin in a view before baking")

    # match exposure to the reference view where the two overlap
    ref = keys.index("F") if "F" in keys else 0
    done = {ref}
    for i in sorted(range(len(keys)), key=lambda i: abs(np.degrees(model.YAW[keys[i]]))):
        if i in done:
            continue
        both = np.zeros((size, size), np.float32)
        target = np.zeros((size, size, 3), np.float32)
        total = np.zeros((size, size), np.float32)
        for j in done:
            target += layers[j] * weights[j][..., None]
            total += weights[j]
        both = np.minimum(total, weights[i])
        if both.sum() > 1:
            target /= np.maximum(total, 1e-8)[..., None]
            gain = (target * both[..., None]).sum((0, 1)) / np.maximum((layers[i] * both[..., None]).sum((0, 1)), 1e-8)
            layers[i] *= np.clip(gain, 0.88, 1.14).astype(np.float32)
        done.add(i)

    # two band blend: soft mix for skin tone, winner takes most for detail
    radius = max(size // 128, 2)
    low_sum = np.zeros((size, size, 3), np.float32)
    high_sum = np.zeros((size, size, 3), np.float32)
    low_w = np.zeros((size, size), np.float32)
    high_w = np.zeros((size, size), np.float32)
    for img, w in zip(layers, weights):
        have = (w > 1e-4).astype(np.float32)[..., None]
        low = _box(img * have, radius) / np.maximum(_box(have, radius), 1e-6)
        low_sum += low * w[..., None]
        low_w += w
        sharp = w ** 4
        high_sum += (img - low) * sharp[..., None]
        high_w += sharp
    colour = low_sum / np.maximum(low_w, 1e-8)[..., None] + high_sum / np.maximum(high_w, 1e-12)[..., None]
    colour = np.clip(colour, 0, 1)

    mask = (head.mask[tv] * b).sum(1)
    trust = np.clip(low_w[covered] / 0.08, 0, 1) * np.clip(mask * 2 - 1, 0, 1)
    seen = colour[covered]
    facing = (trust > 0.9) & (nrm[:, 1] < -0.8)      # front of the face: mostly bare skin
    pick = facing if facing.sum() > 100 else trust > 0.5
    if lib:                                # collar and shirt sit below the neck: plain skin from there on
        rest_z = (lib["male"][tv, 2] * b).sum(1)
        aside = np.clip(((np.abs(lib["male"][tv, 0]) * b).sum(1) - 0.045) / 0.02, 0, 1)
        trust = trust * np.clip((rest_z - 1.45 - 0.02 * aside) / 0.025, 0, 1)
    skin = np.median(seen[pick], axis=0) if pick.any() else np.array([0.6, 0.45, 0.38], np.float32)

    # areas no photo saw take their colour from the neighbouring surface
    fill = np.tile(skin.astype(np.float64), (len(verts), 1))
    grain = np.zeros(len(tv), np.float32)
    if lib:
        even = _even(tris, tv, b, seen, trust, 1 - scalp, skin, len(verts))
        seen = np.clip(seen * (even[tv] * b[..., None]).sum(1), 0, 1)
        noise = np.random.default_rng(1).normal(size=(size, size, 1)).astype(np.float32)
        grain = _box(noise, max(size // 2048, 1))[covered][:, 0]
        if fm.scalp == "SHAVED":
            trust = trust * np.clip(1 - 2.5 * scalp, 0, 1)      # no hair left at the border
        else:                              # hair where no photo looks: the colour of the hair that was seen
            hair = (scalp > 0.9) & (trust > 0.6) & (seen.mean(1) < 0.75 * skin.mean())
            if hair.sum() > 500:
                tone = np.median(seen[hair], axis=0)
                fill += (tone - skin) * lib["scalp"][:, None]
        flap = (lib["flap"][tv] * b).sum(1) > 0.5
        good = flap & (trust > 0.6)
        if good.sum() > 200:               # the back of the ear: ear colour, not the hair next to it
            fill[lib["flap"]] = np.median(seen[good], axis=0)
    spread = _spread(tris, tv, b, seen, trust, len(verts), fill)
    if lib:
        spread[lib["flap"]] = 0.35 * spread[lib["flap"]] + 0.65 * fill[lib["flap"]]
    rest_colour = (spread[tv] * b[..., None]).sum(1) * (1 + 0.16 * grain * scalp * (fm.scalp == "PHOTO"))[:, None]
    seen = seen * trust[:, None] + rest_colour * (1 - trust[:, None])
    if lib and fm.scalp == "SHAVED":
        cover = np.clip(scalp * 1.6, 0, 1)[:, None]
        seen = seen * (1 - cover) + skin * [0.89, 0.915, 0.93] * (1 + 0.04 * grain[:, None]) * cover
    keep = np.clip(mask * 2 - 1, 0, 1)[:, None]      # plain skin towards the shoulders
    colour[covered] = seen * keep + skin * (1 - keep)
    colour = np.clip(_fill(colour, covered.astype(np.float32)), 0, 1)

    image = bpy.data.images.get("FaceMatchTexture")
    if image and tuple(image.size) != (size, size):
        bpy.data.images.remove(image)
        image = None
    image = image or bpy.data.images.new("FaceMatchTexture", size, size, alpha=True)
    rgba = np.ones((size, size, 4), np.float32)
    rgba[..., :3] = colour        # row 0 is v = 0, matching Blender
    image.pixels.foreach_set(rgba.ravel())
    image.pack()
    colour = model.eye_colour(fm, eyes.from_photo(scene, head, verts, state))
    _materials(obj, image, skin, head_faces, eye_faces, eyes.materials(colour) if eye_faces.any() else ())
    return image, keys


def _materials(obj, image, skin, head_faces, eye_faces, eye_materials):
    def material(name):
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        mat.use_nodes = True
        return mat, mat.node_tree.nodes.get("Principled BSDF")

    body, bsdf = material("FaceMatchSkin")
    linear = [float(c) ** 2.2 for c in skin]
    bsdf.inputs["Base Color"].default_value = (*linear, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.6
    body.diffuse_color = (*linear, 1.0)

    face, bsdf = material("FaceMatchFace")
    bsdf.inputs["Roughness"].default_value = 0.6
    nodes = face.node_tree.nodes
    tex = nodes.get("FaceMatchImage") or nodes.new("ShaderNodeTexImage")
    tex.name = "FaceMatchImage"
    tex.image = image
    tex.location = (-350, 300)
    face.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    me = obj.data
    me.materials.clear()
    me.materials.append(body)
    me.materials.append(face)
    for m in eye_materials:
        me.materials.append(m)
    index = np.where(eye_faces > 0, eye_faces.astype(np.int32) + 1, head_faces.astype(np.int32))
    me.polygons.foreach_set("material_index", index.astype(np.int32))
    me.update()
