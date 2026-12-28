"""Glue between the Blender scene and the solver."""
import json
import os

import bpy
import numpy as np
from mathutils import Matrix

from . import solver

KEY = "FaceMatch"
HAND = 2.5             # how much more a hand-placed dot counts than the solver's default
VIEWS = [
    # key, label, yaw in degrees, filename hints
    ("F", "Front", 0, ("front", "f")),
    ("45L", "45° Left", 45, ("45l", "l45", "left45")),
    ("45R", "45° Right", -45, ("45r", "r45", "right45")),
    ("L", "Left side", 90, ("l", "left")),
    ("R", "Right side", -90, ("r", "right")),
]
LABEL = {k: label for k, label, _, _ in VIEWS}
YAW = {k: np.radians(y) for k, _, y, _ in VIEWS}
OPPOSITE = {"F": "F", "45L": "45R", "45R": "45L", "L": "R", "R": "L"}

DATA = os.path.join(os.path.dirname(__file__), "data")
_cache = {}


def library():
    """Bundled heads, overlay edges and anchors."""
    if not _cache:
        with np.load(os.path.join(DATA, "heads.npz")) as f:
            _cache.update({k: f[k] for k in f.files})
        with open(os.path.join(DATA, "anchors.json")) as f:
            _cache["anchors"] = json.load(f)
    return _cache


def is_library_mesh(me):
    lib = library()
    if len(me.vertices) != len(lib["male"]) or len(me.polygons) != len(lib["tris"]):
        return False
    return tuple(sorted(me.polygons[0].vertices)) == tuple(sorted(lib["tris"][0].tolist()))


def add_head(context, kind):
    lib = library()
    me = bpy.data.meshes.new(f"Head_{kind}")
    me.from_pydata(lib[kind].tolist(), [], lib["tris"].tolist())
    me.shade_smooth()
    obj = bpy.data.objects.new(f"Head_{kind}", me)
    context.scene.collection.objects.link(obj)
    return obj


class Head:
    """World-space copy of the undeformed target mesh plus the head mask."""

    @np.errstate(all="ignore")
    def __init__(self, obj):
        self.obj = obj
        me = obj.data
        src = me.shape_keys.reference_key.data if me.shape_keys else me.vertices
        co = np.empty(len(src) * 3, np.float32)
        src.foreach_get("co", co)
        self.local = co.reshape(-1, 3).astype(np.float64)
        m = np.array(obj.matrix_world)
        self.base = self.local @ m[:3, :3].T + m[:3, 3]
        self.known = is_library_mesh(me)
        self.detail = library()["detail"].astype(np.float64) if self.known else np.zeros(len(self.base))

        lo, hi = self.base.min(0), self.base.max(0)
        height = hi[2] - lo[2]
        cx = (lo[0] + hi[0]) / 2
        if height > 0.8:  # full body
            fade = np.clip((self.base[:, 2] - (hi[2] - 0.180 * height)) / (0.030 * height), 0, 1)
            side = np.clip((0.085 * height - np.abs(self.base[:, 0] - cx)) / (0.015 * height), 0, 1)
            self.mask = fade * side
        else:             # head only
            self.mask = np.ones(len(self.base))
        solid = self.base[self.mask > 0.99]
        self.centre = np.array([cx, (solid[:, 1].min() + solid[:, 1].max()) / 2, hi[2] - 0.12])
        self._find_eyes()

    def _find_eyes(self):
        """Eyeballs and the lids lying on them; see _eyes()."""
        self.eyes = []
        self.special = np.full(len(self.base), -1)      # row in the result of _eyes(), or -1
        if not self.known:
            return
        part = library()["eye"]
        count = 0
        for side, letter in ((1, "L"), (-1, "R")):
            corners = [library()["anchors"][n + letter]["vertex"] for n in ("eyeOut", "eyeIn", "eyeTop", "eyeBottom")]
            mine = (self.base[:, 0] - self.centre[0]) * side > 0
            ball = self.base[(part == 1) & mine]
            radius = np.ptp(ball[:, 0]) / 2
            middle = (ball.min(0) + ball.max(0)) / 2
            # the iris is a flat disc cut from the sphere, 6.25 mm wide on a 14.5 mm ball
            middle[1] = ball[:, 1].min() + radius * 0.90
            far = np.linalg.norm(self.base - middle, axis=1)
            t = np.clip((far / radius - 1.10) / 0.35, 0, 1)
            hug = np.where((part == 0) & mine, 1 - t * t * (3 - 2 * t), 0)
            hug[corners] = np.maximum(hug[corners], 1e-3)
            ids = np.concatenate([np.flatnonzero((part > 0) & mine), np.flatnonzero(hug > 0)])
            self.special[ids] = count + np.arange(len(ids))
            count += len(ids)
            solid = int(((part > 0) & mine).sum())
            rim = self.special[corners] - self.special[ids[0]] - solid
            self.eyes.append((ids, solid, middle, far[ids[solid:]], hug[ids[solid:]], rim))

    def _eyes(self, state, ctrl, weights):
        """Fitted positions of the eyes and lids.

        An eyeball is never stretched or turned: it keeps looking straight ahead and only moves with
        its lids. The lids are then laid on it, so that there is no gap and nothing pokes through.
        """
        log_scale = np.asarray(state["scale"])
        size = float(np.exp(log_scale.mean()))
        out = []
        for ids, solid, middle, far, hug, rim in self.eyes:
            lids = ids[solid:]
            rest = self.base[lids]
            v = solver.deform(np.column_stack([rest, self.detail[lids]]), self.mask[lids], self.centre,
                              log_scale, ctrl, weights)
            w = hug * (rest[:, 1] < middle[1])           # the part in front holds the ball
            c = (w @ v - size * (w @ (rest - middle))) / w.sum()
            a, b = v[rim], rest[rim] - middle            # corners set the sideways place, lids the height
            c[0] = (a[:2, 0] - size * b[:2, 0]).mean()
            c[2] = (a[2:, 2] - size * b[2:, 2]).mean()
            for _ in range(8):                           # depth: where the lids touch the sphere
                d = v - c
                r = np.linalg.norm(d, axis=1)
                slope = -d[:, 1] / r
                c[1] -= (w * slope) @ (r - far * size) / ((w * slope) @ slope)
            d = v - c
            u = d * [0.3, 1, 0.3]                        # mostly in depth: the dots stay on the photo
            u /= np.linalg.norm(u, axis=1)[:, None]
            along = (d * u).sum(1)
            reach = np.sqrt(np.maximum(along ** 2 - (d * d).sum(1) + (far * size) ** 2, 0)) - along
            v = v + u * (hug * reach)[:, None]
            out += [c + (self.base[ids[:solid]] - middle) * size, v]
        return np.concatenate(out)

    def point(self, pin):
        return np.asarray(pin["bary"]) @ self.base[pin["tri"]]

    def control(self, pins):
        """(n, 4): pin positions and detail factors, as the solver wants them."""
        return np.array([[*self.point(p), np.asarray(p["bary"]) @ self.detail[p["tri"]]]
                         for p in pins]).reshape(-1, 4)

    def mask_at(self, pin):
        return float(np.asarray(pin["bary"]) @ self.mask[pin["tri"]])

    def deformed(self, pins, state, subset=None, basis=None):
        """Vertices in world space with the fit applied."""
        base, mask, detail = self.base, self.mask, self.detail
        if subset is not None:
            base, mask, detail = base[subset], mask[subset], detail[subset]
        if not state or state.get("kernel") != solver.KERNEL:
            return base
        ctrl, weights = np.asarray(state["ctrl"]).reshape(-1, 4), np.asarray(state["weights"]).reshape(-1, 3)
        out = solver.deform(np.column_stack([base, detail]), mask, self.centre, np.asarray(state["scale"]),
                            ctrl, weights, basis)
        if self.eyes:
            row = self.special if subset is None else self.special[subset]
            if (row >= 0).any():
                out[row >= 0] = self._eyes(state, ctrl, weights)[row[row >= 0]]
        return out


# ---------------------------------------------------------------- pins
# pin = {"name"?, "tri", "bary", "obs": {view: [u, v]}, "auto": {view: weight}}
# "auto" marks positions set by Auto Align; dragging a pin by hand removes the mark.

def load(scene):
    pins = json.loads(scene.facematch.pins_json or "[]")
    state = json.loads(scene.facematch.state_json or "null")
    return pins, state


def save(scene, pins, state):
    scene.facematch.pins_json = json.dumps(pins)
    scene.facematch.state_json = json.dumps(state)


def with_anchors(pins, head):
    """Add the predefined anchors that are not in the list yet."""
    if head.known:
        have = {p.get("name") for p in pins}
        for p in pins:                     # unplaced dots follow changes made in newer versions
            if not p["obs"] and p.get("name") in library()["anchors"]:
                p["tri"] = [library()["anchors"][p["name"]]["vertex"]] * 3
        for name, a in library()["anchors"].items():
            if name not in have:
                pins.append({"name": name, "tri": [a["vertex"]] * 3, "bary": [1.0, 0.0, 0.0], "obs": {}, "auto": {}})
    return pins


def view_of(scene, key):
    return next((v for v in scene.facematch.views if v.key == key), None)


def aspect_of(image):
    w, h = image.size
    return w / h if h else 0.75


def pixels(image, mirrored):
    """(height, width, 3), top row first, as shown in the viewport."""
    w, h = image.size
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[::-1, :, :3]
    return px[:, ::-1] if mirrored else px


_auto = [False]        # True while the add-on itself sets the eye colour


def eye_colour(fm, found):
    """The colour to paint: the user's pick if there is one, else what the photo shows."""
    if found is not None and not fm.eye_picked:
        _auto[0] = True
        fm.eye_color = [float(c) for c in found]
        _auto[0] = False
    return tuple(fm.eye_color)


def fit(scene, head, pins, state, iterations=40):
    """Solve only; nothing in the scene changes."""
    placed = [p for p in pins if p["obs"]]
    views = []
    for v in scene.facematch.views:
        if not v.image:
            continue
        ids = [i for i, p in enumerate(placed) if v.key in p["obs"]]
        views.append({
            "key": v.key, "yaw": YAW[v.key], "aspect": aspect_of(v.image), "pins": ids,
            "uv": np.array([placed[i]["obs"][v.key] for i in ids]).reshape(-1, 2),
            "weight": np.array([placed[i].get("auto", {}).get(v.key, HAND) for i in ids]),
        })
    P = head.control(placed)
    mask = np.array([head.mask_at(p) for p in placed])
    return solver.solve(P, mask, views, head.centre, state, iterations)


def refit(scene, head=None, fresh=False):
    """Solve from the saved pins, then update the mesh and the cameras."""
    head = head or Head(scene.facematch.target)
    pins, state = load(scene)
    state = fit(scene, head, pins, None if fresh else state)
    save(scene, pins, state)
    scene.facematch.error = state["error"] * 100
    apply_shape(head, pins, state)
    update_cameras(scene, state)
    return state


def up_to_date(scene, head):
    """Re-solve scenes whose stored shape was made by an older version."""
    _, state = load(scene)
    if state and state.get("kernel") != solver.KERNEL:
        refit(scene, head, fresh=True)


@np.errstate(all="ignore")
def apply_shape(head, pins, state):
    obj = head.obj
    me = obj.data
    if not me.shape_keys:
        obj.shape_key_add(name="Basis", from_mix=False)
    key = me.shape_keys.key_blocks.get(KEY) or obj.shape_key_add(name=KEY, from_mix=False)
    key.value = 1.0
    world = head.deformed(pins, state)
    inv = np.array(obj.matrix_world.inverted())
    local = head.local + (world - head.base) @ inv[:3, :3].T
    key.data.foreach_set("co", local.astype(np.float32).ravel())
    obj.active_shape_key_index = 0
    me.update()


# ---------------------------------------------------------------- views

def update_cameras(scene, state):
    for v in scene.facematch.views:
        cam = v.camera
        if not cam or not state or v.key not in state["cams"]:
            continue
        R, t = solver.camera_matrix(YAW[v.key], state["cams"][v.key])
        m = Matrix((R.T @ np.diag([1.0, -1.0, -1.0])).tolist()).to_4x4()
        m.translation = (-R.T @ t).tolist()
        cam.matrix_world = m
        cam.data.lens = state["F"] * cam.data.sensor_height


def ensure_cameras(scene):
    fm = scene.facematch
    for v in fm.views:
        if not v.image:
            continue
        cam = v.camera
        if not cam or cam.name not in scene.objects:
            cam = bpy.data.objects.new(f"FM_{v.key}", bpy.data.cameras.new(f"FM_{v.key}"))
            scene.collection.objects.link(cam)
            v.camera = cam
        d = cam.data
        d.sensor_fit, d.sensor_height, d.clip_start = "VERTICAL", 36.0, 0.01
        d.display_size = 0.03              # keep the camera wireframes out of the way
        d.show_background_images = True
        d.background_images.clear()
        bg = d.background_images.new()
        bg.image = v.image
        bg.alpha = 1.0
        bg.display_depth = "BACK"          # the wireframe is drawn over the photo
        bg.frame_method = "FIT"
        bg.use_flip_x = fm.mirrored


def mirror_everything(scene):
    """The photos turned out to be mirrored (or not): swap sides, keep the work done."""
    fm = scene.facematch
    images = {v.key: v.image for v in fm.views}
    for v in fm.views:
        v.image = images[OPPOSITE[v.key]]
    pins, _ = load(scene)
    names = library()["anchors"]
    out = []
    for p in pins:
        name = p.get("name")
        if not name:
            continue                       # a free pin has no known twin on the other side
        twin = name[:-1] + {"L": "R", "R": "L"}.get(name[-1], name[-1])
        twin = twin if twin in names else name
        out.append({"name": twin, "tri": [names[twin]["vertex"]] * 3, "bary": [1.0, 0.0, 0.0],
                    "obs": {OPPOSITE[k]: [1 - u, w] for k, (u, w) in p["obs"].items()},
                    "auto": {OPPOSITE[k]: w for k, w in p.get("auto", {}).items()}})
    save(scene, out, None)
    if fm.target and any(v.camera for v in fm.views):
        ensure_cameras(scene)
        refit(scene)


def head_box(scene, head, key):
    """Head outline in photo coordinates: (u0, v0, u1, v1)."""
    pins, state = load(scene)
    v = view_of(scene, key)
    if not state or key not in state["cams"]:
        return 0.0, 0.0, 1.0, 1.0
    X = head.deformed(pins, state, np.flatnonzero(head.mask > 0.9))
    R, t = solver.camera_matrix(YAW[key], state["cams"][key])
    uv = solver.project(X, R, t, state["F"], aspect_of(v.image))
    return (*uv.min(0), *uv.max(0))


def activate_view(context, key):
    scene = context.scene
    v = view_of(scene, key)
    if not v or not v.camera or not v.image:
        return False
    scene.facematch.active = key
    scene.camera = v.camera
    scene.render.resolution_x, scene.render.resolution_y = v.image.size
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    return True
