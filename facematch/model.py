"""Glue between the Blender scene and the solver."""
import json
import os

import bpy
import numpy as np
from mathutils import Matrix

from . import solver

KEY = "FaceMatch"
HAND = 2.5             # how much more a hand-placed dot counts than the solver's default
FRONT = 1.6            # the front photo counts this much more: it decides width and height
LEVEL = 0.4            # and dots placed in it count this much less up and down in the other photos
WARP_RADIUS = 0.045    # m, reach of the correction that makes each photo match its own dots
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


def view_yaw(view):
    if view.key in ("45L", "45R"):
        return np.copysign(np.radians(view.angle_degrees), YAW[view.key])
    return YAW[view.key]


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
        # (n, 2): how much each vertex takes part in small changes, and in those of the whole skull
        self.detail = np.zeros((len(self.base), 2))
        if self.known:
            # Preserve the ear folds by spreading rim edits over the surrounding tissue.
            detail = library()["detail"] * (1 - library()["ear"])
            self.detail = np.stack([detail, library()["skull"]], 1).astype(np.float64)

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
        """(n, 5): pin positions, detail and skull factors, as the solver wants them."""
        return np.array([[*self.point(p), *(np.asarray(p["bary"]) @ self.detail[p["tri"]])]
                         for p in pins]).reshape(-1, 5)

    def mask_at(self, pin):
        return float(np.asarray(pin["bary"]) @ self.mask[pin["tri"]])

    def deformed(self, pins, state, subset=None, basis=None):
        """Vertices in world space with the fit applied."""
        base, mask, detail = self.base, self.mask, self.detail
        if subset is not None:
            base, mask, detail = base[subset], mask[subset], detail[subset]
        if not state or state.get("kernel") != solver.KERNEL:
            return base
        ctrl, weights = np.asarray(state["ctrl"]).reshape(-1, 5), np.asarray(state["weights"]).reshape(-1, 3)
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


def shown_in(pin, key):
    """Whether this dot belongs in photo `key`. Pins added by hand belong everywhere."""
    return key in library()["anchors"].get(pin.get("name"), {}).get("views", YAW)


def is_shared(pin):
    """A dot on the middle of the neck that counts as one point: the last photo it was dragged in decides."""
    return bool(library()["anchors"].get(pin.get("name"), {}).get("shared"))


# Up to 0.5.0 a dot was shared by all photos. Where a view now has a dot of its own, it takes over the place.
MOVED = {"chin": "chinFront", "earTop": "earOutTop", "earBack": "earOutUp", "earLowBack": "earOutMid",
         "earBottom": "earOutLow"}


def with_anchors(pins, head):
    """Add the predefined anchors that are not in the list yet, and take dots out of photos they do not belong in."""
    if head.known:
        names = library()["anchors"]
        by_name = {p["name"]: p for p in pins if p.get("name")}
        for p in list(pins):
            name = p.get("name")
            if not name:
                continue
            for key in [k for k in p["obs"] if not shown_in(p, k)]:
                at, weight = p["obs"].pop(key), p.get("auto", {}).pop(key, None)
                twin = MOVED.get(name) or MOVED.get(name[:-1], "") + name[-1]
                if key == "F" and twin in names and twin not in by_name:
                    by_name[twin] = {"name": twin, "tri": [names[twin]["vertex"]] * 3, "bary": [1.0, 0.0, 0.0],
                                     "obs": {"F": at}, "auto": {} if weight is None else {"F": weight}}
                    pins.append(by_name[twin])
        pins[:] = [p for p in pins if not p.get("name") or p["name"] in names]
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


def find_photos(scene):
    """Point photos at their files again after the .blend or the folder was moved.
    Returns the names of those that cannot be found."""
    missing = []
    here = os.path.dirname(bpy.data.filepath)
    for v in scene.facematch.views:
        image = v.image
        if not image or image.packed_file or image.source != "FILE":
            continue
        path = os.path.normpath(bpy.path.abspath(image.filepath, library=image.library))
        if os.path.isfile(path):
            continue
        parts = path.split(os.sep)
        tails = [os.path.join(*parts[-n:]) for n in range(min(len(parts) - 1, 4), 0, -1)]
        folders = [here, os.path.dirname(here), os.path.dirname(os.path.dirname(here))] if here else []
        hit = next((os.path.join(f, t) for t in tails for f in folders if os.path.isfile(os.path.join(f, t))), None)
        if hit:
            image.filepath = bpy.path.relpath(hit) if image.filepath.startswith("//") else hit
            image.reload()
        else:
            missing.append(image.name)
    return missing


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


def contour_pins(scene, head, pins):
    """Points on the outline of the face, read from the side photos. They have no dots, and give way
    to dots placed by hand nearby."""
    out = []
    for c in json.loads(scene.facematch.contour_json or "[]"):
        at = head.point(c)
        obs = {}
        for key, uv in c["obs"].items():
            near = any(key in p["obs"] and key not in p.get("auto", {})
                       and np.linalg.norm(head.point(p) - at) < 0.015 for p in pins)
            if not near:
                obs[key] = uv
        if obs:
            out.append({**c, "obs": obs})
    return out


def fit(scene, head, pins, state, iterations=40, local=False):
    """Solve only; nothing in the scene changes."""
    placed = [p for p in pins if p["obs"]] + contour_pins(scene, head, pins)
    ridge = np.zeros((len(placed), 3))
    if head.known:
        for i, p in enumerate(placed):
            ridge[i] = library()["anchors"].get(p.get("name"), {}).get("slide", (0, 0, 0))
    views = []
    for v in scene.facematch.views:
        if not v.image:
            continue
        ids = [i for i, p in enumerate(placed) if v.key in p["obs"]]
        views.append({
            "key": v.key, "yaw": view_yaw(v), "aspect": aspect_of(v.image), "pins": ids,
            "pitch": np.radians(v.pitch_degrees), "roll": np.radians(v.roll_degrees),
            "framing": (v.fit_scale, v.fit_horizontal, v.fit_vertical),
            "uv": np.array([placed[i]["obs"][v.key] for i in ids]).reshape(-1, 2),
            "weight": np.array([placed[i].get("auto", {}).get(v.key, HAND * (FRONT if v.key == "F" else 1)) for i in ids]),
            "level": np.array([LEVEL if v.key != "F" and "F" in placed[i]["obs"] and "F" not in placed[i].get("auto", {})
                               else 1.0 for i in ids]),
            "ridge": ridge[ids],
        })
    where = {p.get("name"): i for i, p in enumerate(placed)}
    pairs = [(i, where[n[:-1] + "R"]) for n, i in where.items() if n and n[-1] == "L" and n[:-1] + "R" in where]
    middle = [i for i, p in enumerate(placed) if is_shared(p)]
    P = head.control(placed)
    mask = np.array([head.mask_at(p) for p in placed])
    return solver.solve(P, mask, views, head.centre, state, iterations, pairs, middle, local=local)


class Warp:
    """Small shift that lays the head exactly on the dots of one photo.

    All photos share one 3D head, but no two photos of a person agree to the pixel. What the fit cannot
    explain is closed here, for this photo only: it moves the wireframe and the place the texture is read
    from, never the shape, so work done in one photo does not disturb the others.
    """
    LIMIT = 0.01           # of the photo height, about 6 mm: a larger miss stays visible

    def __init__(self):
        self.at = self.where = self.basis = None

    @staticmethod
    def kernel(a, b):
        r = np.linalg.norm(a[:, None] - b[None], axis=2) / WARP_RADIUS
        return (np.clip(1 - r, 0, None) ** 4 * (4 * r + 1)).astype(np.float32)

    @np.errstate(all="ignore")
    def update(self, scene, head, pins, state, key):
        """Take over the current misses. Returns self."""
        self.coef = None
        v = view_of(scene, key)
        placed = [p for p in pins if key in p["obs"]]
        placed += [c for c in contour_pins(scene, head, pins) if key in c["obs"]]
        if not placed or not v or not v.image or key not in (state or {}).get("cams", {}):
            return self
        a = aspect_of(v.image)
        self.R, self.t = solver.camera_matrix(YAW[key], state["cams"][key])
        self.F, self.aspect = state["F"], a
        ids = np.array([p["tri"] for p in placed])
        bary = np.array([p["bary"] for p in placed])[:, :, None]
        now = (head.deformed(pins, state, ids.ravel()).reshape(-1, 3, 3) * bary).sum(1)
        miss = (np.array([p["obs"][key] for p in placed]) - solver.project(now, self.R, self.t, self.F, a)) * [a, 1]
        names = library()["anchors"]
        slide = [names.get(p.get("name"), {}).get("slide", (0, 0, 0)) for p in placed]
        miss = np.einsum("nij,nj->ni", solver.slack(self.R, slide), miss)
        far = np.linalg.norm(miss, axis=1)
        miss *= np.minimum(1, self.LIMIT / np.maximum(far, 1e-9))[:, None]
        self.at = (head.base[ids] * bary).sum(1)
        trust = np.array([p.get("auto", {}).get(key, 0) for p in placed])
        loose = np.where(trust > 0, 0.4 / np.maximum(trust, 0.1) ** 2, 0.05)     # found by the computer: less exact
        self.coef = np.linalg.solve(self.kernel(self.at, self.at) + np.diag(loose), miss)
        return self

    @np.errstate(all="ignore")             # Apple's matrix library raises false alarms
    def offset(self, rest, keep=False):
        """(n, 2) shift in units of the photo height for points given on the undeformed head."""
        if self.coef is None:
            return np.zeros((len(rest), 2))
        if not keep:
            return self.kernel(rest, self.at) @ self.coef
        if self.where is None or not np.array_equal(self.where, self.at):       # same points every time
            self.basis, self.where = self.kernel(rest, self.at), self.at
        return self.basis @ self.coef

    @np.errstate(all="ignore")             # Apple's matrix library raises false alarms
    def move(self, points, rest, keep=False):
        """World positions that a camera sees at the shifted place."""
        if self.coef is None:
            return points
        z = points @ self.R[2] + self.t[2]
        return points + (self.offset(rest, keep) * (z / self.F)[:, None]) @ self.R[:2]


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
    pins, state = load(scene)
    if state and state.get("kernel") != solver.KERNEL:
        save(scene, with_anchors(pins, head), state)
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
    framing = {v.key: (v.angle_degrees, v.pitch_degrees, -v.roll_degrees, v.fit_scale,
                       -v.fit_horizontal, v.fit_vertical) for v in fm.views}
    for v in fm.views:
        v.image = images[OPPOSITE[v.key]]
        # Set the complete mirrored framing before the single refit below.
        for field, value in zip(("angle_degrees", "pitch_degrees", "roll_degrees", "fit_scale",
                                 "fit_horizontal", "fit_vertical"), framing[OPPOSITE[v.key]]):
            v[field] = value
    pins, _ = load(scene)
    if fm.target:
        with_anchors(pins, Head(fm.target))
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
    contour = json.loads(fm.contour_json or "[]")
    male = library()["male"]
    for c in contour:
        c["tri"] = [int(np.argmin(np.linalg.norm(male - male[c["tri"][0]] * [-1, 1, 1], axis=1)))] * 3
        c["obs"] = {OPPOSITE[k]: [1 - u, w] for k, (u, w) in c["obs"].items()}
        c["auto"] = {OPPOSITE[k]: w for k, w in c.get("auto", {}).items()}
    fm.contour_json = json.dumps(contour)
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
