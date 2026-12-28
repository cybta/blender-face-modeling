"""Eyes with their own texture: an iris in the subject's colour, a white, and a clear cornea."""
import bpy
import numpy as np

from . import model, solver

IMAGE = "FaceMatchEye"
IRIS = 5.9            # mm
PUPIL = 2.2
RIM = 6.25            # mm, the vertex ring where the flat iris meets the ball
RIM_UV, SIDE_UV, BACK_UV = 0.26, 0.42, 0.49
BALL = 14.6
DEFAULT = (0.30, 0.19, 0.12)


def parts(head):
    """Per vertex: 0 no eye, 1 eyeball, 2 cornea shell."""
    return model.library()["eye"] if head.known else np.zeros(len(head.base), np.uint8)


def write_uv(head, layer):
    """Lay both eyes over the same round texture, seen from the front."""
    me = head.obj.data
    part = parts(head)
    where = np.zeros((len(part), 2))
    for side in (1, -1):
        ids = np.flatnonzero((part > 0) & ((head.base[:, 0] - head.centre[0]) * side > 0))
        if not len(ids):
            continue
        p = head.base[ids]
        p = p * (2 * BALL / np.ptp(p[:, 0]))          # to mm, whatever the size of the object
        middle = (p.min(0) + p.max(0)) / 2
        flat = p[:, [0, 2]] - middle[[0, 2]]
        d = np.linalg.norm(flat, axis=1)
        behind = p[:, 1] > middle[1]
        r = np.interp(d, [0, RIM, BALL], [0, RIM_UV, SIDE_UV])
        r[behind] = np.interp(d[behind], [0, BALL], [BACK_UV, SIDE_UV])
        # mirrored for the right eye, so that "outwards" is the same way in the texture
        where[ids] = 0.5 + flat / np.maximum(d, 1e-6)[:, None] * r[:, None] * [side, 1]
    loop = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loop)
    uv = np.empty(len(loop) * 2, np.float32)
    layer.uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    mine = part[loop] > 0
    uv[mine] = where[loop[mine]]
    layer.uv.foreach_set("vector", uv.ravel())


def _outline(corner_a, upper, corner_b, lower):
    """Closed eyelid curve through the corners and the points between them."""
    axis = corner_b - corner_a
    length = np.linalg.norm(axis)
    along = axis / length
    normal = np.array([-along[1], along[0]])
    s = np.linspace(0, 1, 60)

    def arc(points):
        q = np.array(points) - corner_a
        t = np.concatenate([[0], q @ along / length, [1]])
        h = np.concatenate([[0], q @ normal, [0]])
        curve = np.polyval(np.polyfit(t, h, len(t) - 1), s)
        return corner_a + s[:, None] * axis + curve[:, None] * normal

    return np.concatenate([arc(upper), arc(lower)[::-1]])


def openings(face, pins, key, mirrored, aspect):
    """{side: eyelid curve in the photo}, in units of photo height, for the eyes seen well."""
    out = {}
    near = {"F": "LR", "45L": "L", "45R": "R"}.get(key, "")
    for name, side in (("leftEye", "L" if mirrored else "R"), ("rightEye", "R" if mirrored else "L")):
        if side not in near:
            continue
        if face and len(face.get(name, [])) == 6:
            q = np.array(face[name])
            q[:, 0] = 1 - q[:, 0] if mirrored else q[:, 0]
            q = q * [aspect, 1]
            out[side] = _outline(q[0], q[1:3], q[3], q[5:3:-1])
        else:                              # no detector: go by the four dots
            d = {p.get("name"): np.array(p["obs"][key]) * [aspect, 1] for p in pins if key in p["obs"]}
            if all(n + side in d for n in ("eyeOut", "eyeTop", "eyeIn", "eyeBottom")):
                out[side] = _outline(d["eyeOut" + side], [d["eyeTop" + side]], d["eyeIn" + side], [d["eyeBottom" + side]])
    return out


def match_lids(uv, near_eye, seen, curves, aspect):
    """Shift photo positions so that the eyelid edge of the photo meets that of the mesh.

    uv       : (n, 2) where each skin texel falls in the photo
    near_eye : {side: mask of texels close to that eye}
    seen     : (n,) texel is visible in this photo
    Returns the new positions and a mask of texels to distrust: beside an eye this photo shows badly.
    """
    uv = uv.copy()
    doubt = np.zeros(len(uv), bool)
    outer = 2.1                            # the shift fades out at twice the size of the eye
    bins = 40
    for side, mask in near_eye.items():
        if side not in curves:
            doubt |= mask
            continue
        curve = curves[side]
        middle = (curve.min(0) + curve.max(0)) / 2
        c = curve - middle
        ca, cr = np.arctan2(c[:, 1], c[:, 0]), np.hypot(*c.T)
        order = np.argsort(ca)
        ids = np.flatnonzero(mask)
        d = uv[ids] * [aspect, 1] - middle
        angle, r = np.arctan2(d[:, 1], d[:, 0]), np.hypot(*d.T)
        rim = np.interp(angle, ca[order], cr[order], period=2 * np.pi)
        rho = r / rim                      # 1 on the photo's eyelid edge
        good = seen[ids]
        which = ((angle + np.pi) / (2 * np.pi) * bins).astype(int) % bins
        edge = np.array([np.percentile(rho[good & (which == b)], 1) if (good & (which == b)).sum() > 20 else np.nan
                         for b in range(bins)])
        have = np.flatnonzero(~np.isnan(edge))
        if len(have) < bins // 2:
            doubt |= mask
            continue
        edge = np.interp(np.arange(bins), have, edge[have], period=bins)
        edge = np.clip((np.roll(edge, 1) + 2 * edge + np.roll(edge, -1)) / 4, 0.4, 1.7)
        mesh = np.interp((angle + np.pi) / (2 * np.pi) * bins - 0.5, np.arange(bins), edge, period=bins)
        start = 1.05 + 0.13 * np.clip(np.sin(angle) * 2, 0, 1)   # just outside the opening; the wet lower rim mirrors the iris
        new = np.where(rho < outer, start + np.maximum(rho - mesh, 0) * (outer - start) / (outer - mesh), rho)
        uv[ids] = (middle + d * (new / np.maximum(rho, 1e-6))[:, None]) / [aspect, 1]
    return uv, doubt


# ---------------------------------------------------------------- colour

def from_photo(scene, head, verts, state):
    """Iris colour in the front photo of the scene, or None."""
    view = model.view_of(scene, "F")
    if not state or "F" not in state["cams"] or not view or not view.image:
        return None
    return iris_colour(head, verts, state, view, model.pixels(view.image, scene.facematch.mirrored))


def iris_colour(head, verts, state, view, px):
    """Median iris colour (sRGB, 0..1) in the front photo, or None. `px` is top row first."""
    part = parts(head)
    if not part.any():
        return None
    h, w = px.shape[:2]
    R, t = solver.camera_matrix(model.YAW[view.key], state["cams"][view.key])
    found = []
    for side in (1, -1):
        ids = np.flatnonzero((part == 1) & ((head.base[:, 0] - head.centre[0]) * side > 0))
        front = ids[np.argsort(head.base[ids, 1])[:60]]
        at = verts[front].mean(0)
        depth = (R @ at + t)[2]
        radius = IRIS / 1000 * state["F"] * h / depth
        centre = solver.project(at[None], R, t, state["F"], w / h)[0] * [w, h]
        reach = int(radius * 2.2)
        x0, y0 = int(centre[0]) - reach, int(centre[1]) - reach
        if x0 < 0 or y0 < 0 or x0 + 2 * reach > w or y0 + 2 * reach > h or radius < 6:
            continue
        crop = px[y0:y0 + 2 * reach, x0:x0 + 2 * reach]
        light = crop.mean(2)
        yy, xx = np.mgrid[0:2 * reach, 0:2 * reach]
        # the gaze rarely matches the mesh: slide a disc to the darkest place nearby
        best = None
        for dx in np.linspace(-0.9, 0.9, 13) * radius:
            for dy in np.linspace(-0.5, 0.5, 7) * radius:
                d = np.hypot(xx - reach - dx, yy - reach - dy) / radius
                score = light[d < 0.8].mean() + 0.03 * np.hypot(dx, dy) / radius
                if best is None or score < best[0]:
                    best = (score, dx, dy)
        dx, dy = xx - reach - best[1], yy - reach - best[2]
        d = np.hypot(dx, dy) / radius
        ring = crop[(d > 0.45) & (d < 0.85) & (dy > -0.25 * radius)]      # below the lashes
        level = ring.mean(1)
        lo, hi = np.percentile(level, [25, 80])                           # no pupil, no reflections
        found.append(ring[(level >= lo) & (level <= hi)])
    return np.median(np.concatenate(found), axis=0) if found else None


# ---------------------------------------------------------------- texture

def paint(colour, size=1024):
    """The eye as an sRGB image, row 0 at the bottom."""
    rng = np.random.default_rng(7)
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size - 0.5
    ruv = np.hypot(x, y)
    angle = np.arctan2(y, x)
    d = np.interp(ruv, [0, RIM_UV, SIDE_UV], [0, RIM, BALL])      # mm from the axis
    mx, my = d * np.cos(angle), d * np.sin(angle)                 # +x is towards the temple

    def step(a, b, v):
        s = np.clip((v - a) / (b - a), 0, 1)
        return s * s * (3 - 2 * s)

    def fibres(count, strength, bend):
        out = 0
        for _ in range(count):
            out = out + np.cos(angle * rng.integers(18, 120) + rng.uniform(0, 6.28) + bend * d * rng.normal())
        return strength * out / np.sqrt(count)

    base = np.clip(np.asarray(colour, float), 0.02, 0.98)
    q = d / IRIS
    texture = 1 + fibres(26, 0.16, 0.5) + fibres(14, 0.07, 1.6)
    ring = np.exp(-((q - 0.52 - 0.02 * np.cos(9 * angle)) / 0.07) ** 2)       # collarette
    shade = texture * (0.90 + 0.18 * ring) * (1 - 0.62 * step(0.80, 1.02, q))
    iris = np.clip(base * shade[..., None], 0, 1)
    warm = np.clip(base * [1.06, 1.03, 0.97], 0, 1)
    iris = iris + (warm - base) * (step(0.75, 0.38, q) * 0.7)[..., None]

    white = np.array([0.67, 0.635, 0.61]) * np.ones((size, size, 1))
    pink = np.array([0.62, 0.45, 0.41])
    white = white + (pink - white) * (0.55 * step(6.5, 12.5, np.abs(mx)))[..., None]
    veins = np.zeros((size, size))
    for _ in range(26):                    # faint threads from the corners inwards
        side = rng.choice([-1, 1])
        y0, slope, phase = rng.uniform(-5, 5), rng.normal(0, 0.25), rng.uniform(0, 6.28)
        path = y0 + slope * (np.abs(mx) - 9) + 0.35 * np.sin(1.3 * mx + phase) + 0.15 * np.sin(3.7 * mx + 2 * phase)
        veins += np.exp(-((my - path) / 0.07) ** 2) * (mx * side > 0) * step(7.2, 11, np.abs(mx)) * rng.uniform(0.3, 1)
    white = white + ([0.62, 0.30, 0.27] - white) * (0.35 * np.clip(veins, 0, 1))[..., None]

    edge = step(IRIS - 0.45, IRIS + 0.35, d)[..., None]           # soft rim, as in life
    eye = iris * (1 - edge) + white * edge
    eye = eye * (0.03 + 0.97 * step(PUPIL - 0.15, PUPIL + 0.2, d))[..., None]
    lid = 1 - 0.55 * step(0.0, 5.0, my) - 0.22 * step(3.0, 6.5, -my)       # shadow of the lids
    corner = 1 - 0.30 * step(6.5, 12.5, np.abs(mx))
    return np.clip(eye * (lid * corner)[..., None], 0, 1).astype(np.float32)


def update_image(colour):
    size = 1024
    image = bpy.data.images.get(IMAGE) or bpy.data.images.new(IMAGE, size, size, alpha=False)
    if tuple(image.size) != (size, size):          # an edited version of another size was loaded
        image.scale(size, size)
    rgba = np.ones((size, size, 4), np.float32)
    rgba[..., :3] = paint(colour, size)
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    image.pack()
    return image


# ---------------------------------------------------------------- materials

def materials(colour):
    """(eyeball, cornea)"""
    ball = bpy.data.materials.get("FaceMatchEye") or bpy.data.materials.new("FaceMatchEye")
    ball.use_nodes = True
    nodes, links = ball.node_tree.nodes, ball.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.4
    bsdf.inputs["Specular IOR Level"].default_value = 0.0       # the cornea does the shining
    tex = nodes.get("FaceMatchImage") or nodes.new("ShaderNodeTexImage")
    tex.name, tex.location = "FaceMatchImage", (-350, 300)
    tex.image = update_image(colour)
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    cornea = bpy.data.materials.get("FaceMatchCornea")
    if not cornea:
        cornea = bpy.data.materials.new("FaceMatchCornea")
        cornea.use_nodes = True
        nodes, links = cornea.node_tree.nodes, cornea.node_tree.links
        nodes.clear()
        out, mix = nodes.new("ShaderNodeOutputMaterial"), nodes.new("ShaderNodeMixShader")
        clear, gloss = nodes.new("ShaderNodeBsdfTransparent"), nodes.new("ShaderNodeBsdfGlossy")
        fresnel = nodes.new("ShaderNodeFresnel")
        gloss.inputs["Roughness"].default_value = 0.04
        fresnel.inputs["IOR"].default_value = 1.38
        for n, x, y in ((out, 400, 0), (mix, 200, 0), (clear, 0, 0), (gloss, 0, -120), (fresnel, 0, 160)):
            n.location = (x, y)
        # lids and lashes block much of the real reflection; the plain fresnel would veil the iris
        less = nodes.new("ShaderNodeMath")
        less.operation, less.location = "MULTIPLY", (100, 160)
        less.inputs[1].default_value = 0.15
        links.new(fresnel.outputs[0], less.inputs[0])
        links.new(less.outputs[0], mix.inputs[0])
        links.new(clear.outputs[0], mix.inputs[1])
        links.new(gloss.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], out.inputs["Surface"])
        cornea.surface_render_method = "BLENDED"
        cornea.use_backface_culling = True
        cornea.diffuse_color = (1, 1, 1, 0)
    return ball, cornea
