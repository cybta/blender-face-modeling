"""Joint fit of cameras and head shape to 2D pins. Pure numpy, no bpy.

Camera convention: Xc = R @ X + t, with x right, y down, z forward.
Image coordinates are normalised: u in [0, 1] left to right, v in [0, 1] top to bottom.
`F` is the focal length in units of image height.
"""
import numpy as np

F0 = 0.8               # about a 28 mm equivalent phone lens
PIN_SIGMA = 0.004      # accuracy of a hand-placed pin, fraction of image height
ROT_SIGMA = 0.25       # rad, how far a view may stray from its nominal angle
TRANS_SIGMA = 0.4      # m
FOCAL_SIGMA = 0.25     # log units
SCALE_SIGMA = 0.07     # log units, overall head width / depth / height
SHAPE_SIGMA = 0.006    # m, local shape change
EVEN_SIGMA = 0.0015    # m, how much further forward one eye, ear, ... may sit than the other
RADIUS = 0.085         # m, broad reach of one pin
SKULL_RADIUS = 0.26    # m, the same for the back and top of the head, which must stay round
DETAIL_RADIUS = 0.018  # m, narrow reach, for bumps such as the nose bone or the ear rim
ACROSS = 0.55          # narrow reach is stretched sideways: a ridge or a tip stays rounded
DETAIL = 0.5           # strength of the narrow part
SLIDE = 0.2            # how much a ridge dot counts along the ridge, where nothing marks its height
KERNEL = 7             # bump when rbf() changes: stored weights depend on them


def rodrigues(r):
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.eye(3)
    k = r / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def base_rotation(yaw, pitch=0.0, roll=0.0):
    """World is Z up, the face looks towards -Y. yaw > 0 sees the subject's left side."""
    forward = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    right = np.cross(down, forward)
    level = np.array([right, down, forward])
    return rodrigues(np.array([0, 0, roll])) @ rodrigues(np.array([pitch, 0, 0])) @ level


def default_camera(yaw, centre, aspect, framing=(1, 0, 0), pitch=0.0, roll=0.0):
    """Returns (rotation delta, translation) with the head filling a third of the frame."""
    R = base_rotation(yaw, pitch, roll)
    scale, horizontal, vertical = framing
    z = F0 * 0.24 / (0.36 * scale)
    xc = np.array([horizontal * aspect * z / F0, (-0.05 + vertical) * z / F0, z])
    return np.zeros(3), xc - R @ centre


def rbf(a, b):
    """Rows are (x, y, z, detail, skull). The narrow part only acts where both ends allow detail, and the
    wide part takes over from the broad one on the skull."""
    d = a[:, None, :3] - b[None, :, :3]

    def bump(r):
        return np.clip(1 - r, 0, None) ** 4 * (4 * r + 1)

    broad = bump(np.linalg.norm(d, axis=2) / RADIUS)
    narrow = bump(np.linalg.norm(d * [ACROSS, 1, 1], axis=2) / DETAIL_RADIUS)
    wide = bump(np.linalg.norm(d, axis=2) / SKULL_RADIUS)
    return (broad * np.outer(np.cos(a[:, 4] * np.pi / 2), np.cos(b[:, 4] * np.pi / 2)) + wide * np.outer(np.sin(a[:, 4] * np.pi / 2), np.sin(b[:, 4] * np.pi / 2))
            + DETAIL * narrow * np.outer(a[:, 3], b[:, 3]))


@np.errstate(all="ignore")     # Apple's matrix library raises false alarms
def deform(points, mask, centre, log_scale, ctrl, weights, basis=None):
    """`points` and `ctrl` are (n, 5) as in rbf(); `basis` is an optional precomputed rbf(points, ctrl)."""
    xyz = points[:, :3]
    d = (xyz - centre) * (np.exp(log_scale) - 1)
    if len(ctrl):
        if basis is not None:
            d = d + basis @ weights
        else:
            for i in range(0, len(points), 4000):
                d[i:i + 4000] += rbf(points[i:i + 4000], ctrl) @ weights
    return xyz + d * mask[:, None]


@np.errstate(all="ignore")
def project(X, R, t, F, aspect):
    xc = X @ R.T + t
    z = np.maximum(xc[:, 2], 1e-4)
    return np.stack([F * xc[:, 0] / z / aspect + 0.5, F * xc[:, 1] / z + 0.5], axis=1)


@np.errstate(all="ignore")
def solve(pins, pin_mask, views, centre, state=None, iterations=40, pairs=(), middle=(), local=False):
    """Fit everything at once with Levenberg-Marquardt.

    pins     : (M, 5) pin positions on the undeformed mesh, plus their detail and skull factors
    pin_mask : (M,) how much each pin's vertex is allowed to move (0..1)
    views    : list of {key, yaw, aspect, pins: [indices], uv: (n, 2), weight: (n,), level: (n,), ridge: (n, 3)}
               level: extra factor for the up-down part of the weight
               ridge: direction in the world along which the pin may slide, or zeros
    state    : previous result, used as the starting point
    pairs    : [(i, j)] pins that are each other's twin on the left and the right
    middle   : pins that must not move sideways
    """
    state = state or {}
    M = len(pins)
    xyz = pins[:, :3]
    K = rbf(pins, pins) if M else np.zeros((0, 0))
    ev, evec = np.linalg.eigh(K) if M else (np.zeros(0), np.zeros((0, 0)))
    keep = ev > 1e-4
    basis = evec[:, keep] / np.sqrt(ev[keep])      # |c|^2 is then the bending energy
    Kb = K @ basis
    nb = basis.shape[1]

    Rs = [base_rotation(v["yaw"], v.get("pitch", 0), v.get("roll", 0)) for v in views]
    nv = len(views)
    f_i, s_i, c_i = nv * 6, nv * 6 + 1, nv * 6 + 4
    x = np.zeros(c_i + nb * 3)
    prior, sigma = np.zeros_like(x), np.ones_like(x)
    for i, v in enumerate(views):
        prior[i * 6 + 3:i * 6 + 6] = default_camera(
            v["yaw"], centre, v["aspect"], v["framing"], v.get("pitch", 0), v.get("roll", 0)
        )[1]
        sigma[i * 6:i * 6 + 3], sigma[i * 6 + 3:i * 6 + 6] = ROT_SIGMA, TRANS_SIGMA
    prior[f_i], sigma[f_i] = np.log(F0), FOCAL_SIGMA
    sigma[s_i:c_i], sigma[c_i:] = SCALE_SIGMA, SHAPE_SIGMA

    x[:] = prior
    for i, v in enumerate(views):
        c = state.get("cams", {}).get(v["key"])
        if c:
            x[i * 6:i * 6 + 3], x[i * 6 + 3:i * 6 + 6] = c["r"], c["t"]
    x[f_i] = np.log(state.get("F", F0))
    x[s_i:c_i] = state.get("scale", [0, 0, 0])
    old = np.asarray(state.get("weights", [])).reshape(-1, 3)
    if len(old) == M and M:                         # same pins as last time: warm start
        x[c_i:] = np.linalg.lstsq(basis, old, rcond=None)[0].ravel()

    used = [i for i, v in enumerate(views) if len(v["pins"])]
    ids = [np.asarray(v["pins"], int) for v in views]
    wts = []                                        # (n, 2, 2): image offset -> weighted residual
    for v, R0 in zip(views, Rs):
        n = len(v["pins"])
        W = slack(R0, v.get("ridge", np.zeros((n, 3))))
        W = W * np.asarray(v.get("weight", np.ones(n)), float)[:, None, None] / PIN_SIGMA
        W[:, 1] *= np.asarray(v.get("level", np.ones(n)), float)[:, None]
        wts.append(W * [v["aspect"], 1.0])

    left, right = np.array(pairs, int).reshape(-1, 2).T
    # twins move forward and back together: each side photo sees only one of them
    # those on the skull are full mirror images, or the head would lean to one side
    even = np.zeros((3, len(left), len(x)))
    if nb and len(left):
        a, b = Kb[left] * pin_mask[left, None] / EVEN_SIGMA, Kb[right] * pin_mask[right, None] / EVEN_SIGMA
        dome = np.minimum(pins[left, 4], pins[right, 4])[:, None]
        even[0, :, c_i::3], even[1, :, c_i + 1::3], even[2, :, c_i + 2::3] = (a + b) * dome, a - b, (a - b) * dome
    centred = np.zeros((len(middle), len(x)))
    if nb and len(middle):
        centred[:, c_i::3] = Kb[list(middle)] * pin_mask[list(middle), None] / EVEN_SIGMA
    even = np.concatenate([even.reshape(-1, len(x)), centred])

    off = []                                        # distance of every pin from its place, last evaluation

    def evaluate(x, jacobian):
        e = np.exp(x[s_i:c_i])
        d = (xyz - centre) * (e - 1)
        if nb:
            d = d + Kb @ x[c_i:].reshape(nb, 3)
        X = xyz + d * pin_mask[:, None]
        F = np.exp(x[f_i])
        res = [(x - prior) / sigma, even @ x]
        jac = [np.diag(1 / sigma), even] if jacobian else None
        off.clear()
        for i in used:
            v, n = views[i], ids[i]
            r = x[i * 6:i * 6 + 3]
            R = rodrigues(r) @ Rs[i]
            xc = X[n] @ R.T + x[i * 6 + 3:i * 6 + 6]
            z = np.maximum(xc[:, 2], 1e-4)
            a = v["aspect"]
            uv = np.stack([F * xc[:, 0] / z / a, F * xc[:, 1] / z], 1)
            miss = uv + 0.5 - v["uv"]
            res.append(np.einsum("nij,nj->ni", wts[i], miss).ravel())
            off.append(np.linalg.norm(miss * [v["aspect"], 1.0], axis=1))
            if not jacobian:
                continue
            P = np.zeros((len(n), 2, 3))            # d uv / d camera-space point
            P[:, 0, 0], P[:, 0, 2] = F / z / a, -uv[:, 0] / z
            P[:, 1, 1], P[:, 1, 2] = F / z, -uv[:, 1] / z
            J = np.zeros((len(n), 2, len(x)))
            for k in range(3):
                dr = np.zeros(3)
                dr[k] = 1e-6
                J[:, :, i * 6 + k] = np.einsum("nij,nj->ni", P, X[n] @ ((rodrigues(r + dr) @ Rs[i] - R) / 1e-6).T)
            J[:, :, i * 6 + 3:i * 6 + 6] = P
            J[:, :, f_i] = uv
            PR = P @ R * pin_mask[n][:, None, None]
            J[:, :, s_i:c_i] = PR * ((xyz[n] - centre) * e)[:, None, :]
            if nb:
                J[:, :, c_i:] = (PR[:, :, None, :] * Kb[n][:, None, :, None]).reshape(len(n), 2, nb * 3)
            jac.append(np.einsum("nij,njk->nik", wts[i], J).reshape(-1, len(x)))
        return np.concatenate(res), (np.concatenate(jac) if jacobian else None)

    free = slice(c_i, None) if local else slice(None)
    r, J = evaluate(x, True)
    cost, lam = r @ r, 1e-3
    for _ in range(iterations):
        J = J[:, free]
        g, H = J.T @ r, J.T @ J
        while lam < 1e8:
            step = np.zeros_like(x)
            step[free] = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -g)
            r2, _unused = evaluate(x + step, False)
            if r2 @ r2 < cost:
                break
            lam *= 8
        else:
            break
        gain = cost - r2 @ r2
        x, lam = x + step, max(lam / 4, 1e-6)
        r, J = evaluate(x, True)
        cost = r @ r
        if gain < 1e-6 * cost:
            break

    out = {"kernel": KERNEL, "F": float(np.exp(x[f_i])), "scale": x[s_i:c_i].tolist(), "cams": {}, "ctrl": pins.tolist(),
           "weights": (basis @ x[c_i:].reshape(nb, 3)).tolist() if nb else np.zeros((M, 3)).tolist()}
    evaluate(x, False)
    for i, v in enumerate(views):
        out["cams"][v["key"]] = {"r": x[i * 6:i * 6 + 3].tolist(), "t": x[i * 6 + 3:i * 6 + 6].tolist()}
        out["cams"][v["key"]]["yaw"] = float(v["yaw"])
        for axis in ("pitch", "roll"):
            out["cams"][v["key"]][axis] = float(v.get(axis, 0))
    out["error"] = float(np.mean(np.concatenate(off))) if off else 0.0
    return out


def slack(R, ridge):
    """(n, 2, 2) matrices that take most of the part along `ridge` out of an offset in the picture."""
    t = (np.asarray(ridge, float).reshape(-1, 3) @ R.T)[:, :2]
    t = t / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    return np.eye(2) - (1 - SLIDE) * t[:, :, None] * t[:, None, :]


def camera_matrix(view_yaw, cam):
    """World rotation and translation for one solved view."""
    yaw = cam.get("yaw", view_yaw)
    base = base_rotation(yaw, cam.get("pitch", 0), cam.get("roll", 0))
    return rodrigues(np.asarray(cam["r"])) @ base, np.asarray(cam["t"])
