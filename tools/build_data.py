"""Turns characters/*.obj into facematch/data (needs only numpy).

Anchors and coloured areas are picked once on the male head, in millimetres.
Both meshes share the same topology, so the vertex numbers fit the female too.
"""
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(kind):
    v, f = [], []
    for line in open(f"{ROOT}/characters/{kind}_body.obj"):
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            f.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    v = np.array(v)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1), np.array(f)   # Y up -> Z up


male, tris = load("male")
female, tris_f = load("female")
assert np.array_equal(tris, tris_f), "the meshes no longer share a topology"

# the OBJ stores every quad as triangles i and i + half: drop the diagonals
half = len(tris) // 2
edges = set()
for x, y in zip(tris[:half].tolist(), tris[half:].tolist()):
    diagonal = set(x) & set(y)
    for t in (x, y):
        for a, b in zip(t, t[1:] + t[:1]):
            if {a, b} != diagonal:
                edges.add((min(a, b), max(a, b)))
edges = np.array(sorted(edges))

# connected pieces
label = np.arange(len(male))
while True:
    new = label.copy()
    low = label[tris].min(1)
    for k in range(3):
        np.minimum.at(new, tris[:, k], low)
    new = new[new]
    if np.array_equal(new, label):
        break
    label = new
skin = label == np.bincount(label).argmax()

mm = male * 1000
X, Y, Z = mm.T
fn = np.cross(mm[tris[:, 1]] - mm[tris[:, 0]], mm[tris[:, 2]] - mm[tris[:, 0]])
normal = np.zeros_like(mm)
for k in range(3):
    np.add.at(normal, tris[:, k], fn)
normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-9)[:, None]


def front(x, z):
    ok = np.flatnonzero(skin & (normal[:, 1] < 0.1) & (Y < -60) & (np.hypot(X - x, Z - z) < 6))
    return int(ok[np.argmin(np.hypot(X[ok] - x, Z[ok] - z) + 0.05 * (Y[ok] - Y[ok].min()))])


def side(y, z, s):
    # facing outwards, or the ear itself would hide the dot in the side photo
    ok = np.flatnonzero(skin & (X * s > 40) & (normal[:, 0] * s > 0.35) & (np.hypot(Y - y, Z - z) < 5))
    return int(ok[np.argmin(np.hypot(Y[ok] - y, Z[ok] - z) + 0.15 * (np.abs(X[ok]).max() - np.abs(X[ok])))])


def silhouette(z, s):
    """Outermost face point seen by a camera half a metre in front, at one height."""
    ok = np.flatnonzero(skin & (X * s > 0) & (abs(Z - z) < 3) & (Y < -75))
    return int(ok[np.argmax(np.abs(X[ok]) / (Y[ok] + 700))])


ears = skin & (abs(X) > 68) & (Y > -62) & (Y < 2) & (Z > 1535) & (Z < 1614)


def seen(yaw, s, towards, low, high, among):
    """Vertex on the outline of the head as a camera 32 cm away sees it, furthest in one direction.

    `yaw`: 0 from the front, 72 for the side photos: people hold the camera a little in front of the ear.
    `towards`: (away from the face or outwards, up)
    """
    a = np.radians(yaw)
    at = np.array([np.sin(a) * s, -np.cos(a)]) * 320 + [0, -90]
    ahead = np.array([-np.sin(a) * s, np.cos(a)])
    out = np.array([np.cos(a) * s, np.sin(a)])         # to the side in the picture, away from the face
    d = np.stack([X, Y], 1) - at
    depth = d @ ahead
    score = (towards[0] * (d @ out) + towards[1] * (Z - 1590)) / depth
    return int(np.argmax(np.where(among & (Z > low) & (Z < high), score, -1e9)))


def throat(s):
    """Where the underside of the chin turns into the neck, on the edge that a side photo shows."""
    return int(np.argmin(np.linalg.norm(mm - [15 * s, -103, 1482], axis=1) + 1e3 * ~skin))


A = {
    "bridge": ("Nose root", front(0, 1610)), "noseBoneTop": ("Nose bone, upper", front(0, 1600)),
    "noseBone": ("Nose bone, the bump", front(0, 1592)),
    "noseMid": ("Nose ridge", front(0, 1583)), "noseSupra": ("Nose ridge, above the tip", front(0, 1576)),
    "noseUnderTip": ("Under the nose tip", front(0, 1562)),
    "noseTip": ("Nose tip", front(0, 1569)), "noseBase": ("Nose base", front(0, 1557)),
    "lipTop": ("Upper lip", front(0, 1541.5)), "lipBottom": ("Lower lip", front(0, 1521)),
    "chinDip": ("Chin crease", front(0, 1514)), "chin": ("Chin", front(0, 1487)),
    "forehead": ("Forehead", front(0, 1650)),
}
mid = np.flatnonzero(skin & (abs(X) < 4))
A["chinFront"] = ("Chin, lowest point", seen(0, 1, (0, -1), 1470, 1510, skin & (abs(X) < 3) & (Y < -95)))
A["throatMid"] = ("Throat, middle (same dot in both side views)",
                  int(np.argmin(np.linalg.norm(mm - [0, -103, 1480], axis=1) + 1e3 * ~skin)))
for s, k, word in ((1, "L", "Left"), (-1, "R", "Right")):
    A.update({
        "eyeOut" + k: (word + " eye, outer corner", front(44.5 * s, 1603)),
        "eyeIn" + k: (word + " eye, inner corner", front(18.5 * s, 1603)),
        "eyeTop" + k: (word + " upper eyelid", front(31 * s, 1611)),
        "eyeBottom" + k: (word + " lower eyelid", front(31 * s, 1600)),
        "lidFront" + k: (word + " upper eyelid, front edge", front(32 * s, 1610.5)),
        "browIn" + k: (word + " brow, inner end", front(10 * s, 1617)),
        "browMid" + k: (word + " brow, middle", front(35 * s, 1622)),
        "browOut" + k: (word + " brow, outer end", front(54 * s, 1614)),
        "ala" + k: (word + " nostril", front(17 * s, 1559)),
        "noseSideBone" + k: (word + " side of the nose bone", front(9 * s, 1595)),
        "noseSide" + k: (word + " side of the nose", front(11 * s, 1581)),
        "tipSide" + k: (word + " side of the tip", front(8 * s, 1569)),
        "alaTop" + k: (word + " nostril, top", front(15 * s, 1567)),
        "nostrilBase" + k: (word + " nostril, underneath", front(10 * s, 1557)),
        "mouth" + k: (word + " mouth corner", front(27 * s, 1531)),
        "faceSide" + k: (word + " side of the face", silhouette(1573, s)),
        "jaw" + k: (word + " jaw", silhouette(1527, s)),
        "jawLow" + k: (word + " lower jaw", silhouette(1499, s)),
        "earFront" + k: (word + " ear, front", side(-52, 1573, s)),
        "earTopFront" + k: (word + " ear rim, top front", side(-40, 1601, s)),
        "earTop" + k: (word + " ear rim, top", side(-31, 1605, s)),
        "earBack" + k: (word + " ear rim, back", side(-17, 1589, s)),
        "earLowBack" + k: (word + " ear rim, lower back", side(-20, 1568, s)),
        "earBottom" + k: (word + " ear rim, above the lobe", side(-32, 1553, s)),
        "earLobe" + k: (word + " earlobe", side(-44, 1546, s)),
        "earOutTop" + k: (word + " ear from the front, top", seen(0, s, (0.7, 1), 1575, 1612, ears & (Y > -46))),
        "earOutUp" + k: (word + " ear from the front, upper edge", seen(0, s, (1, 0), 1587, 1593, ears)),
        "earOutMid" + k: (word + " ear from the front, middle edge", seen(0, s, (1, 0), 1567, 1573, ears)),
        "earOutLow" + k: (word + " ear from the front, lobe", seen(0, s, (1, 0), 1548, 1554, ears)),
        "skullTop" + k: ("Top of the head", seen(72, s, (0, 1), 1600, 1900, skin)),
        "skullUp" + k: ("Back of the head, upper", seen(72, s, (1, 1), 1600, 1900, skin)),
        "skullBack" + k: ("Back of the head", seen(72, s, (1, 0), 1590, 1900, skin)),
        "neckFront" + k: ("Front of the neck", seen(72, s, (-1, 0), 1452, 1458, skin & (Y < 0) & (abs(X) < 60))),
        "throat" + k: ("Throat, under the chin", throat(s)),
        "skullLow" + k: ("Back of the neck", seen(72, s, (1, 0), 1533, 1539, skin & (Y > -40))),
    })


for key in [k for k in A if k.endswith("L")]:      # exact mirror image on the right
    other = key[:-1] + "R"
    d = np.linalg.norm(mm - mm[A[key][1]] * [-1, 1, 1], axis=1) + 1e3 * ~skin
    A[other] = (A[other][0], int(np.argmin(d)))


def inside(px, py, poly):
    hit = np.zeros(len(px), bool)
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if y0 != y1:
            hit ^= ((y0 > py) != (y1 > py)) & (px < (x1 - x0) * (py - y0) / (y1 - y0) + x0)
    return hit


ax = np.abs(X)
feature = np.zeros(len(male), bool)
feature |= skin & (ax > 72) & inside(Y, Z, [(-51, 1542), (-45, 1570), (-47, 1590), (-42, 1604), (-30, 1608),
                                           (-14, 1599), (-11, 1580), (-20, 1558), (-37, 1543)])
feature |= skin & (Y < -128) & inside(ax, Z, [(-1, 1586), (9, 1584), (14, 1576), (20, 1568), (18.5, 1558), (8, 1556), (-1, 1555)])
feature |= skin & (Y < -128) & inside(ax, Z, [(-1, 1542.5), (5, 1543.5), (16, 1538.5), (28, 1531), (22, 1526), (12, 1521), (-1, 1520)])
feature |= skin & (Y < -100) & inside(ax, Z, [(8, 1613), (9, 1621), (32, 1627), (50, 1621), (57, 1613), (48, 1616), (32, 1620), (12, 1613)])
eyes = ~skin & (Z > 1585)
# each eye is two pieces: the ball with a flat iris (1) and a clear shell bulging over it (2)
eye = np.zeros(len(male), np.uint8)
for piece in np.unique(label[eyes]):
    v = label == piece
    eye[v] = 2 if Y[v].max() > -105 else 1
assert (eye == 1).sum() == 770 and (eye == 2).sum() == 772
feature |= eyes

# where one dot may make a small, local change: the nose and the ears
half_width = np.interp(Z, [1550, 1567, 1580, 1595, 1615, 1636], [21, 21, 15, 11, 12, 16])
nose = (np.clip((half_width + 7 - ax) / 7, 0, 1) * np.clip((Z - 1544) / 7, 0, 1) * np.clip((1636 - Z) / 26, 0, 1)
        * np.clip((-112 - Y) / 10, 0, 1))
ear = (np.clip((ax - 64) / 6, 0, 1) * np.clip((Z - 1532) / 8, 0, 1) * np.clip((1616 - Z) / 8, 0, 1)
       * np.clip((Y + 62) / 8, 0, 1) * np.clip((2 - Y) / 8, 0, 1))
detail = np.where(skin, np.maximum(nose, ear), 0.0)

# the back and the top of the head, which bend as one smooth shape; the ears belong to the face
skull = np.clip(np.maximum((Y + 5) / 32, (Z - 1650) / 42), 0, 1)
skull = np.where(skin, skull * skull * (3 - 2 * skull), 0.0)

# extra points on the middle of the face whose outline Auto Align reads off the side photos (no dots)
contour = np.array([front(0, z) for z in (1640, 1628, 1619, 1549.5, 1535, 1527, 1507, 1497)]
                   + [int(mid[np.argmin(np.hypot(Y[mid] + 118, Z[mid] - 1482) + 1e3 * (normal[mid, 2] > -0.3))])])

# where hair grows, as a soft mask: outline seen from the side, ears left out
# the ear flap is whatever stands clear of the skull, whose surface is fitted to the ring around the ear
box = skin & (ax > 45) & (Y > -80) & (Y < 25) & (Z > 1520) & (Z < 1635)
ring = box & ((Y < -60) | (Y > 6) | (Z > 1616))
terms = lambda y, z: np.stack([np.ones_like(y), y, z, y * y, y * z, z * z], 1)
fit = np.linalg.lstsq(terms(Y[ring] / 50, (Z[ring] - 1575) / 50), ax[ring], rcond=None)[0]
flap = box & (Y > -58) & (Y < 4) & (Z > 1538) & (Z < 1614) & (ax > terms(Y / 50, (Z - 1575) / 50) @ fit + 3)
hairy = skin & inside(Y, Z, [(-190, 1655), (-125, 1655), (-112, 1640), (-104, 1622), (-92, 1602), (-80, 1585), (-60, 1576),
                             (-52, 1580), (-49, 1592), (-44, 1606), (-30, 1610), (-12, 1601), (-9, 1580), (-13, 1556), (0, 1524),
                             (190, 1522), (190, 1850), (-190, 1850)]) & ~flap
scalp = hairy.astype(float)
near = np.concatenate([edges, edges[:, ::-1]])
degree = np.maximum(np.bincount(near[:, 0], minlength=len(male)), 1)
for _ in range(24):
    scalp = np.where(skin & ~flap, 0.5 * scalp + 0.5 * np.bincount(near[:, 0], scalp[near[:, 1]], len(male)) / degree, 0)

np.savez_compressed(f"{ROOT}/facematch/data/heads.npz", male=male.astype(np.float32), female=female.astype(np.float32),
                    tris=tris.astype(np.int32), edges=edges.astype(np.int32), feature=feature, eye=eye, visible=skin | eyes, detail=detail.astype(np.float32), skull=skull.astype(np.float32),
                    contour=contour, scalp=scalp.astype(np.float32), flap=flap, ear=ear.astype(np.float32), face=skin & (Y < -45) & (ax < 74) & (Z > 1486) & (Z < 1646), midline=skin & (ax < 6) & (Z > 1470) & (Z < 1672) & (Y < -60),
                    profile=skin & (ax < 6) & (Z > 1553) & (Z < 1616) & (Y < -125))
# Which photos show a dot, and where it may slide along the outline because nothing marks the exact spot.
# A dot is only offered where a person can tell where it belongs. Dots on an outline belong to one view:
# from another angle the outline runs over other parts of the head.
info = {}
for k, (l, v) in A.items():
    side_of = k[-1] if k[-1] in "LR" else ""
    entry = {"label": l, "vertex": v}
    if k == "chin":
        entry["views"] = ["L", "R", "45L", "45R"]
    elif k.startswith(("jaw", "faceSide", "earOut", "chinFront")):
        entry.update(views=["F"], outline=True)
    elif k == "throatMid":                 # one point: placing it in one side photo places it in the other
        entry.update(views=["L", "R"], outline=True, shared=True)
    elif k.startswith(("skull", "throat", "neckFront")):
        entry.update(views=[side_of], outline=True)
    elif k == "forehead":
        entry.update(views=["L", "R"], outline=True)
    elif k.startswith("lidFront"):
        entry.update(views=[side_of], outline=True)
    elif k.startswith(("eyeIn", "eyeTop", "eyeBottom", "browIn", "browMid")):
        # in profile the middle of what is visible is not the middle of the eye or the brow
        entry["views"] = ["F", "45" + side_of]
    elif k.startswith("ear"):
        entry["views"] = [side_of, "45" + side_of]
    info[k] = entry


def slide(k, a, b):
    d = mm[a] - mm[b]
    info[k]["slide"] = (d / np.linalg.norm(d)).round(3).tolist()


for s, k in ((1, "L"), (-1, "R")):
    for name, z in (("faceSide", 1573), ("jaw", 1527), ("jawLow", 1499)):
        slide(name + k, silhouette(z + 9, s), silhouette(z - 9, s))
    info["earOutTop" + k]["slide"] = [1, 0, 0]
    slide("earOutUp" + k, A["earOutUp" + k][1], A["earOutMid" + k][1])
    slide("earOutMid" + k, A["earOutUp" + k][1], A["earOutLow" + k][1])
    slide("earOutLow" + k, A["earOutMid" + k][1], A["earOutLow" + k][1])
    info["neckFront" + k]["slide"] = [0, 0.37, -0.93]
    info["skullTop" + k]["slide"] = [0, 1, 0]
    info["skullUp" + k]["slide"] = [0, 0.707, -0.707]
    info["skullBack" + k]["slide"] = info["skullLow" + k]["slide"] = [0, 0, 1]
for k in ("bridge", "noseBoneTop", "noseBone", "noseMid", "noseSupra"):
    slide(k, A["noseSupra"][1], A["bridge"][1])
json.dump(info, open(f"{ROOT}/facematch/data/anchors.json", "w"), indent=1)
print("flap", int(flap.sum()), mm[flap].min(0).round(), mm[flap].max(0).round(), "anchors in it", [k for k, (_, v) in A.items() if flap[v]])
print("contour", mm[contour].round().tolist())
print(len(A), "anchors,", int(feature.sum()), "feature vertices; distinct:", len({v for _, v in A.values()}))
for k, (_, v) in A.items():
    print(f"{k:12}", mm[v].round().tolist(), (female[v] * 1000).round().tolist())
