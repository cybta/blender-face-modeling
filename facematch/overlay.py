"""Hidden-line wireframe of the head, drawn over the photo."""
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import model

DARK = (0.05, 0.05, 0.05)
BLUE = (0.05, 0.1, 1.0)


class Wire:
    def __init__(self, head):
        me = head.obj.data
        n = len(head.base)
        me.calc_loop_triangles()
        tris = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(-1, 3)
        if head.known:
            lib = model.library()
            edges, feature, visible = lib["edges"], lib["feature"], lib["visible"]
        else:
            edges = np.empty(len(me.edges) * 2, np.int32)
            me.edges.foreach_get("vertices", edges)
            edges = edges.reshape(-1, 2)
            feature, visible = np.zeros(n, bool), np.ones(n, bool)
        on = visible & (head.mask > 0.02)
        self.subset = np.flatnonzero(on)
        index = np.full(n, -1, np.int32)
        index[self.subset] = np.arange(len(self.subset), dtype=np.int32)
        self.tris = index[tris[on[tris].all(1)]]
        edges = edges[on[edges].all(1)]
        blue = feature[edges].all(1)
        self.dark, self.blue = index[edges[~blue]], index[edges[blue]]
        self.shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        self.batches = None

    def update(self, verts):
        """`verts` are the deformed positions of self.subset."""
        t = self.tris
        fn = np.cross(verts[t[:, 1]] - verts[t[:, 0]], verts[t[:, 2]] - verts[t[:, 0]])
        n = np.stack([sum(np.bincount(t[:, k], fn[:, c], len(verts)) for k in range(3)) for c in range(3)], 1)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        inner = (verts - n * 0.0007).astype(np.float32)      # sits just under the lines and hides the far side
        lines = verts.astype(np.float32)
        self.batches = (batch_for_shader(self.shader, "TRIS", {"pos": inner}, indices=t),
                        batch_for_shader(self.shader, "LINES", {"pos": lines}, indices=self.dark),
                        batch_for_shader(self.shader, "LINES", {"pos": lines}, indices=self.blue))

    def draw(self, opacity):
        if not self.batches:
            return
        solid, dark, blue = self.batches
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(True)
        gpu.state.color_mask_set(False, False, False, False)
        self.shader.uniform_float("color", (0, 0, 0, 1))
        solid.draw(self.shader)
        gpu.state.color_mask_set(True, True, True, True)
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set("ALPHA")
        self.shader.uniform_float("color", (*DARK, opacity))
        dark.draw(self.shader)
        self.shader.uniform_float("color", (*BLUE, min(opacity * 1.5, 1)))
        blue.draw(self.shader)
        gpu.state.blend_set("NONE")
        gpu.state.depth_test_set("NONE")
