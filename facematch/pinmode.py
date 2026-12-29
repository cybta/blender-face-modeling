"""Modal tool: drag the anchors of the head onto the photo."""
import json

import blf
import bpy
import gpu
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d, region_2d_to_origin_3d, region_2d_to_vector_3d
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import model, solver
from .overlay import Wire

GRAB = 12  # pixels, times the interface scale
RED, BLUE, YELLOW = (1, 0.12, 0.1, 1), (0.35, 0.8, 1, 1), (1, 0.8, 0, 1)


def frame_rect(scene, region, rv3d, camera):
    """Region-pixel rectangle (x0, y0, x1, y1) covered by the photo."""
    pts = [location_3d_to_region_2d(region, rv3d, camera.matrix_world @ c)
           for c in camera.data.view_frame(scene=scene)]
    if any(p is None for p in pts):
        return None
    xs, ys = [p.x for p in pts], [p.y for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def to_region(rect, uv):
    x0, y0, x1, y1 = rect
    return Vector((x0 + uv[0] * (x1 - x0), y1 - uv[1] * (y1 - y0)))


def discs(centres, radius, sides=14):
    """Triangles for round dots; plain GPU points come out square."""
    a = np.linspace(0, 2 * np.pi, sides + 1)
    ring = np.stack([np.cos(a), np.sin(a)], 1) * radius
    fan = np.stack([np.zeros((sides, 2)), ring[:-1], ring[1:]], 1).reshape(-1, 2)
    return (np.array([tuple(c) for c in centres])[:, None, :] + fan).reshape(-1, 2).tolist()


def to_uv(rect, xy):
    x0, y0, x1, y1 = rect
    return [(xy[0] - x0) / (x1 - x0), (y1 - xy[1]) / (y1 - y0)]


def frame_head(context, area, head):
    """Zoom the viewport so the head fills it, at the same size in every photo."""
    scene = context.scene
    region = next(r for r in area.regions if r.type == "WINDOW")
    space = area.spaces.active
    rv3d = space.region_3d
    sidebar = sum(r.width for r in area.regions if r.type == "UI" and r.width > 1)
    context.view_layer.update()
    rv3d.view_perspective = "CAMERA"
    box = model.head_box(scene, head, scene.facematch.active)

    def rect(zoom, offset):
        rv3d.view_camera_zoom, rv3d.view_camera_offset = zoom, offset
        rv3d.update()
        return frame_rect(scene, region, rv3d, scene.camera)

    r = rect(0, (0, 0))
    if r is None:
        return
    tall = max((box[3] - box[1]) * (r[3] - r[1]) / (0.72 * region.height),
               (box[2] - box[0]) * (r[2] - r[0]) / (0.85 * max(region.width - sidebar, 50)), 1e-3)
    zoom = min(max((np.sqrt(2) / np.sqrt(tall) - np.sqrt(2)) * 50, -30), 600)
    middle = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    a = to_region(rect(zoom, (0, 0)), middle)
    b = to_region(rect(zoom, (0.1, 0.1)), middle)
    goal = Vector(((region.width - sidebar) / 2, region.height / 2))
    step = [(b[i] - a[i]) / 0.1 for i in range(2)]
    rect(zoom, [min(max((goal[i] - a[i]) / step[i], -1), 1) if abs(step[i]) > 1e-6 else 0 for i in range(2)])


class FACEMATCH_OT_pin(bpy.types.Operator):
    bl_idname = "facematch.pin"
    bl_label = "Pin Mode"
    bl_description = "Look at this photo and drag the anchors onto it"
    bl_options = {"REGISTER", "UNDO"}

    key: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    active = None      # the running instance

    @classmethod
    def poll(cls, context):
        return context.area and context.area.type == "VIEW_3D" and context.scene.facematch.target

    def invoke(self, context, event):
        fm = context.scene.facematch
        running = FACEMATCH_OT_pin.active
        model.find_photos(context.scene)
        if not model.activate_view(context, self.key or fm.active):
            self.report({"ERROR"}, "Press Auto Align first")
            return {"CANCELLED"}
        if running:                         # already pinning: only change the photo
            running.show_view(context)
            return {"FINISHED"}
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        self.area = context.area
        # the button lives in the sidebar, so context.region is not the viewport
        self.region = next(r for r in context.area.regions if r.type == "WINDOW")
        self.rv3d = context.area.spaces.active.region_3d
        self.head = model.Head(fm.target)
        self.wire = Wire(self.head)
        me = self.head.obj.data
        self.tris = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", self.tris)
        self.tris = self.tris.reshape(-1, 3)
        self.tris = self.tris[(self.head.mask[self.tris] > 0.02).all(1)]
        self.drag = self.hover = None
        self.show_wire = True
        self.stop = False
        self.history = []
        self.basis_key = None
        self.warp = model.Warp()
        model.up_to_date(context.scene, self.head)
        self.reload_fit(context.scene)
        self.clear_view(context)
        add = bpy.types.SpaceView3D.draw_handler_add
        self.handles = [add(self.draw_wire, (), "WINDOW", "POST_VIEW"),
                        add(self.draw_pins, (), "WINDOW", "POST_PIXEL")]
        FACEMATCH_OT_pin.active = self
        context.window_manager.modal_handler_add(self)
        self.show_view(context)
        return {"RUNNING_MODAL"}

    def reload_fit(self, scene):
        self.pins, self.state = model.load(scene)
        model.with_anchors(self.pins, self.head)

    def clear_view(self, context):
        """Only the photo and the wireframe should be visible."""
        overlay = self.area.spaces.active.overlay
        self.overlay = {k: getattr(overlay, k) for k in ("show_floor", "show_axis_x", "show_axis_y", "show_cursor")}
        for k in self.overlay:
            setattr(overlay, k, False)
        # the wireframe stands in for the head
        objects = [self.head.obj] + [v.camera for v in context.scene.facematch.views if v.camera]
        self.hidden = [o for o in objects if not o.hide_get()]
        context.scene.facematch.pinning = True

    def show_view(self, context):
        # a hidden camera does not draw its photo, so hide only the others
        for o in self.hidden:
            o.hide_set(o != context.scene.camera)
        frame_head(context, self.area, self.head)
        self.hover = self.drag = None
        self.rebuild(context)
        label = model.LABEL[context.scene.facematch.active]
        self.area.header_text_set(f"FaceMatch, {label}:  drag a dot onto the photo  |  right-click: release dot  |  "
                                  "Ctrl/Cmd+Z: undo  |  Tab: hide wireframe  |  Esc: back to 3D")
        self.area.tag_redraw()

    def update_shape(self):
        """Wireframe and pin positions for the current state."""
        ctrl = np.asarray((self.state or {}).get("ctrl") or []).reshape(-1, 5)
        basis = None
        if len(ctrl):
            if self.basis_key is None or not np.array_equal(self.basis_key, ctrl):
                sub = self.wire.subset
                self.basis = solver.rbf(np.column_stack([self.head.base[sub], self.head.detail[sub]]), ctrl)
                self.basis_key = ctrl
            basis = self.basis
        verts = self.head.deformed(self.pins, self.state, self.wire.subset, basis)
        sub = self.wire.subset
        self.warp.update(bpy.context.scene, self.head, self.pins, self.state, bpy.context.scene.facematch.active)
        self.wire.update(self.warp.move(verts, self.head.base[sub], keep=True))
        ids = np.array([p["tri"] for p in self.pins], int).reshape(-1)
        corner = self.head.deformed(self.pins, self.state, ids).reshape(-1, 3, 3)
        bary = np.array([p["bary"] for p in self.pins]).reshape(-1, 3, 1)
        rest = (self.head.base[ids].reshape(-1, 3, 3) * bary).sum(1)
        self.points = [Vector(p) for p in self.warp.move((corner * bary).sum(1), rest)]

    def rebuild(self, context):
        """Full refresh after a solve or a change of photo."""
        self.update_shape()
        self.verts = self.warp.move(self.head.deformed(self.pins, self.state), self.head.base)
        self.bvh = BVHTree.FromPolygons(self.verts.tolist(), self.tris.tolist())
        eye = context.scene.camera.matrix_world.translation
        self.seen = []
        key = context.scene.facematch.active
        for pin, p in zip(self.pins, self.points):
            if not model.shown_in(pin, key):
                self.seen.append(False)
                continue
            if model.library()["anchors"].get(pin.get("name"), {}).get("outline"):
                self.seen.append(True)      # right on the edge, where the test below is a coin toss
                continue
            d = p - eye
            hit = self.bvh.ray_cast(eye, d.normalized(), d.length - 0.004)
            self.seen.append(hit[0] is None)

    def finish(self, context):
        for h in self.handles:
            bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
        FACEMATCH_OT_pin.active = None
        try:
            context.scene.facematch.pinning = False
            for o in self.hidden:
                o.hide_set(False)
            for k, v in self.overlay.items():
                setattr(self.area.spaces.active.overlay, k, v)
            self.rv3d.view_perspective = "PERSP"
            self.area.header_text_set(None)
            self.area.tag_redraw()
        except ReferenceError:
            pass                            # the file or the area is already gone

    # ------------------------------------------------------------ pins

    def position(self, rect, i):
        """Where pin i is shown, or None if it is not visible in this photo."""
        key = bpy.context.scene.facematch.active
        pin = self.pins[i]
        if key in pin["obs"]:
            return to_region(rect, pin["obs"][key])
        if not self.seen[i]:
            return None
        return location_3d_to_region_2d(self.region, self.rv3d, self.points[i])

    def placed(self, i, key):
        """Drawn as placed: a shared dot is, whichever photo it was placed in."""
        pin = self.pins[i]
        return key in pin["obs"] or bool(pin["obs"] and model.is_shared(pin))

    def pick(self, context, rect, xy):
        best, found = GRAB * context.preferences.system.ui_scale, None
        for i in range(len(self.pins)):
            p = self.position(rect, i)
            if p and (p - Vector(xy)).length < best:
                best, found = (p - Vector(xy)).length, i
        return found

    def new_pin(self, xy):
        origin = region_2d_to_origin_3d(self.region, self.rv3d, xy)
        direction = region_2d_to_vector_3d(self.region, self.rv3d, xy)
        hit, _, index, _ = self.bvh.ray_cast(origin, direction)
        if hit is None:
            return None
        tri = self.tris[index]
        a, b, c = self.verts[tri]
        w1, w2 = np.linalg.lstsq(np.stack([b - a, c - a], axis=1), np.array(hit) - a, rcond=None)[0]
        self.pins.append({"tri": tri.tolist(), "bary": [float(1 - w1 - w2), float(w1), float(w2)],
                          "obs": {}, "auto": {}})
        self.points.append(hit)
        self.seen.append(True)
        return len(self.pins) - 1

    def place(self, context, i, uv):
        key = context.scene.facematch.active
        if model.is_shared(self.pins[i]):
            self.pins[i].update(obs={}, auto={})
        self.pins[i]["obs"][key] = uv
        self.pins[i].setdefault("auto", {}).pop(key, None)

    def solve(self, context, live):
        try:
            self.state = model.fit(context.scene, self.head, self.pins, self.state, 3 if live else 40,
                                   local=not context.scene.facematch.pin_alignment)
        except np.linalg.LinAlgError:
            self.report({"WARNING"}, "Could not solve with these pins")
            return
        context.scene.facematch.error = self.state["error"] * 100
        model.update_cameras(context.scene, self.state)
        context.view_layer.update()
        self.rv3d.update()
        if live:
            self.update_shape()
        else:
            model.save(context.scene, self.pins, self.state)
            model.apply_shape(self.head, self.pins, self.state)
            self.rebuild(context)

    def remember(self):
        self.history = self.history[-49:] + [json.dumps((self.pins, self.state))]

    # ------------------------------------------------------------ events

    def modal(self, context, event):
        try:
            return self.handle(context, event)
        except Exception:                   # never leave the head hidden or the handlers behind
            self.finish(context)
            raise

    def handle(self, context, event):
        fm = context.scene.facematch
        if self.stop or self.rv3d.view_perspective != "CAMERA":
            self.finish(context)
            return {"FINISHED"}
        region = self.region
        xy = (event.mouse_x - region.x, event.mouse_y - region.y)
        inside = 0 <= xy[0] < region.width and 0 <= xy[1] < region.height
        over_ui = any(r.type != "WINDOW" and r.width > 1 and r.height > 1
                      and r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height
                      for r in self.area.regions)
        if self.drag is None and (not inside or over_ui):
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RET"} and event.value == "PRESS":
            self.finish(context)
            return {"FINISHED"}
        rect = frame_rect(context.scene, region, self.rv3d, context.scene.camera)
        if rect is None:
            return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE" and event.value in {"PRESS", "DOUBLE_CLICK"}:
            self.remember()
            i = self.pick(context, rect, xy)
            i = self.new_pin(xy) if i is None else i
            if i is None:
                self.history.pop()
                return {"RUNNING_MODAL"}
            at = self.position(rect, i)
            self.grab = Vector(xy) - at if at else Vector((0, 0))
            self.drag = self.hover = i
            self.place(context, i, to_uv(rect, Vector(xy) - self.grab))
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE" and self.drag is not None:
            self.drag = None
            self.solve(context, live=False)
        elif event.type == "MOUSEMOVE":
            if self.drag is None:
                hover = self.pick(context, rect, xy)
                if hover != self.hover:
                    self.hover = hover
                    self.area.tag_redraw()
                return {"PASS_THROUGH"}
            self.place(context, self.drag, to_uv(rect, Vector(xy) - self.grab))
            self.solve(context, live=True)
        elif event.type in {"RIGHTMOUSE", "X", "DEL"} and event.value == "PRESS":
            i = self.pick(context, rect, xy)
            if i is not None and (fm.active in self.pins[i]["obs"] or self.placed(i, fm.active)):
                self.remember()
                if model.is_shared(self.pins[i]):
                    self.pins[i].update(obs={}, auto={})
                self.pins[i]["obs"].pop(fm.active, None)
                self.pins[i].get("auto", {}).pop(fm.active, None)
                if not self.pins[i]["obs"] and "name" not in self.pins[i]:
                    del self.pins[i]
                self.hover = None
                self.solve(context, live=False)
        elif event.type == "Z" and event.value == "PRESS" and (event.ctrl or event.oskey):
            if self.history:
                self.pins, self.state = json.loads(self.history.pop())
                self.hover = self.drag = None
                model.save(context.scene, self.pins, self.state)
                model.apply_shape(self.head, self.pins, self.state)
                model.update_cameras(context.scene, self.state)
                fm.error = (self.state or {}).get("error", 0) * 100
                context.view_layer.update()
                self.rv3d.update()
                self.rebuild(context)
        elif event.type == "TAB" and event.value == "PRESS":
            self.show_wire = not self.show_wire
        else:
            return {"PASS_THROUGH"}
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    # ------------------------------------------------------------ drawing

    def mine(self):
        c = bpy.context
        return c.area == self.area and c.region_data.view_perspective == "CAMERA"

    def draw_wire(self):
        if self.mine() and self.show_wire:
            self.wire.draw(bpy.context.scene.facematch.wire_opacity)

    def draw_pins(self):
        if not self.mine():
            return
        context = bpy.context
        key = context.scene.facematch.active
        rect = frame_rect(context.scene, self.region, self.rv3d, context.scene.camera)
        if rect is None:
            return
        scale = context.preferences.system.ui_scale
        placed, waiting, links = [], [], []
        for i, pin in enumerate(self.pins):
            p = self.position(rect, i)
            if p is None:
                continue
            if key in pin["obs"]:
                placed.append(p)
                q = location_3d_to_region_2d(self.region, self.rv3d, self.points[i])
                if q:
                    links += [q, p]
            elif self.placed(i, key):
                placed.append(p)
            else:
                waiting.append(p)
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        hover = [self.position(rect, self.hover)] if self.hover is not None else []
        for kind, pts, colour, size in (("LINES", links, YELLOW, 1), ("DOTS", waiting, BLUE, 7),
                                        ("DOTS", placed, RED, 8), ("DOTS", [p for p in hover if p], YELLOW, 11)):
            if pts:
                if kind == "DOTS":
                    kind, pts = "TRIS", discs(pts, size * scale / 2)
                shader.uniform_float("color", colour)
                batch_for_shader(shader, kind, {"pos": [(p[0], p[1], 0) for p in pts]}).draw(shader)
        gpu.state.blend_set("NONE")
        if hover and hover[0]:
            name = self.pins[self.hover].get("name")
            text = model.library()["anchors"][name]["label"] if name else "Extra pin"
            blf.size(0, 13 * scale)
            blf.color(0, 1, 1, 1, 1)
            blf.enable(0, blf.SHADOW)
            blf.shadow(0, 5, 0, 0, 0, 1)
            blf.position(0, hover[0].x + 12 * scale, hover[0].y + 8 * scale, 0)
            blf.draw(0, text)
            blf.disable(0, blf.SHADOW)


class FACEMATCH_OT_exit(bpy.types.Operator):
    bl_idname = "facematch.exit"
    bl_label = "Back to 3D"
    bl_description = "Leave the photo and look at the head in 3D"

    def execute(self, context):
        if FACEMATCH_OT_pin.active:
            FACEMATCH_OT_pin.active.stop = True
        return {"FINISHED"}
