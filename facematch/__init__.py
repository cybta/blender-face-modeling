"""FaceMatch: fit a head mesh to reference photos and bake its texture."""
import os
import re

import bpy
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       PointerProperty, StringProperty)

from . import align, bake, eyes, model, pinmode


def _mirrored(self, context):
    leave_pin_mode(context)
    model.mirror_everything(self.id_data)


def _eye_color(self, context):
    if not model._auto[0]:
        self.eye_picked = True
        if bpy.data.images.get(eyes.IMAGE):
            eyes.update_image(tuple(self.eye_color))


def leave_pin_mode(context):
    if pinmode.FACEMATCH_OT_pin.active:
        pinmode.FACEMATCH_OT_pin.active.stop = True


def _update_framing(view, context):
    scene = view.id_data
    if not view.camera or not view.image or not scene.facematch.target:
        return
    model.refit(scene)
    running = pinmode.FACEMATCH_OT_pin.active
    if running and context.scene == scene:
        running.reload_fit(scene)
        context.view_layer.update()
        running.rv3d.update()
        running.rebuild(context)
        running.area.tag_redraw()


class FaceMatchView(bpy.types.PropertyGroup):
    key: StringProperty()
    image: PointerProperty(type=bpy.types.Image, name="Photo")
    camera: PointerProperty(type=bpy.types.Object)
    angle_degrees: FloatProperty(name="Angle from Front (°)", default=45, min=1, max=89,
                                 precision=1, update=_update_framing,
                                 description="Approximate camera angle measured from the front of the face")
    pitch_degrees: FloatProperty(name="Pitch (°)", min=-89, max=89, precision=1, update=_update_framing,
                                 description="Positive angles view the face from above")
    roll_degrees: FloatProperty(name="Roll (°)", min=-180, max=180, precision=1, update=_update_framing,
                                description="Positive angles rotate the projected head clockwise")
    fit_scale: FloatProperty(name="Fit Scale", default=1.0, min=0.25, max=3.0, update=_update_framing,
                             description="Size of the head overlay relative to the original photo")
    fit_horizontal: FloatProperty(name="Horizontal", min=-0.5, max=0.5, update=_update_framing,
                                  description="Move the head right as a fraction of photo width")
    fit_vertical: FloatProperty(name="Vertical", min=-0.5, max=0.5, update=_update_framing,
                                description="Move the head down as a fraction of photo height")


class FaceMatchSettings(bpy.types.PropertyGroup):
    target: PointerProperty(type=bpy.types.Object, name="Mesh", poll=lambda self, o: o.type == "MESH")
    views: CollectionProperty(type=FaceMatchView)
    active: StringProperty(default="F")
    mirrored: BoolProperty(name="Photos are mirrored", update=_mirrored,
                           description="Tick for selfies in which text reads backwards")
    pin_alignment: BoolProperty(name="Adjust Whole Head", default=False,
                                description="Allow pin drags to refit camera pose, focal length and overall head scale")
    wire_opacity: FloatProperty(name="Wireframe", default=0.45, min=0, max=1, subtype="FACTOR")
    texture_size: EnumProperty(name="Texture", default="2048",
                               items=[(s, f"{s} px", "") for s in ("1024", "2048", "4096")])
    scalp: EnumProperty(name="Hair", default="SHAVED",
                        items=[("SHAVED", "Shaved", "Clean scalp, ready for a separate hair object"),
                               ("PHOTO", "From photos", "Paint the hair of the photos onto the head")],
                        description="Press Create Texture after changing this")
    eye_color: FloatVectorProperty(name="Eye colour", subtype="COLOR_GAMMA", size=3, min=0, max=1,
                                   default=eyes.DEFAULT, update=_eye_color,
                                   description="Taken from the front photo by Create Texture. Change it to override")
    eye_picked: BoolProperty(options={"HIDDEN"})
    export_path: StringProperty(options={"HIDDEN"})
    pins_json: StringProperty()
    contour_json: StringProperty()
    state_json: StringProperty()
    error: FloatProperty()
    pinning: BoolProperty(options={"HIDDEN"})


def photos_missing(operator, scene):
    gone = model.find_photos(scene)
    if gone:
        operator.report({"ERROR"}, f"Photo files not found: {', '.join(gone)}. Nothing was changed. "
                                   "Press Load Photos to choose them again")
    return bool(gone)


def ensure_views(scene):
    """Create the five photo slots; reorder those of files saved by version 0.1."""
    fm = scene.facematch
    keys = [k for k, *_ in model.VIEWS]
    if [v.key for v in fm.views] != keys:
        old = {v.key: (v.image, v.camera) for v in fm.views}
        fm.views.clear()
        for key in keys:
            v = fm.views.add()
            v.key = key
            v.image, v.camera = old.get(key, (None, None))


class FACEMATCH_OT_head(bpy.types.Operator):
    bl_idname = "facematch.head"
    bl_label = "Add Head"
    bl_description = "Add this body with its predefined anchors. Pins already placed are carried over"
    bl_options = {"REGISTER", "UNDO"}

    kind: StringProperty()

    def execute(self, context):
        leave_pin_mode(context)
        ensure_views(context.scene)
        fm = context.scene.facematch
        if fm.target:
            fm.target.hide_set(True)
        fm.target = model.add_head(context, self.kind)
        if any(v.camera for v in fm.views):
            model.refit(context.scene, fresh=True)
        return {"FINISHED"}


class FACEMATCH_OT_load(bpy.types.Operator):
    bl_idname = "facematch.load"
    bl_label = "Load Photos"
    bl_description = "Select up to five photos. Auto Align sorts them by where the face points"
    bl_options = {"REGISTER", "UNDO"}

    directory: StringProperty(subtype="DIR_PATH")
    files: CollectionProperty(type=bpy.types.OperatorFileListElement)
    filter_image: BoolProperty(default=True, options={"HIDDEN"})
    filter_folder: BoolProperty(default=True, options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        leave_pin_mode(context)
        ensure_views(context.scene)
        fm = context.scene.facematch
        rest = []
        for f in self.files:
            image = bpy.data.images.load(os.path.join(self.directory, f.name), check_existing=True)
            stem = re.sub(r"[^a-z0-9]", "", os.path.splitext(f.name)[0].lower())
            for (key, _, _, hints), view in zip(model.VIEWS, fm.views):
                if stem in hints:
                    view.image = image
                    break
            else:
                rest.append(image)
        for image in rest:
            view = next((v for v in fm.views if not v.image), None)
            if not view:
                self.report({"WARNING"}, "Only five photos are used; the others were skipped")
                break
            view.image = image
        return {"FINISHED"}


class FACEMATCH_OT_align(bpy.types.Operator):
    bl_idname = "facematch.align"
    bl_label = "Auto Align"
    bl_description = "Find the face in every photo, size and place it on the head, and set the anchors. " \
                     "Anchors you moved by hand stay where they are"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        fm = context.scene.facematch
        if not fm.target:
            self.report({"ERROR"}, "Add a male or female head first")
            return {"CANCELLED"}
        if not any(v.image for v in fm.views):
            self.report({"ERROR"}, "Load the photos first")
            return {"CANCELLED"}
        if photos_missing(self, context.scene):
            return {"CANCELLED"}
        missed = []
        if align.available() and model.is_library_mesh(fm.target.data):
            try:
                missed = align.auto_align(context)
            except (RuntimeError, OSError, ValueError) as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
        else:
            model.ensure_cameras(context.scene)
            model.refit(context.scene)
            self.report({"INFO"}, "Use Fit Scale and position to line up the head, then drag the dots")
        if missed:
            self.report({"WARNING"}, "No face found in: " + ", ".join(missed))
        running = pinmode.FACEMATCH_OT_pin.active
        if running:
            running.reload_fit(context.scene)
            running.remember()
        if context.area and context.area.type == "VIEW_3D":
            key = fm.active if model.view_of(context.scene, fm.active).image else \
                next(v.key for v in fm.views if v.image)
            bpy.ops.facematch.pin("INVOKE_DEFAULT", key=key)
        return {"FINISHED"}


class FACEMATCH_OT_reset(bpy.types.Operator):
    bl_idname = "facematch.reset"
    bl_label = "Reset All Views"
    bl_description = "Release every dot and return the head to its original shape"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        leave_pin_mode(context)
        fm = context.scene.facematch
        fm.pins_json, fm.contour_json, fm.state_json, fm.error = "", "", "", 0
        model.refit(context.scene)
        return {"FINISHED"}


class FACEMATCH_OT_bake(bpy.types.Operator):
    bl_idname = "facematch.bake"
    bl_label = "Create Texture"
    bl_description = "Project the aligned photos onto the head"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        leave_pin_mode(context)
        fm = context.scene.facematch
        if fm.target:
            fm.target.hide_set(False)
        if photos_missing(self, context.scene):
            return {"CANCELLED"}
        if context.window:
            context.window.cursor_set("WAIT")
        try:
            _, keys = bake.bake(context, int(fm.texture_size))
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")
        for area in context.screen.areas if context.screen else []:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.type = "MATERIAL"
        self.report({"INFO"}, f"Texture made from {len(keys)} photo(s)")
        return {"FINISHED"}


class FACEMATCH_OT_eye_auto(bpy.types.Operator):
    bl_idname = "facematch.eye_auto"
    bl_label = "Eye Colour From Photo"
    bl_description = "Go back to the eye colour seen in the front photo"

    def execute(self, context):
        scene = context.scene
        fm = scene.facematch
        fm.eye_picked = False
        if fm.target:
            head = model.Head(fm.target)
            pins, state = model.load(scene)
            colour = model.eye_colour(fm, eyes.from_photo(scene, head, head.deformed(pins, state), state))
            if bpy.data.images.get(eyes.IMAGE):
                eyes.update_image(colour)
        return {"FINISHED"}


FACE_IMAGE = "FaceMatchTexture"


def eye_path(path):
    base, ext = os.path.splitext(path)
    return base + "_eye" + ext


class FACEMATCH_OT_export(bpy.types.Operator):
    bl_idname = "facematch.export"
    bl_label = "Export Texture"
    bl_description = "Save the face texture as a PNG to edit elsewhere, with the eye texture beside it (name_eye.png)"

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.png", options={"HIDDEN"})
    check_existing: BoolProperty(default=True, options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return FACE_IMAGE in bpy.data.images

    def invoke(self, context, event):
        old = bpy.path.abspath(context.scene.facematch.export_path)
        folder = os.path.dirname(bpy.data.filepath) or os.path.expanduser("~")
        self.filepath = old or os.path.join(folder, "face_texture.png")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def check(self, context):
        path = bpy.path.ensure_ext(self.filepath, ".png")
        changed = path != self.filepath
        self.filepath = path
        return changed

    def execute(self, context):
        path = bpy.path.ensure_ext(bpy.path.abspath(self.filepath), ".png")
        saved = []
        for name, to in ((FACE_IMAGE, path), (eyes.IMAGE, eye_path(path))):
            image = bpy.data.images.get(name)
            if not image:
                continue
            copy = image.copy()                 # so that the scene's own image stays packed in the file
            try:
                copy.filepath_raw = to
                copy.file_format = "PNG"
                copy.save()
            except RuntimeError as e:
                self.report({"ERROR"}, f"Could not save {to}: {e}")
                return {"CANCELLED"}
            finally:
                bpy.data.images.remove(copy)
            saved.append(os.path.basename(to))
        context.scene.facematch.export_path = path
        self.report({"INFO"}, f"Saved {' and '.join(saved)} in {os.path.dirname(path)}")
        return {"FINISHED"}


class FACEMATCH_OT_reload(bpy.types.Operator):
    bl_idname = "facematch.reload"
    bl_label = "Load Edited Texture"
    bl_description = "Read the exported files again, with the changes made in another program"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.facematch.export_path) and FACE_IMAGE in bpy.data.images

    def execute(self, context):
        path = bpy.path.abspath(context.scene.facematch.export_path)
        done = []
        for name, source in ((FACE_IMAGE, path), (eyes.IMAGE, eye_path(path))):
            image = bpy.data.images.get(name)
            if not image or not os.path.isfile(source):
                continue
            try:
                edited = bpy.data.images.load(source, check_existing=False)
            except RuntimeError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            edited.colorspace_settings.name = "Non-Color"      # values as they are in the file
            size = tuple(edited.size)
            if not size[0] or not size[1]:
                bpy.data.images.remove(edited)
                self.report({"ERROR"}, f"Could not read {source}")
                return {"CANCELLED"}
            values = np.empty(size[0] * size[1] * 4, np.float32)
            edited.pixels.foreach_get(values)
            bpy.data.images.remove(edited)
            if tuple(image.size) != size:
                image.scale(*size)
            image.pixels.foreach_set(values)
            image.update()
            image.pack()
            done.append(os.path.basename(source))
        if not done:
            self.report({"ERROR"}, f"{path} is not there any more")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Loaded {' and '.join(done)}")
        return {"FINISHED"}


PANEL_ORDER = ("F", "L", "R", "45L", "45R")


class FACEMATCH_PT_panel(bpy.types.Panel):
    bl_label = "FaceMatch"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FaceMatch"

    def draw(self, context):
        layout = self.layout
        fm = context.scene.facematch
        pinning = pinmode.FACEMATCH_OT_pin.active is not None

        box = layout.box()
        box.label(text="1. Head")
        row = box.row(align=True)
        row.operator("facematch.head", text="Male", icon="ADD").kind = "male"
        row.operator("facematch.head", text="Female", icon="ADD").kind = "female"
        box.prop(fm, "target", text="")

        box = layout.box()
        box.label(text="2. Photos")
        box.operator("facematch.load", icon="FILE_FOLDER")
        box.prop(fm, "mirrored")

        box = layout.box()
        box.label(text="3. Align")
        row = box.row()
        row.scale_y = 1.6
        row.operator("facematch.align", icon="USER")
        pins, _ = model.load(context.scene)
        col = box.column(align=True)
        listed = sorted(zip(model.VIEWS, fm.views), key=lambda item: PANEL_ORDER.index(item[0][0]))
        for (key, label, _, _), v in listed:
            if not v.image:
                continue
            row = col.row(align=True)
            if key in ("45L", "45R"):
                label = f"{v.angle_degrees:g}° {'Left' if key == '45L' else 'Right'}"
            if pinning and fm.active == key:
                row.operator("facematch.exit", text="Back to 3D", icon="LOOP_BACK", depress=True)
            else:
                n = sum(key in p["obs"] for p in pins)
                sub = row.row(align=True)
                sub.enabled = v.camera is not None
                sub.operator("facematch.pin", text=f"{label}  ({n})", icon="PINNED" if n else "HIDE_OFF").key = key
            row.prop(v, "image", text="", icon_only=True)
            if pinning and fm.active == key and key in ("45L", "45R"):
                col.prop(v, "angle_degrees")
            if pinning and fm.active == key:
                col.prop(v, "pitch_degrees")
                col.prop(v, "roll_degrees")
            if pinning and fm.active == key and not any(key in p["obs"] for p in pins):
                col.prop(v, "fit_scale")
                row = col.row(align=True)
                row.prop(v, "fit_horizontal")
                row.prop(v, "fit_vertical")
        box.prop(fm, "pin_alignment")
        box.prop(fm, "wire_opacity")
        if any(p["obs"] for p in pins):
            box.label(text=f"Average miss: {fm.error:.2f}% of photo height")
            box.operator("facematch.reset", icon="TRASH")

        box = layout.box()
        box.label(text="4. Texture")
        box.prop(fm, "texture_size")
        box.row().prop(fm, "scalp", expand=True)
        box.operator("facematch.bake", icon="TEXTURE")
        row = box.row(align=True)
        row.prop(fm, "eye_color")
        if fm.eye_picked:
            row.operator("facematch.eye_auto", text="", icon="LOOP_BACK")
        if FACE_IMAGE in bpy.data.images:
            col = box.column(align=True)
            col.operator("facematch.export", text="Export Texture...", icon="EXPORT")
            if fm.export_path:
                col.operator("facematch.reload", icon="FILE_REFRESH")


classes = (FaceMatchView, FaceMatchSettings, FACEMATCH_OT_head, FACEMATCH_OT_load, FACEMATCH_OT_align,
           pinmode.FACEMATCH_OT_pin, pinmode.FACEMATCH_OT_exit, FACEMATCH_OT_reset, FACEMATCH_OT_bake,
           FACEMATCH_OT_eye_auto, FACEMATCH_OT_export, FACEMATCH_OT_reload,
           FACEMATCH_PT_panel)


@bpy.app.handlers.persistent
def _on_load(*_):
    pinmode.FACEMATCH_OT_pin.active = None
    for scene in bpy.data.scenes:
        ensure_views(scene)
        fm = scene.facematch
        if fm.pinning:                      # the file was saved while pinning: show things again
            fm.pinning = False
            for layer in scene.view_layers:
                for o in [fm.target] + [v.camera for v in fm.views]:
                    if o and o.name in layer.objects:
                        o.hide_set(False, view_layer=layer)
    return None


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.facematch = PointerProperty(type=FaceMatchSettings)
    bpy.app.handlers.load_post.append(_on_load)
    bpy.app.timers.register(_on_load, first_interval=0.1)


def unregister():
    bpy.app.handlers.load_post.remove(_on_load)
    del bpy.types.Scene.facematch
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
