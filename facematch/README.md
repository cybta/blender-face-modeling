# FaceMatch

Blender add-on (4.2+): fit a character's head to reference photos and create a face texture.

## Install

Edit > Preferences > Get Extensions > (top-right menu) > Install from Disk > `dist/facematch-0.8.2.zip`.
The panel is in the 3D view sidebar (press N) under **FaceMatch**.

## Use

1. **Male** or **Female** adds a body with 85 predefined anchors.
2. **Load Photos**: up to five (front, both sides, both 45° views). File names do not matter.
   Tick **Photos are mirrored** for selfies in which text reads backwards.
3. **Auto Align** finds the face in every photo, sorts the photos by direction, sizes and places them
   on the head, and sets the anchors it recognises. It also traces the outline of the face against the
   backdrop: forehead, nose, lips, chin and the back of the head in the side photos, cheeks, jaw and ears
   in the others. The skull is placed a little inside the outline of short hair.
4. Click a view to fine-tune it:
   - set **Angle from Front** for a three-quarter view. Each photo also has **Pitch** (positive looks
     down at the face) and **Roll** (positive tilts the projected head clockwise). Start at zero
     and adjust only the axes that look off. The pins refine this initial camera orientation.
   - red dot: placed; drag it to correct it
   - light blue dot: predefined but not placed yet; drag it onto the photo to use it
   - click anywhere else on the head to add an extra pin
   - right-click releases a dot, Ctrl/Cmd+Z undoes, Tab hides the wireframe, Esc returns to 3D
   - scroll to zoom, Shift + middle mouse to pan
5. Choose **Shaved** (clean scalp, ready for a hair object) or **From photos** under Texture, then press
   **Create Texture**. The eyes get their own texture: the iris colour is read from the front photo, and
   **Eye colour** changes it at any time (the arrow beside it goes back to the photo).
6. **Export Texture** saves the face as a PNG, and the eyes beside it as `name_eye.png`, for editing in another
   program. Save over the same files, then press **Load Edited Texture**. Pressing Create Texture, or changing
   the eye colour, repaints the texture in Blender; the exported files are left alone, so they can be loaded again.

Each photo has its own set of dots, only where the spot can be recognised from that angle. The front photo has
the outline of the ears, the jaw and the middle of the eyelids; the side photos have the ear rim, the top and back
of the head, the back of the neck, the throat (the corner under the chin), the front of the neck and the front edge
of the eyelid. The dot in the middle of the throat is one point shared by both side photos: move it in either one. The front photo decides width and height,
the side photos depth. Where two photos disagree by a few millimetres, the wireframe and the texture are
adjusted in each photo separately, so work done in one does not spoil the others.

Left and right eyes, ears and mouth corners are kept at nearly the same depth, and the skull symmetrical.

The dots on the ridge of the nose count for its line, not for their height: nothing marks that on a face.
If the .blend or the photos are moved, FaceMatch looks for the photos near the .blend.

Dots on the nose and ears shape only a small area around them. Everywhere else a dot moves the face more broadly.
The ridge of the nose has seven dots from root to tip, best adjusted in the side views; each ear rim has six.

Auto Align can be pressed again at any time: dots you moved by hand stay where you put them.
The eyeballs are never stretched or turned: they stay round, look straight ahead and move with the eyelids.
The new shape is stored in a `FaceMatch` shape key, so the original mesh is kept.

## Limits

- Auto Align uses the face detector built into macOS and works on the two built-in bodies. It runs offline.
  On other systems Auto Align opens the photo for manual fitting. Before placing dots, use
  **Fit Scale**, **Horizontal**, and **Vertical** in the FaceMatch sidebar to line up the wireframe.
  These controls adjust the camera framing and keep the photo at its original resolution.
- The ear rim in the side photos is not detected. The skull under long or thick hair is a guess: drag its dots. Tracing the outline needs a plain backdrop.
- Areas no photo shows (top and back of the head) get plain skin colour. Hair is painted on, not modelled.
- The photo backdrop should be plain and light.

## Rebuilding the bundled files

- `python3 tools/build_data.py` rebuilds `data/` from `characters/*.obj` (needs numpy).
- `tools/facedetect.swift` is the source of `bin/facedetect`.
