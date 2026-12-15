# VFX Tracker: planar tracking and image insertion

Computer Vision project (MScT XCin, École polytechnique / ENS Louis-Lumière).

You select a surface in a video (poster, screen, wall, sign, book cover…), the program tracks it frame by
frame, and you can insert an image that follows its motion, including in perspective (*corner pin*), like
the trackers of compositing software (After Effects, Mocha, Nuke).

**Classical methods only** (no deep learning): Shi-Tomasi points, Lucas-Kanade optical flow, RANSAC,
homographies, SIFT descriptors. Everything is in OpenCV; the pipeline and the checks are written in `tracker.py`.

---

## Installation

Python 3.9 or later. In a terminal, inside the project folder:

**Mac**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Each time you open a new terminal, only repeat the `activate` line.
In VS Code: `Cmd/Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`.

## Usage: interface

```bash
python app.py                                  # or: python app.py samples/sample_video.mp4
```

(The interface labels are in French; the English meaning is given in parentheses.)

1. **Open a video** (`Ouvrir une vidéo`), then move (slider, arrow keys) to a frame where the surface is
   clearly visible.
2. **Define the zone** directly on the image:
   - drag to draw a rectangle;
   - drag a corner to adjust it (any quadrilateral: this is the *corner pin*);
   - drag the inside to move it.

   This frame becomes the **reference frame**. Choose a **flat**, **textured** zone (the tracking relies on
   image details: a uniform surface cannot be tracked).
3. **Tracking**: `Avant ►►` (forward, to the end) and `◄◄ Arrière` (backward, to the start), from the
   reference frame. The display follows the progress live; `Stop` interrupts. The outline is green when the
   tracking is reliable and red ("Perdu", lost) when the object can no longer be found (hidden, out of the
   frame…).
4. **Insertion**: open an image (PNG, with transparency if you like), then choose:
   - *Corner pin*: the image is mapped onto the 4 corners of the zone;
   - *Taille fixe* (fixed size): the image keeps its proportions and size (*Taille* slider), centred on the
     zone;
   - *Mouvement appliqué* (applied motion): Position / Position + rotation + scale / Perspective;
   - Opacity, and "hide the image if the tracking is lost" (*Masquer l'image si le suivi est perdu*).
5. **Play** to check, then **export the video** (full resolution; without an inserted image, the tracking
   outline is drawn) and/or **export the data** (CSV + `.npy` homographies).

Shortcuts: `Space` play/pause, `←` `→` previous/next frame, `Home` `End`.

To change the zone after a tracking run: go back to the reference frame (or use "Clear the tracking",
*Effacer le suivi*).

---

## Usage: command line

Same engine as the interface. Coordinates are in pixels of the original video; the tracking starts at
`--frame` and goes in both directions.

```bash
# rectangle x y width height, tracking outline drawn in the output video
python track.py samples/sample_video.mp4 --rect 470 260 340 200

# corner pin: 4 corners in contour order, image mapped onto the surface
python track.py samples/sample_video.mp4 --corners 414 173 868 169 837 474 444 475 --overlay samples/sample_replacement.png

# fixed-size image (50%) that follows position + rotation + scale, zone defined at frame 100
python track.py samples/sample_video.mp4 --frame 100 --overlay samples/sample_sticker.png --mode follow --scale 50 --motion similarity

python track.py -h        # all options
```

Without `--rect` or `--corners`, a window lets you draw the zone with the mouse.
Outputs: `<video>_tracked.mp4`, `<video>_track.csv` and `<video>_track.npy`.

**Exported data (CSV)**: for each frame, the status (`ok` / `perdu`, i.e. lost), the 4 tracked corners
(`x1 y1` … `x4 y4`), the centre, the rotation (degrees) and the scale of the zone, in pixels of the
original video: everything needed to redo the insertion in another application (After Effects, Blender,
Nuke). The `.npy` file contains the 3×3 homographies (reference → frame), `NaN` if the frame was not
tracked.

---

## Files

| File | Role |
|---|---|
| `tracker.py` | **the core of the project**: the tracker (`PlanarTracker`) and the geometric tools |
| `compositing.py` | image insertion (corner pin / fixed size), drawing of the outline |
| `video.py` | video loading, tracking session, video and data exports |
| `app.py` | graphical interface (Tkinter) |
| `track.py` | command line |
| `samples/` | test video and images |

---

## How it works

For each frame, the tracker estimates the **homography** H (a 3×3 matrix) that maps the coordinates of the
reference frame to the current frame. A homography is the **exact** model of the apparent motion of a flat
surface filmed by a camera, whatever the motion of the camera or of the surface: this is why we speak of
*planar tracking*. The 4 tracked corners are simply H applied to the corners of the zone.

```
 frame t-1 ──(1) KLT optical flow──► frame t
                    │  RANSAC: motion between the two frames
                    ▼
            predicted H
                    │
 reference image ──warped by the predicted H──► (2) re-alignment on frame t
                                                    normalised lighting, KLT,
                                                    RANSAC from the reference
                    │
                    ▼
     (3) checks: enough points found again? plausible shape?
                 how much of the surface is visible?
            │ yes                                  │ no
            ▼                                      ▼
            H                                    LOST ──► (4) SIFT re-detection in the whole
                                                             image, at every frame,
                                                             until the surface is found again
```

**0. Initialisation.** In the zone, we detect up to 300 points of interest (Shi-Tomasi corners, refined to
sub-pixel accuracy), **spread over a grid**: a homography computed from points that are all clustered in
one corner would be very imprecise at the opposite corners. We also compute the SIFT descriptors of the
zone, which will be used to find it again if it is lost.

**1. Prediction (frame to frame).** The points are tracked from the previous frame to the current frame by
**pyramidal Lucas-Kanade** optical flow (KLT). Two classical precautions:
- a **constant-velocity model** (the motion of the previous frame repeats) is used as a starting point,
  which makes it possible to track fast motions;
- a **forward-backward check**: each point is tracked from t-1 to t and then from t back to t-1; if it does
  not come back to within one pixel of its start, it is discarded.

The motion between the two frames is estimated with **RANSAC**, which rejects outliers (reflections,
objects passing in front…). Composed with the previous transformation, it gives a predicted H.

**2. Re-alignment on the reference (anti-drift).** If we relied on step 1 alone, small errors would add up
from one frame to the next (drift). We therefore warp the **reference image** with the predicted H: it then
looks like the surface in the current frame. The KLT re-aligns each point between this image and the
current frame, then RANSAC re-estimates H **directly from the reference positions**. The error no longer
accumulates, and a point that was hidden and then reappears is found again automatically. Two important
details:
- before the comparison, both images are **locally normalised** (we subtract the local mean and divide by
  the local standard deviation): the re-alignment works even if the brightness has changed a lot since the
  reference (exposure, passing shadow);
- the RANSAC threshold is strict (1.5 px), because these correspondences are very precise: points slightly
  "dragged" by an object passing in front are rejected.

**3. Checks.** An estimate is accepted only if:
- at least 20% of the points that should be visible are found again consistently (otherwise the surface is
  probably hidden, and it is better to declare it lost than to give a wrong position);
- the resulting shape is plausible: convex quadrilateral, not flipped, no sudden change of size from one
  frame to the next.

If the points found again cover only a small part of the surface (strong occlusion, exit from the frame),
the 8 parameters of the homography are no longer well determined: a simpler model is then estimated
(affine, then similarity, then translation) **on top of the perspective that is already known**.

**4. Re-detection.** When the surface is lost, it is searched for in the whole image at every frame:
matching of the zone's **SIFT** descriptors with those of the image (Lowe's ratio test), then a homography
by RANSAC. The approximate result is refined by step 2 before being accepted.

**Applied motion type.** The tracking always estimates the full homography; choosing "Position" or
"Position + rotation + scale" only **reduces what is applied to the inserted image** (position of the
centre of the zone; rotation of its horizontal axis; scale = square root of the area ratio), like the
tracking types of After Effects.

**Insertion.** The image is warped with `cv2.warpPerspective` in **premultiplied alpha** (otherwise
interpolation creates a dark fringe at the edge of transparent PNGs), from a reduced version when it is
displayed much smaller than its original size (*mip-mapping*, against aliasing).

**Working resolution.** The video is kept in memory at 720p maximum (less if it is long): navigation,
tracking and preview are instantaneous. The export re-reads the original video and converts the
homographies to full resolution ("proxy tracking").

---
## Known limitations

- **Flat surfaces.** For a 3D object that rotates on itself (face, car), the homography is only an
  approximation: the re-alignment on the reference eventually fails and the tracking continues frame to
  frame, with possible drift.
- **What passes in front is not masked**: the inserted image is still drawn on top (an occlusion mask of
  the occluding object would be needed). When the surface is entirely hidden, the image is hidden
  (option).
- **Very strong zoom** (×4 and more relative to the reference): the reference image contains less detail
  than the current frame, so the precision decreases (≈ 0.5 px instead of 0.1 px). Choose as the
  reference a frame where the surface is large.
- **Precision on easy cases**: the lighting normalisation and the checks make the tracking much more
  robust, at the cost of a few tenths of a pixel at the 95th percentile on some scenes compared with the
  previous version (invisible to the eye).
- **Speed**: 50 to 250 images/s at 720p depending on the scene; the SIFT re-detection (only when the
  surface is lost) costs 30 to 100 ms per frame.
- **Memory**: the video is kept in memory (720p max, automatically reduced if the video is long).
- **Export**: `.mp4` video (MPEG-4 codec, playable in VLC/QuickTime), **without sound**.

## Ideas for future work

- Occlusion mask (segmentation) so that the inserted image passes behind what hides it.
- Several reference images (*keyframes*) for very large changes of scale or angle.
- 3D camera tracking (essential matrix, triangulation, PnP) to insert 3D objects into the scene.
