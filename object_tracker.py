"""
Étape 1 : object tracker 2D.

Principe : on détecte des points (Shi-Tomasi) dans la ROI, on les suit avec
Lucas-Kanade pyramidal, on rejette les mauvais points (erreur forward-backward
puis RANSAC) et on estime à chaque frame une similarité (translation + rotation
+ échelle). La transformation cumulée T (3x3) envoie la ROI initiale vers sa
position courante : on s'en sert pour coller un effet sur l'objet.

Usage :
    python object_tracker.py video.mp4                      # ROI choisie à la souris
    python object_tracker.py video.mp4 --overlay logo.png   # image collée sur l'objet
    python object_tracker.py video.mp4 --roi 300 200 120 90 --no-display

cd "/Users/francoisgerbeau/Documents/Cours/9 - M1 XCin/Computer Vision/projet"
source .venv/bin/activate
python object_tracker.py video3.mov --overlay pascal.jpg --scale 0.3                                                    

"""
import argparse

import cv2
import numpy as np

LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)
FEATURE_PARAMS = dict(maxCorners=200, qualityLevel=0.01, minDistance=7, blockSize=7)


class ObjectTracker:
    def __init__(self, min_points=20, fb_thresh=1.0, ransac_thresh=3.0):
        self.min_points = min_points      # en dessous : on re-détecte des points
        self.fb_thresh = fb_thresh        # erreur forward-backward max (pixels)
        self.ransac_thresh = ransac_thresh
        self.T = np.eye(3)                # transformation ROI initiale -> frame courante
        self.lost = False

    # ---------- initialisation ----------
    def init(self, frame, roi):
        x, y, w, h = roi
        self.roi = roi
        self.ref_corners = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.T = np.eye(3)
        self.pts = self._detect(self.gray, self.ref_corners)

    def _detect(self, gray, corners):
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, corners.astype(np.int32), 255)
        pts = cv2.goodFeaturesToTrack(gray, mask=mask, **FEATURE_PARAMS)
        if pts is None:
            return np.empty((0, 1, 2), np.float32)
        return pts.astype(np.float32)

    # ---------- état courant ----------
    def corners(self):
        c = self.ref_corners.reshape(-1, 1, 2)
        return cv2.perspectiveTransform(c, self.T).reshape(-1, 2)

    # ---------- mise à jour ----------
    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ok = False

        if len(self.pts) >= 3:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.pts, None, **LK_PARAMS)
            back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, nxt, None, **LK_PARAMS)
            fb_err = np.linalg.norm(self.pts - back, axis=2).ravel()
            good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb_err < self.fb_thresh)
            p0, p1 = self.pts[good], nxt[good]

            if len(p0) >= 3:
                A, inliers = cv2.estimateAffinePartial2D(
                    p0, p1, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_thresh
                )
                if A is not None:
                    self.T = np.vstack([A, [0, 0, 1]]) @ self.T
                    self.pts = p1[inliers.ravel() == 1]
                    ok = True

        self.lost = not ok
        if not ok:
            self.pts = np.empty((0, 1, 2), np.float32)

        # Pas assez de points : on en re-détecte dans la ROI courante
        if len(self.pts) < self.min_points:
            new_pts = self._detect(gray, self.corners())
            if len(new_pts) > 0:
                self.pts = new_pts
                self.lost = False

        self.gray = gray
        return self.T


# ---------- effets ----------
def draw_overlay(frame, T, roi, overlay=None, scale=1.0, anchor="center"):
    """Colle `overlay` à sa taille d'origine (x `scale`) ancré sur la ROI.
    anchor : "center" (centre de la ROI) ou "topleft" (coin haut-gauche de la ROI)."""
    x, y, w, h = roi
    H, W = frame.shape[:2]
    out = frame.copy()

    if overlay is None:
        cv2.putText(out, "TRACKED", (int(x), int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        corners = cv2.perspectiveTransform(
            np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).reshape(-1, 1, 2), T
        )
        cv2.polylines(out, [corners.astype(np.int32)], True, (0, 255, 0), 2)
        return out

    ov = overlay
    if scale != 1.0:
        ov = cv2.resize(ov, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    oh, ow = ov.shape[:2]

    if ov.shape[2] == 4:
        alpha = ov[:, :, 3:4].astype(np.float32) / 255.0
        ov = ov[:, :, :3]
    else:
        alpha = np.ones((oh, ow, 1), np.float32)

    # position de l'overlay dans la frame initiale
    if anchor == "center":
        ox, oy = x + w / 2 - ow / 2, y + h / 2 - oh / 2
    else:
        ox, oy = x, y

    shift = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], np.float64)
    M = T @ shift
    warped = cv2.warpPerspective(ov, M, (W, H))
    warped_a = cv2.warpPerspective(alpha, M, (W, H))
    if warped_a.ndim == 2:
        warped_a = warped_a[:, :, None]
    return (warped_a * warped + (1 - warped_a) * out).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--overlay", help="image (png avec alpha possible) à coller sur l'objet")
    ap.add_argument("--out", default="tracked.mp4")
    ap.add_argument("--transforms", default="transforms.npy", help="sauvegarde des T par frame")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0, help="facteur d'échelle de l'overlay (1 = taille native)")
    ap.add_argument("--anchor", choices=["center", "topleft"], default="center")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Impossible de lire la vidéo")

    roi = tuple(args.roi) if args.roi else cv2.selectROI("Choisis l'objet", frame, False)
    cv2.destroyAllWindows()
    overlay = cv2.imread(args.overlay, cv2.IMREAD_UNCHANGED) if args.overlay else None

    tracker = ObjectTracker()
    tracker.init(frame, roi)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    H, W = frame.shape[:2]
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    transforms = [np.eye(3)]
    writer.write(draw_overlay(frame, tracker.T, roi, overlay, args.scale, args.anchor))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        T = tracker.update(frame)
        transforms.append(T.copy())
        vis = draw_overlay(frame, T, roi, overlay, args.scale, args.anchor)
        if tracker.lost:
            cv2.putText(vis, "LOST", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        writer.write(vis)

        if not args.no_display:
            for p in tracker.pts.reshape(-1, 2):
                cv2.circle(vis, tuple(int(v) for v in p), 2, (0, 255, 255), -1)
            cv2.imshow("tracking", vis)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    np.save(args.transforms, np.array(transforms))
    print(f"{len(transforms)} frames traitées -> {args.out}, {args.transforms}")


if __name__ == "__main__":
    main()