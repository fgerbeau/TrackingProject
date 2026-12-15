"""
Core of the project: planar tracking of an area in a video (“planar tracker”).

The user defines an area (quadrilateral) on a reference frame. For
each new frame, the homography H (3x3) is estimated, which maps the
coordinates from the reference frame to the current frame.

Pipeline (standard methods, all available in OpenCV):

0. Initialization 
1. Prediction 
2. Correction based on the reference (anti-drift) 
3. Checks: sufficient consistent points, plausible shape, and a simpler model (affine, similarity, translation) 
4. Lost object: re-detection throughout the entire image 
"""
import cv2
import numpy as np

LK_PARAMS = dict(
    winSize=(21, 21),
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)

# types of motion applied to the overlay (as in compositing software)
MOTION_TYPES = {
    "position": "Position",
    "similarity": "Position + rotation + échelle",
    "perspective": "Perspective (corner pin)",
}


# ----------------------------------------------------------------------------
# Geometric tools
# ----------------------------------------------------------------------------
def project(H, pts):
    """Apply the 3x3 H transformation to the points (N, 2)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def signed_area(poly):
    """Signed area of a polygon; the sign indicates the orientation."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def is_convex(quad):
    q = np.asarray(quad, np.float64)
    a, b, c = q, np.roll(q, -1, 0), np.roll(q, -2, 0)
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - b[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - b[:, 0])
    return bool(np.all(cross > 0) or np.all(cross < 0))


def translation(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], np.float64)


def fit_model(model, src, dst, thresh):
    """RANSAC estimation of the src -> dst transformation.
    model: “perspective” (homography, 8 parameters), ‘affine’ (6), “similarity” (4)
            or “translation” (2).
    Returns (H 3x3, Boolean mask of inliers) or (None, None)."""
    src = np.asarray(src, np.float32).reshape(-1, 2)
    dst = np.asarray(dst, np.float32).reshape(-1, 2)
    if len(src) < {"perspective": 5, "affine": 4, "similarity": 3, "translation": 2}[model]:
        return None, None
    if model == "perspective":
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, thresh, maxIters=2000, confidence=0.995)
    elif model == "translation":
        d = dst.astype(np.float64) - src
        votes = (np.linalg.norm(d[None, :, :] - d[:, None, :], axis=2) < thresh).sum(1)
        mask = np.linalg.norm(d - d[np.argmax(votes)], axis=1) < thresh
        H = translation(*d[mask].mean(0))
    else:
        fit = cv2.estimateAffine2D if model == "affine" else cv2.estimateAffinePartial2D
        A, mask = fit(src, dst, method=cv2.RANSAC, ransacReprojThreshold=thresh, maxIters=2000, confidence=0.995)
        H = None if A is None else np.vstack([A, [0, 0, 1]])
    if H is None or mask is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        return None, None
    return np.asarray(H, np.float64) / H[2, 2], mask.ravel().astype(bool)


def detect_features(gray, mask, max_points=300, grid=8):
    """Shi-Tomasi points in `mask`, distributed on a grid to cover
    the entire area (a homography estimated using points all clustered in
    one corner is very imprecise at the opposite corners)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.empty((0, 2), np.float32)
    min_dist = max(4.0, 0.5 * np.sqrt(len(xs) / max_points))
    cand = cv2.goodFeaturesToTrack(gray, maxCorners=max_points * 4, qualityLevel=0.005,
                                   minDistance=min_dist, blockSize=7, mask=mask)
    if cand is None:
        return np.empty((0, 2), np.float32)
    cand = cand.reshape(-1, 2)     # sorted from best to worst
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    cx = np.minimum(((cand[:, 0] - x0) / (x1 - x0) * grid).astype(int), grid - 1)
    cy = np.minimum(((cand[:, 1] - y0) / (y1 - y0) * grid).astype(int), grid - 1)
    per_cell = int(np.ceil(max_points / grid ** 2)) + 1
    count = np.zeros((grid, grid), int)
    keep = []
    for i, (a, b) in enumerate(zip(cx, cy)):
        if count[b, a] < per_cell:
            count[b, a] += 1
            keep.append(i)
    pts = cand[keep][:max_points].reshape(-1, 1, 2).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01)
    return cv2.cornerSubPix(gray, pts, (3, 3), (-1, -1), crit).reshape(-1, 2)


def to_gray(frame):
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def normalize_lighting(gray, size=31):
    """Local normalization of the lighting."""
    f = gray.astype(np.float32)
    d = f - cv2.blur(f, (size, size))
    var = cv2.blur(d * d, (size, size))
    sd = np.sqrt(np.maximum(var, 0))
    return np.clip(128 + 40 * d / (sd + 2.0), 0, 255).astype(np.uint8)


def constrain_motion(H, ref_quad, motion="perspective"):
    """Transformation to apply to the inlay based on the selected type of motion.

    position    : translation of the area's center
    similarity  : position of the center + rotation around the area's horizontal axis
                  + scale (square root of the area ratio)
    perspective : the complete homography (corner pin)"""
    if motion == "perspective":
        return H
    q = np.asarray(ref_quad, np.float64)
    c = q.mean(0)
    c2 = project(H, [c])[0]
    if motion == "position":
        return translation(*(c2 - c))
    left, right = (q[0] + q[3]) / 2, (q[1] + q[2]) / 2
    l2, r2 = project(H, [left, right])
    ang = np.arctan2(*(r2 - l2)[::-1]) - np.arctan2(*(right - left)[::-1])
    s = np.sqrt(abs(signed_area(project(H, q))) / abs(signed_area(q)))
    R = np.array([[s * np.cos(ang), -s * np.sin(ang), 0], [s * np.sin(ang), s * np.cos(ang), 0], [0, 0, 1]])
    return translation(*c2) @ R @ translation(*(-c))


# ----------------------------------------------------------------------------
# Tracker
# ----------------------------------------------------------------------------
class PlanarTracker:
    """Tracks an area (4 corners) of a reference frame as the frames progress."""

    def __init__(self, max_points=300, ransac_thresh=3.0, ref_thresh=1.5, fb_thresh=1.0):
        self.max_points = max_points
        self.ransac_thresh = ransac_thresh
        self.ref_thresh = ref_thresh 
        self.fb_thresh = fb_thresh   

    # ---------- initialisation ----------
    def start(self, frame, quad):
        gray = to_gray(frame)
        quad = np.asarray(quad, np.float64).reshape(4, 2)
        if not is_convex(quad) or abs(signed_area(quad)) < 100:
            raise ValueError("La zone doit être un quadrilatère convexe d'au moins 10x10 pixels.")
        self.ref_quad = quad
        self.ref_area = abs(signed_area(quad))
        self.ref_orientation = np.sign(signed_area(quad))

        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
        inner = cv2.erode(mask, np.ones((5, 5), np.uint8))   
        self.ref_pts = detect_features(gray, inner, self.max_points)
        n = len(self.ref_pts)
        self.min_inliers = max(8, min(12, n // 4))
        if n < self.min_inliers:
            raise ValueError(f"Seulement {n} points d'intérêt dans la zone : choisis une zone plus texturée.")

        # Reference image pyramid: To scale down the reference to a
        # much smaller version, we start with a reduced level (anti-aliasing)
        self.ref_pyr = [gray]
        for _ in range(3):
            self.ref_pyr.append(cv2.pyrDown(self.ref_pyr[-1]))

        self._init_redetection(gray, mask)

        # current state
        self.H = np.eye(3)
        self.D = np.eye(3)     # motion in the last frame (constant speed)
        self.prev_gray = gray
        self.track_idx = np.arange(n)       # index of tracked reference points
        self.track_pos = self.ref_pts.astype(np.float32).copy()   # current positions
        self.ok = True
        self.n_inliers = n
        self.source = "reference" # step that provided the estimate (display/analysis)
        return n

    def _init_redetection(self, gray, mask):
        """Descripteurs SIFT de la zone, pour retrouver l'objet après une perte."""
        try:
            self.det = cv2.SIFT_create()
            norm = cv2.NORM_L2
        except AttributeError:   # anciennes versions d'OpenCV sans SIFT
            self.det = cv2.ORB_create(5000)
            norm = cv2.NORM_HAMMING
        self.matcher = cv2.BFMatcher(norm)
        
        ys, xs = np.nonzero(mask)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        kp, des = self.det.detectAndCompute(gray[y0:y1, x0:x1], mask[y0:y1, x0:x1])
        self.ref_kp = np.float32([k.pt for k in kp]) + [x0, y0] if kp else np.empty((0, 2), np.float32)
        self.ref_des = des

    def corners(self, H=None):
        return project(self.H if H is None else H, self.ref_quad)

    # ---------- update ----------
    def update(self, frame):
        gray = to_gray(frame)
        H_prev = self.H

        if self.ok:
            H_pred = self.D @ H_prev
            s1 = self._track_frame_to_frame(gray)    # 1) prediction
            s2 = self._align_to_reference(gray, s1[0] if s1 else H_pred)   # 2) correction
            if self._valid(s2, H_prev, self.MIN_RATIO_REF):
                self._accept(s2, "reference")
            elif self._valid(s1, H_prev, self.MIN_RATIO_KLT):
                self._accept(s1, "frame-to-frame")
            else:
                self._lose()
        else:
            # lost: first where it was last seen, otherwise throughout the entire image
            s2 = self._align_to_reference(gray, H_prev)
            if not self._valid(s2, None, self.MIN_RATIO_REF):
                H_found = self._redetect(gray)
                s2 = None if H_found is None else self._align_to_reference(gray, H_found)
                for _ in range(2):      # The SIFT estimate is approximate: we refine it
                    if s2 is not None:
                        s2 = self._align_to_reference(gray, s2[0]) or s2
            if self._valid(s2, None, self.MIN_RATIO_REF):
                self._accept(s2, "re-detection")

        if self.ok:
            # constant-speed model: we assume that the motion of this
            # frame repeats in the next one (used to initialize the KLT)
            D = np.eye(3)
            if self.source != "re-detection":
                D = self.H @ np.linalg.inv(H_prev)
                D /= D[2, 2]
            self.D = D if self._plausible(D @ self.H, self.H) else np.eye(3)
        self.prev_gray = gray
        return self.H.copy(), self.ok

    # Minimum percentage of expected points that must be found and consistent.
    # If the percentage is lower, the object is likely hidden: it's better to report it as lost
    # than to provide an incorrect location.
    MIN_RATIO_REF = 0.2 
    MIN_RATIO_KLT = 0.3     

    def _valid(self, state, H_prev, min_ratio):
        return state is not None and state[3] >= min_ratio and self._plausible(state[0], H_prev)

    def _accept(self, state, source):
        self.H, self.track_idx, pos, _ = state
        self.track_pos = pos.astype(np.float32)
        self.n_inliers = len(self.track_idx)
        self.ok = True
        self.source = source

    def _lose(self):
        self.ok = False
        self.n_inliers = 0
        self.D = np.eye(3)
        self.source = "lost"
        self.track_idx = np.empty(0, int)
        self.track_pos = np.empty((0, 2), np.float32)

    # ---------- step 1 : KLT frame à frame ----------
    def _track_frame_to_frame(self, gray):
        if len(self.track_idx) < self.min_inliers:
            return None
        p0 = self.track_pos.reshape(-1, 1, 2)
        guess = project(self.D, self.track_pos).astype(np.float32).reshape(-1, 1, 2)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, guess, maxLevel=4,
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK_PARAMS)
        guess_back = project(np.linalg.inv(self.D), p1.reshape(-1, 2)).astype(np.float32).reshape(-1, 1, 2)
        p0b, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, guess_back, maxLevel=4,
                                                flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK_PARAMS)
        fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb < self.fb_thresh)
        # motion between the two frames, composed with the previous transformation
        return self._estimate(self.track_idx[good], self.track_pos[good], p1.reshape(-1, 2)[good],
                              H_base=self.H, n_tested=len(self.track_idx))

    # ---------- Step 2: Alignment with the reference image ----------
    def _align_to_reference(self, gray, H0):
        h, w = gray.shape
        quad = project(H0, self.ref_quad)
        if not np.all(np.isfinite(quad)):
            return None
        x0, y0 = np.floor(quad.min(0)).astype(int) - 16
        x1, y1 = np.ceil(quad.max(0)).astype(int) + 16
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None

        # reference pyramid level adapted to the current scale
        c = self.ref_quad.mean(0)
        J = project(H0, [c, c + [1, 0], c + [0, 1]])
        (ax, ay), (bx, by) = J[1] - J[0], J[2] - J[0]
        scale = np.sqrt(abs(ax * by - ay * bx))           # local expansion
        level = int(np.clip(np.floor(np.log2(1.0 / max(scale, 1e-6)) + 0.2), 0, 3))
        A = np.diag([2.0 ** level, 2.0 ** level, 1.0]) 
        T = translation(-x0, -y0)
        warped = cv2.warpPerspective(self.ref_pyr[level], T @ H0 @ A, (x1 - x0, y1 - y0),
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # The reference image and the current frame may have very
        # different lighting conditions: we compare normalized images
        warped = normalize_lighting(warped)
        crop = normalize_lighting(gray[y0:y1, x0:x1])

        pred = project(T @ H0, self.ref_pts)
        inside = ((pred[:, 0] >= 2) & (pred[:, 0] < x1 - x0 - 2) &
                  (pred[:, 1] >= 2) & (pred[:, 1] < y1 - y0 - 2))
        idx = np.nonzero(inside)[0]
        if len(idx) < self.min_inliers:
            return None
        p = pred[idx].astype(np.float32).reshape(-1, 1, 2)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(warped, crop, p, p.copy(), maxLevel=3,
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK_PARAMS)
        pb, st_b, _ = cv2.calcOpticalFlowPyrLK(crop, warped, p1, p.copy(), maxLevel=3,
                                               flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK_PARAMS)
        fb = np.linalg.norm((p - pb).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb < self.fb_thresh)
        n_tested = len(idx)
        idx = idx[good]
        pos = p1.reshape(-1, 2)[good] + [x0, y0]
        return self._estimate(idx, self.ref_pts[idx], pos, H_base=np.eye(3), prior=H0, n_tested=n_tested,
                              thresh=self.ref_thresh)

    # ---------- robust estimation ----------
    # model used based on the proportion of the area covered by the detected points
    COVERAGE_MODELS = ((0.15, "perspective"), (0.05, "affine"), (0.01, "similarity"), (0.0, "translation"))

    def _estimate(self, idx, src, dst, H_base, prior=None, n_tested=None, thresh=None):
        """RANSAC on src -> dst correspondences; returns (M @ H_base, indices,
        positions, proportion of tested points that are consistent)."""
        n_tested = len(idx) if n_tested is None else n_tested
        thresh = self.ransac_thresh if thresh is None else thresh
        if len(idx) < self.min_inliers:
            return None
        M, inl = fit_model("perspective", src, dst, thresh)
        if M is None or inl.sum() < self.min_inliers:
            return None
        idx, src, dst = idx[inl], src[inl], dst[inl]
        H = M @ H_base

        hull = cv2.convexHull(self.ref_pts[idx].astype(np.float32)).reshape(-1, 2)
        coverage = abs(signed_area(hull)) / self.ref_area if len(hull) >= 3 else 0.0
        model = next(m for c, m in self.COVERAGE_MODELS if coverage >= c)
        if model != "perspective":
            P = np.eye(3) if prior is None else prior
            S, inl2 = fit_model(model, project(P, src), dst, thresh)
            if S is None or inl2.sum() < self.min_inliers:
                return None
            H = S @ P @ H_base
            idx, dst = idx[inl2], dst[inl2]
        return H / H[2, 2], idx, dst, len(idx) / max(n_tested, 1)

    def _plausible(self, H, H_prev):
        """Geometric guardrail: corners in front of the camera, convex shape with the same
        orientation, reasonable size, and no abrupt changes in size."""
        if not np.all(np.isfinite(H)):
            return False
        # 3rd homogeneous coordinate of the corners: it must have the same sign for all
        # 4 corners (otherwise the horizon line of the plane crosses the region). The sign
        # itself does not matter: a homography is up to a factor.
        w = np.hstack([self.ref_quad, np.ones((4, 1))]) @ H[2]
        if not (np.all(w > 1e-9) or np.all(w < -1e-9)):
            return False
        q = project(H, self.ref_quad)
        a = signed_area(q)
        if np.sign(a) != self.ref_orientation or abs(a) < 25 or not is_convex(q):
            return False
        if H_prev is not None:
            ratio = abs(a) / abs(signed_area(project(H_prev, self.ref_quad)))
            if not 0.5 < ratio < 2.0:
                return False
        return True

    # ---------- Step 4: Redetection after a loss ----------
    def _redetect(self, gray):
        """Cherche la zone dans toute l'image : appariement de descripteurs SIFT
        (test du rapport de Lowe) puis homographie par RANSAC. L'image est
        réduite de moitié : c'est 4x plus rapide et SIFT est invariant à l'échelle."""
        if self.ref_des is None or len(self.ref_kp) < 8:
            return None
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        kp, des = self.det.detectAndCompute(small, None)
        if des is None or len(kp) < 8:
            return None
        pairs = self.matcher.knnMatch(self.ref_des, des, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        if len(good) < 10:
            return None
        src = self.ref_kp[[m.queryIdx for m in good]]
        dst = np.float32([kp[m.trainIdx].pt for m in good]) * 2.0 + 0.5 
        H, inl = fit_model("perspective", src, dst, 6.0)
        if H is None or inl.sum() < 10:
            return None
        return H
