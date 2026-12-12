"""
Incrustation d'une image sur la zone suivie.

Deux modes, comme dans les logiciels de compositing :
  - "pin"    : corner pin, l'image est plaquée exactement sur les 4 coins de la zone ;
  - "follow" : l'image garde ses proportions et sa taille (échelle réglable),
               centrée sur la zone, et suit son mouvement.
Le type de mouvement appliqué (position / + rotation et échelle / perspective)
est choisi par `tracker.constrain_motion`.

Détails de qualité :
  - alpha prémultiplié : la couleur est multipliée par l'alpha AVANT la
    déformation, sinon l'interpolation mélange la couleur des pixels
    transparents (souvent noire) et crée un liseré sombre sur les bords ;
  - mip-mapping : si l'image est affichée beaucoup plus petite que sa taille
    d'origine, on part d'une version réduite (sinon : aliasing, scintillement).
"""
import cv2
import numpy as np

from tracker import project


def load_image(path):
    """Charge une image (PNG avec transparence possible) en BGRA 8 bits."""
    data = np.fromfile(path, np.uint8)               # fonctionne aussi avec des chemins accentués sous Windows
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if img is None:
        raise ValueError(f"Impossible de lire l'image : {path}")
    if img.dtype == np.uint16:
        img = (img // 257).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


class Overlay:
    """Image à incruster. `placement(ref_quad)` donne sa position dans la frame
    de référence ; `draw(frame, M)` la dessine avec la transformation M
    (image de l'overlay -> frame)."""

    def __init__(self, bgra, mode="pin", scale=1.0, opacity=1.0):
        self.mode, self.scale, self.opacity = mode, scale, opacity
        self.h, self.w = bgra.shape[:2]                  # taille d'origine (référence pour l'échelle)
        if max(self.h, self.w) > 2048:                   # inutile de garder plus de détails qu'une vidéo 4K
            f = 2048 / max(self.h, self.w)
            bgra = cv2.resize(bgra, (round(self.w * f), round(self.h * f)), interpolation=cv2.INTER_AREA)
        a = bgra[:, :, 3:4].astype(np.float32) / 255.0
        pm = np.dstack([bgra[:, :, :3].astype(np.float32) * a, a])      # alpha prémultiplié
        self.levels = [pm]
        while min(self.levels[-1].shape[:2]) > 16 and len(self.levels) < 6:
            self.levels.append(cv2.pyrDown(self.levels[-1]))

    def placement(self, ref_quad, pixel_scale=1.0):
        """Homographie : pixels de l'overlay -> frame de référence.
        pixel_scale : taille d'un pixel de la vidéo d'origine dans les coordonnées
        de travail (l'échelle 100 % = la taille native de l'image dans la vidéo)."""
        w, h = self.w, self.h
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - 0.5
        if self.mode == "pin":
            dst = np.float32(ref_quad)
        else:
            c = np.asarray(ref_quad, np.float64).mean(0)
            dst = np.float32(c + (src + 0.5 - [w / 2, h / 2]) * self.scale * pixel_scale)
        return cv2.getPerspectiveTransform(src, dst)

    def draw(self, frame, M):
        """Incruste l'overlay dans `frame` (BGR uint8) avec la transformation M."""
        fh, fw = frame.shape[:2]
        corners = project(M, [[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]])
        if not np.all(np.isfinite(corners)):
            return frame
        x0, y0 = np.floor(corners.min(0)).astype(int) - 2
        x1, y1 = np.ceil(corners.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
        if x1 <= x0 or y1 <= y0:
            return frame
        # niveau de mip-map selon la réduction subie par l'image
        c = np.array([self.w / 2, self.h / 2])
        J = project(M, [c, c + [1, 0], c + [0, 1]])
        (ax, ay), (bx, by) = J[1] - J[0], J[2] - J[0]
        scale = np.sqrt(abs(ax * by - ay * bx))
        lvl = int(np.clip(np.floor(np.log2(1.0 / max(scale, 1e-6))), 0, len(self.levels) - 1))
        src = self.levels[lvl]
        sh, sw = src.shape[:2]
        A = np.array([[self.w / sw, 0, 0], [0, self.h / sh, 0], [0, 0, 1]])   # niveau -> image d'origine
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        warped = cv2.warpPerspective(src, T @ M @ A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        a = warped[:, :, 3:4] * self.opacity
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        out = frame.copy()
        out[y0:y1, x0:x1] = np.clip(warped[:, :, :3] * self.opacity + (1 - a) * roi, 0, 255).astype(np.uint8)
        return out


def draw_quad(frame, quad, color=(0, 255, 0), thickness=2, handles=False, label=None):
    """Dessine le contour de la zone (et éventuellement des poignées sur les coins)."""
    q = np.round(np.asarray(quad)).astype(np.int32)
    cv2.polylines(frame, [q], True, color, thickness, cv2.LINE_AA)
    if handles:
        for p in q:
            cv2.circle(frame, tuple(int(v) for v in p), 6, color, -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(int(v) for v in p), 7, (0, 0, 0), 1, cv2.LINE_AA)
    if label:
        x, y = q[np.argmin(q.sum(1))]
        cv2.putText(frame, label, (int(x), int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return frame
