"""
Vidéo, session de suivi et exports.

- Clip : la vidéo est décodée une fois et gardée en mémoire à une résolution de
  travail (720p max par défaut). Le suivi, l'aperçu et la navigation sont donc
  instantanés, dans les deux sens.
- Track : résultat du suivi (une homographie par frame + statut).
- export_video : relit la vidéo d'origine et produit le rendu en pleine
  résolution (les homographies calculées en résolution de travail sont
  converties : « suivi sur proxy » comme dans les logiciels de compositing).
- export_data : coins suivis, position / rotation / échelle par frame (CSV) et
  homographies (.npy), en pixels de la vidéo d'origine.
"""
import csv

import cv2
import numpy as np

from compositing import draw_quad
from tracker import PlanarTracker, constrain_motion, project


class Clip:
    def __init__(self, path, max_height=720, budget_mb=1500, progress=None):
        cap = cv2.VideoCapture(path)
        ok, first = cap.read() if cap.isOpened() else (False, None)
        if not ok:
            raise ValueError(f"Impossible de lire la vidéo : {path}")
        self.path = path
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 <= fps <= 240 else 25.0
        n_est = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        H0, W0 = first.shape[:2]
        # résolution de travail : <= max_height, et assez petite pour tenir en mémoire
        s = min(1.0, max_height / H0)
        mb = n_est * W0 * H0 * 3 * s * s / 1e6
        if mb > budget_mb:
            s *= np.sqrt(budget_mb / mb)
        self.full_size = (W0, H0)
        self.size = (max(16, int(round(W0 * s))), max(16, int(round(H0 * s))))
        sx, sy = self.size[0] / W0, self.size[1] / H0
        self.scale = sx
        # coordonnées de travail -> coordonnées de la vidéo d'origine (centres de pixels)
        self.work_to_full = np.array([[1 / sx, 0, 0.5 / sx - 0.5], [0, 1 / sy, 0.5 / sy - 0.5], [0, 0, 1]])

        self.frames = []
        frame = first
        while ok:
            if self.size != (W0, H0):
                frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            self.frames.append(frame)
            if progress and len(self.frames) % 10 == 0:
                progress(len(self.frames), n_est)
            ok, frame = cap.read()
        cap.release()
        self.n = len(self.frames)


class Track:
    """Résultat du suivi : H[i] (référence -> frame i, coordonnées de travail) et statut."""

    def __init__(self, n):
        self.n = n
        self.clear()

    def clear(self):
        self.H = [None] * self.n
        self.ok = np.zeros(self.n, bool)
        self.ref, self.quad = None, None

    def set_reference(self, ref, quad):
        self.clear()
        self.ref, self.quad = ref, np.asarray(quad, np.float64)
        self.H[ref] = np.eye(3)
        self.ok[ref] = True

    def tracked_range(self):
        idx = [i for i, h in enumerate(self.H) if h is not None]
        return (idx[0], idx[-1]) if idx else None

    def track(self, frames, direction=+1):
        """Générateur : suit depuis la frame de référence vers la fin (+1) ou le début (-1)."""
        tracker = PlanarTracker()
        tracker.start(frames[self.ref], self.quad)
        indices = range(self.ref + 1, len(frames)) if direction > 0 else range(self.ref - 1, -1, -1)
        for i in indices:
            H, ok = tracker.update(frames[i])
            self.H[i], self.ok[i] = H, ok
            yield i, ok, tracker


def render(frame, track, i, overlay=None, motion="perspective", pixel_scale=1.0, A=None,
           show_box=False, hide_lost=True):
    """Image finale de la frame i : incrustation (et cadre de suivi en option).
    A : transformation coordonnées de travail -> coordonnées de `frame` (None = identité)."""
    H = track.H[i] if track.quad is not None else None
    if H is None:
        return frame
    ok = bool(track.ok[i])
    out = frame
    if overlay is not None and (ok or not hide_lost):
        M = constrain_motion(H, track.quad, motion) @ overlay.placement(track.quad, pixel_scale)
        out = overlay.draw(out, M if A is None else A @ M)
    if show_box:
        q = project(H if A is None else A @ H, track.quad)
        out = draw_quad(out.copy() if out is frame else out, q, (0, 220, 0) if ok else (0, 0, 255), 2,
                        label=None if ok else "PERDU")
    return out


def export_video(out_path, clip, track, overlay=None, motion="perspective", show_box=False,
                 hide_lost=True, progress=None):
    """Rendu en pleine résolution (relit la vidéo d'origine)."""
    cap = cv2.VideoCapture(clip.path)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), clip.fps, clip.full_size)
    if not writer.isOpened():
        raise ValueError(f"Impossible d'écrire : {out_path}")
    for i in range(clip.n):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(render(frame, track, i, overlay, motion, clip.scale, clip.work_to_full, show_box, hide_lost))
        if progress and i % 5 == 0:
            progress(i + 1, clip.n)
    cap.release()
    writer.release()


def export_data(csv_path, clip, track):
    """CSV : par frame, statut, 4 coins, centre, rotation (degrés) et échelle,
    en pixels de la vidéo d'origine. + .npy : homographies (NaN si pas de données)."""
    A = clip.work_to_full
    Ainv = np.linalg.inv(A)
    quad_full = project(A, track.quad)
    Hs = np.full((clip.n, 3, 3), np.nan)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "statut", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4",
                    "centre_x", "centre_y", "rotation_deg", "echelle"])
        for i in range(clip.n):
            H = track.H[i]
            if H is None:
                w.writerow([i, "", *[""] * 12])
                continue
            Hf = A @ H @ Ainv
            Hf /= Hf[2, 2]
            Hs[i] = Hf
            S = constrain_motion(Hf, quad_full, "similarity")
            c = project(Hf, [quad_full.mean(0)])[0]
            rot = np.degrees(np.arctan2(S[1, 0], S[0, 0]))
            sc = np.hypot(S[0, 0], S[1, 0])
            q = project(Hf, quad_full).ravel()
            w.writerow([i, "ok" if track.ok[i] else "perdu", *[f"{v:.3f}" for v in q],
                        f"{c[0]:.3f}", f"{c[1]:.3f}", f"{rot:.3f}", f"{sc:.5f}"])
    np.save(csv_path.rsplit(".", 1)[0] + ".npy", Hs)
