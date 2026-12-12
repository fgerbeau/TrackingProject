"""
Suivi en ligne de commande (même moteur que l'interface).

Les coordonnées sont en pixels de la vidéo d'origine. La zone est donnée par
ses 4 coins (--corners, n'importe quel quadrilatère convexe) ou un rectangle
(--rect). Sans zone, une fenêtre permet de la tracer à la souris.

Exemples :
    python track.py samples/sample_video.mp4 --rect 470 260 340 200
    python track.py samples/sample_video.mp4 --corners 414 173 868 169 837 474 444 475 \\
                    --overlay samples/sample_replacement.png
    python track.py video.mp4 --frame 40 --overlay logo.png --mode follow --scale 50 --motion similarity
"""
import argparse
import os
import time

import cv2
import numpy as np

from compositing import Overlay, load_image
from tracker import MOTION_TYPES, project
from video import Clip, Track, export_data, export_video


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    zone = ap.add_mutually_exclusive_group()
    zone.add_argument("--corners", type=float, nargs=8, metavar="C", help="x1 y1 x2 y2 x3 y3 x4 y4 (dans l'ordre du contour)")
    zone.add_argument("--rect", type=float, nargs=4, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--frame", type=int, default=0, help="frame de référence (où la zone est définie)")
    ap.add_argument("--overlay", help="image à incruster (PNG avec transparence possible)")
    ap.add_argument("--mode", choices=["pin", "follow"], default="pin",
                    help="pin : plaquée sur les 4 coins ; follow : taille fixe, centrée sur la zone")
    ap.add_argument("--scale", type=float, default=100, help="taille de l'image en %% (mode follow)")
    ap.add_argument("--opacity", type=float, default=100, help="opacité en %%")
    ap.add_argument("--motion", choices=list(MOTION_TYPES), default="perspective",
                    help="mouvement appliqué : position, similarity (position+rotation+échelle), perspective")
    ap.add_argument("--box", action="store_true", help="dessiner le cadre de suivi")
    ap.add_argument("--keep-lost", action="store_true", help="garder l'image à la dernière position quand le suivi est perdu")
    ap.add_argument("--max-height", type=int, default=720, help="résolution de suivi (hauteur max)")
    ap.add_argument("--out", help="vidéo de sortie (défaut : <video>_tracked.mp4)")
    ap.add_argument("--data", help="données de suivi CSV (défaut : <video>_track.csv)")
    args = ap.parse_args()

    t0 = time.time()
    clip = Clip(args.video, max_height=args.max_height,
                progress=lambda i, n: print(f"\rChargement {i}/{n}", end="", flush=True))
    print(f"\r{clip.n} frames, {clip.full_size[0]}x{clip.full_size[1]} (suivi en {clip.size[0]}x{clip.size[1]}), "
          f"{clip.fps:.2f} fps")
    ref = min(max(args.frame, 0), clip.n - 1)

    full_to_work = np.linalg.inv(clip.work_to_full)
    if args.corners:
        quad = project(full_to_work, np.reshape(args.corners, (4, 2)))
    elif args.rect:
        x, y, w, h = args.rect
        quad = project(full_to_work, [[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    else:
        x, y, w, h = cv2.selectROI("Trace la zone puis ENTREE", clip.frames[ref], False)
        cv2.destroyAllWindows()
        if w == 0 or h == 0:
            raise SystemExit("Aucune zone sélectionnée.")
        quad = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float64)

    track = Track(clip.n)
    track.set_reference(ref, quad)
    try:
        for direction, label in ((+1, "avant"), (-1, "arrière")):
            for i, ok, tr in track.track(clip.frames, direction):
                if i % 10 == 0:
                    print(f"\rSuivi {label} : frame {i}  ({tr.n_inliers} points, {'ok' if ok else 'PERDU'})   ",
                          end="", flush=True)
    except ValueError as e:
        raise SystemExit(f"\n{e}")
    lost = int(np.sum(~track.ok))
    print(f"\rSuivi terminé : {clip.n} frames, {lost} perdue(s).{' ' * 30}")

    base = os.path.splitext(args.video)[0]
    out = args.out or base + "_tracked.mp4"
    data = args.data or base + "_track.csv"
    overlay = None
    if args.overlay:
        overlay = Overlay(load_image(args.overlay), args.mode, args.scale / 100, args.opacity / 100)
    export_video(out, clip, track, overlay, args.motion, show_box=args.box or overlay is None,
                 hide_lost=not args.keep_lost,
                 progress=lambda i, n: print(f"\rExport {i}/{n}", end="", flush=True))
    export_data(data, clip, track)
    print(f"\rVidéo -> {out}\nDonnées -> {data} (+ .npy)\nTemps total : {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
