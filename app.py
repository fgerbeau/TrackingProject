"""
Interface minimale du tracker (Tkinter).

    python app.py [video.mp4]

1. Ouvrir une vidéo, se placer sur une frame où la surface est bien visible.
2. Tracer la zone à la souris (glisser = rectangle ; glisser un coin = l'ajuster).
   Cette frame devient la frame de référence.
3. Suivre en avant et/ou en arrière.
4. (Optionnel) Ouvrir une image à incruster : corner pin ou taille fixe.
5. Exporter la vidéo (sans image : le cadre de suivi est dessiné).

Raccourcis : espace = lecture/pause, flèches gauche/droite = frame précédente/suivante.
"""
import os
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from compositing import Overlay, draw_quad, load_image
from tracker import is_convex, project
from video import Clip, Track, export_video, render

HANDLE_PX = 10          # distance (pixels écran) pour attraper un coin


def to_photo(bgr):
    """Image OpenCV -> image Tkinter (PPM brut : rapide, sans dépendance)."""
    h, w = bgr.shape[:2]
    data = b"P6 %d %d 255 " % (w, h) + cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
    return tk.PhotoImage(data=data, format="PPM")


class App:
    def __init__(self, root):
        self.root = root
        root.title("Tracker")
        root.geometry("1100x720")
        self.clip = self.track = self.overlay = None
        self.i = 0                      # frame affichée
        self.busy = False               # suivi ou export en cours
        self.stop = False
        self.playing = False            # lecture en cours
        self.drag = None
        self.photo = None
        self.view = (1.0, 0, 0)         # (échelle, décalage x, décalage y) de l'affichage
        self._build()
        root.bind("<space>", lambda e: self.toggle_play())
        root.bind("<Left>", lambda e: self.goto(self.i - 1))
        root.bind("<Right>", lambda e: self.goto(self.i + 1))
        self.redraw()

    # ------------------------------------------------------------ interface
    def _build(self):
        bar = ttk.Frame(self.root, padding=6)
        bar.pack(side=tk.TOP, fill=tk.X)
        for text, cmd in (("Ouvrir vidéo…", self.open_video), ("Ouvrir image…", self.open_image),
                          ("◄◄ Suivre", lambda: self.run_tracking(-1)), ("Suivre ►►", lambda: self.run_tracking(+1)),
                          ("Stop", lambda: setattr(self, "stop", True)), ("Exporter…", self.export)):
            ttk.Button(bar, text=text, command=cmd).pack(side=tk.LEFT, padx=2)

        self.mode = tk.StringVar(value="pin")
        self.scale = tk.DoubleVar(value=100)
        ttk.Radiobutton(bar, text="Corner pin", value="pin", variable=self.mode,
                        command=self.on_settings).pack(side=tk.LEFT, padx=(16, 2))
        ttk.Radiobutton(bar, text="Taille fixe", value="follow", variable=self.mode,
                        command=self.on_settings).pack(side=tk.LEFT)
        ttk.Scale(bar, from_=5, to=400, variable=self.scale, length=120, takefocus=False,
                  command=lambda v: self.on_settings()).pack(side=tk.LEFT, padx=6)

        self.status = ttk.Label(self.root, anchor=tk.W, padding=(8, 3), relief=tk.SUNKEN)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)
        tl = ttk.Frame(self.root, padding=(6, 4))
        tl.pack(side=tk.BOTTOM, fill=tk.X)
        self.label = ttk.Label(tl, text="– / –", width=12, anchor=tk.E)
        self.label.pack(side=tk.RIGHT)
        self.play_btn = ttk.Button(tl, text="► Lecture", width=10, command=self.toggle_play)
        self.play_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.slider = ttk.Scale(tl, from_=0, to=1, orient=tk.HORIZONTAL, takefocus=False,
                                command=lambda v: self.goto(int(float(v))))
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.canvas = tk.Canvas(self.root, bg="#1e1e1e", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

    def say(self, text):
        self.status.configure(text=text)

    # ------------------------------------------------------------ fichiers
    def open_video(self, path=None):
        if self.busy:
            return
        self.pause()
        path = path or filedialog.askopenfilename(
            filetypes=[("Vidéos", "*.mp4 *.mov *.avi *.mkv *.m4v *.webm"), ("Tous", "*.*")])
        if not path:
            return
        self.busy = True

        def progress(i, n):
            self.say(f"Chargement… {i}/{n}")
            self.root.update()
        try:
            self.clip = Clip(path, progress=progress)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Vidéo", str(e))
            return
        finally:
            self.busy = False
        self.track = Track(self.clip.n)
        self.slider.configure(to=max(self.clip.n - 1, 1))
        self.say(f"{self.clip.n} frames. Trace la zone à suivre.")
        self.i = 0
        self.redraw()

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp"), ("Tous", "*.*")])
        if not path:
            return
        try:
            self.overlay = Overlay(load_image(path))
        except ValueError as e:
            messagebox.showerror("Image", str(e))
            return
        self.on_settings()

    def on_settings(self):
        if self.overlay is not None:
            self.overlay.mode = self.mode.get()
            self.overlay.scale = self.scale.get() / 100
        self.redraw()

    def export(self):
        if self.busy or self.clip is None or not self.has_tracking():
            messagebox.showinfo("Export", "Il n'y a pas encore de suivi à exporter.")
            return
        self.pause()
        base = os.path.splitext(self.clip.path)[0]
        out = filedialog.asksaveasfilename(defaultextension=".mp4", initialfile=os.path.basename(base) + "_tracked.mp4",
                                           initialdir=os.path.dirname(self.clip.path), filetypes=[("MP4", "*.mp4")])
        if not out:
            return
        self.busy = True

        def progress(i, n):
            self.say(f"Export… {i}/{n}")
            self.root.update()
        try:
            export_video(out, self.clip, self.track, self.overlay, "perspective",
                         show_box=self.overlay is None, hide_lost=True, progress=progress)
            self.say(f"Vidéo exportée : {out}")
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Export", str(e))
        finally:
            self.busy = False

    # ------------------------------------------------------------ affichage
    def goto(self, i):
        if self.clip is None or self.busy:
            return
        i = int(np.clip(i, 0, self.clip.n - 1))
        if i != self.i:
            self.i = i
            self.redraw()

    def toggle_play(self):
        if self.clip is None or self.busy:
            return
        if self.playing:
            return self.pause()
        if self.i >= self.clip.n - 1:
            self.i = 0
        self.playing = True
        self.play_btn.configure(text="Pause")
        self._play_step()

    def pause(self):
        self.playing = False
        self.play_btn.configure(text="► Lecture")

    def _play_step(self):
        if not self.playing:
            return
        if self.i >= self.clip.n - 1:
            return self.pause()
        t0 = time.perf_counter()
        self.i += 1
        self.redraw()
        delay = 1000.0 / self.clip.fps - (time.perf_counter() - t0) * 1000   # cadence = fps de la vidéo
        self.root.after(max(1, int(delay)), self._play_step)

    def has_tracking(self):
        t = self.track
        return t is not None and t.quad is not None and sum(h is not None for h in t.H) > 1

    def editable(self):
        """La zone se modifie sur la frame de référence, ou tant qu'aucun suivi n'existe."""
        return self.clip is not None and not self.busy and (not self.has_tracking() or self.i == self.track.ref)

    def zone(self):
        t = self.track
        if t is None or t.quad is None or t.H[self.i] is None:
            return None
        return project(t.H[self.i], t.quad)

    def redraw(self):
        c = self.canvas
        cw, ch = max(c.winfo_width(), 50), max(c.winfo_height(), 50)
        c.delete("all")
        if self.clip is None:
            c.create_text(cw // 2, ch // 2, fill="#999", font=("TkDefaultFont", 14), text="Ouvre une vidéo pour commencer")
            return
        img = render(self.clip.frames[self.i], self.track, self.i, self.overlay, "perspective",
                     self.clip.scale, None, False, True)
        h, w = img.shape[:2]
        s = min(cw / w, ch / h)
        dw, dh = max(1, int(w * s)), max(1, int(h * s))
        self.view = (s, (cw - dw) // 2, (ch - dh) // 2)
        disp = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)

        quad = self.zone()
        if quad is not None:
            if self.editable():
                draw_quad(disp, quad * s, (0, 215, 255), 2, handles=True, label="Référence")
            else:
                ok = bool(self.track.ok[self.i])
                draw_quad(disp, quad * s, (0, 220, 0) if ok else (0, 0, 255), 2, label=None if ok else "PERDU")
        self.photo = to_photo(disp)
        c.create_image(self.view[1], self.view[2], image=self.photo, anchor=tk.NW)
        self.label.configure(text=f"{self.i} / {self.clip.n - 1}")
        if int(float(self.slider.get())) != self.i:
            self.slider.set(self.i)

    # ------------------------------------------------------------ souris (zone)
    def to_frame(self, e):
        s, ox, oy = self.view
        return np.array([(e.x - ox) / s, (e.y - oy) / s])

    def on_press(self, e):
        self.drag = None
        if self.clip is None or self.busy:
            return
        self.pause()
        if not self.editable():
            self.say("Pour changer la zone, reviens à la frame de référence.")
            return
        p, quad = self.to_frame(e), self.zone()
        corner = None
        if quad is not None:
            d = np.linalg.norm(quad - p, axis=1) * self.view[0]
            if d.min() <= HANDLE_PX:
                corner = int(np.argmin(d))
        self.drag = {"corner": corner, "start": p, "quad0": quad, "moved": False,
                     "backup": (self.track.ref, self.track.quad)}

    def on_drag(self, e):
        d = self.drag
        if d is None:
            return
        p = self.to_frame(e)
        if not d["moved"] and np.linalg.norm(p - d["start"]) * self.view[0] < 3:
            return                                          # simple clic : rien ne change
        d["moved"] = True
        if d["corner"] is not None:
            q = d["quad0"].copy()
            q[d["corner"]] = p
        else:
            (x0, y0), (x1, y1) = np.minimum(d["start"], p), np.maximum(d["start"], p)
            q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        self.track.set_reference(self.i, q)                 # nouvelle zone = nouvelle référence, suivi effacé
        self.redraw()

    def on_release(self, e):
        d, self.drag = self.drag, None
        if d is None or not d["moved"]:
            return
        q = self.track.quad
        if not is_convex(q) or abs(cv2.contourArea(np.float32(q))) < 100:
            ref, quad = d["backup"]                         # forme invalide : on annule
            self.track.set_reference(ref, quad) if quad is not None else self.track.clear()
            self.say("La zone doit être un quadrilatère convexe d'au moins 10x10 pixels.")
        else:
            self.say(f"Zone définie sur la frame {self.i}. Lance le suivi.")
        self.redraw()

    # ------------------------------------------------------------ suivi
    def run_tracking(self, direction):
        if self.busy or self.clip is None:
            return
        if self.track.quad is None:
            messagebox.showinfo("Suivi", "Trace d'abord la zone à suivre.")
            return
        self.pause()
        self.busy, self.stop = True, False
        try:
            for n, (i, ok, tr) in enumerate(self.track.track(self.clip.frames, direction)):
                self.i = i
                if n % 3 == 0:                              # on laisse respirer l'interface
                    self.redraw()
                    self.say(f"Suivi… frame {i} ({tr.n_inliers} points, {'ok' if ok else 'PERDU'})")
                    self.root.update()
                if self.stop:
                    break
        except ValueError as e:                             # zone trop peu texturée, etc.
            messagebox.showerror("Suivi", str(e))
        finally:
            self.busy = False
            self.redraw()
        self.say("Suivi arrêté." if self.stop else "Suivi terminé.")


def main():
    root = tk.Tk()
    app = App(root)
    if len(sys.argv) > 1:
        root.after(100, lambda: app.open_video(sys.argv[1]))
    root.mainloop()


if __name__ == "__main__":
    main()