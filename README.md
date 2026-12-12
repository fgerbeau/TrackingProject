# Tracker VFX : suivi planaire et incrustation

Projet de Computer Vision (MScT XCin, École polytechnique / ENS Louis-Lumière).

On sélectionne une surface dans une vidéo (affiche, écran, mur, panneau, couverture de livre…),
le programme la suit image par image, et on peut y incruster une image qui suit son mouvement,
y compris en perspective (*corner pin*), comme les trackers des logiciels de compositing
(After Effects, Mocha, Nuke).

- **Méthodes classiques uniquement** (pas d'apprentissage profond) : points de Shi-Tomasi, flot optique
  de Lucas-Kanade, RANSAC, homographies, descripteurs SIFT. Tout est dans OpenCV ; l'enchaînement et les
  contrôles sont écrits dans `tracker.py`.
- **Évalué sur 14 scènes avec vérité terrain** (voir [Évaluation](#évaluation)) : précision sous-pixel
  (erreur médiane ≈ 0,1 px en 720p) et 100 % de suivi réussi, y compris avec occultations,
  sortie du cadre, changements d'éclairage et flou de bougé.

---

## Installation

Python 3.9 ou plus récent. Dans un terminal, dans le dossier du projet :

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

À chaque nouveau terminal, refaire seulement la ligne `activate`.
Dans VS Code : `Cmd/Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`.

## Utilisation : interface

```bash
python app.py                                  # ou : python app.py samples/sample_video.mp4
```

1. **Ouvrir une vidéo**, puis se placer (curseur, flèches) sur une frame où la surface est bien visible.
2. **Définir la zone** directement sur l'image :
   - glisser pour tracer un rectangle ;
   - glisser un coin pour l'ajuster (n'importe quel quadrilatère : c'est le *corner pin*) ;
   - glisser l'intérieur pour la déplacer.

   Cette frame devient la **frame de référence**. Choisir une zone **plane** et **texturée**
   (le suivi s'appuie sur les détails de l'image : une surface unie ne peut pas être suivie).
3. **Suivi** : `Avant ►►` (jusqu'à la fin) et `◄◄ Arrière` (jusqu'au début), depuis la référence.
   L'affichage suit en direct ; `Stop` interrompt. Le cadre est vert quand le suivi est sûr, rouge (« Perdu »)
   quand l'objet n'est plus trouvé (caché, hors du cadre…).
4. **Incrustation** : ouvrir une image (PNG avec transparence possible), puis choisir :
   - *Corner pin* : l'image est plaquée sur les 4 coins de la zone ;
   - *Taille fixe* : l'image garde ses proportions et sa taille (curseur Taille), centrée sur la zone ;
   - *Mouvement appliqué* : Position / Position + rotation + échelle / Perspective ;
   - Opacité, et « Masquer l'image si le suivi est perdu ».
5. **Lecture** pour vérifier, puis **Exporter la vidéo** (pleine résolution ; sans image incrustée, c'est
   le cadre de suivi qui est dessiné) et/ou **Exporter les données** (CSV + homographies `.npy`).

Raccourcis : `Espace` lecture/pause, `←` `→` frame précédente/suivante, `Début` `Fin`.

Pour modifier la zone après un suivi : revenir à la frame de référence (ou « Effacer le suivi »).

---

## Utilisation : ligne de commande

Même moteur que l'interface. Coordonnées en pixels de la vidéo d'origine ; le suivi part de `--frame`
et va dans les deux sens.

```bash
# rectangle x y largeur hauteur, cadre de suivi dans la vidéo de sortie
python track.py samples/sample_video.mp4 --rect 470 260 340 200

# corner pin : 4 coins dans l'ordre du contour, image plaquée sur la surface
python track.py samples/sample_video.mp4 --corners 414 173 868 169 837 474 444 475 --overlay samples/sample_replacement.png

# image de taille fixe (50 %) qui suit position + rotation + échelle, zone définie à la frame 100
python track.py samples/sample_video.mp4 --frame 100 --overlay samples/sample_sticker.png --mode follow --scale 50 --motion similarity

python track.py -h        # toutes les options
```

Sans `--rect` ni `--corners`, une fenêtre permet de tracer la zone à la souris.
Sorties : `<vidéo>_tracked.mp4`, `<vidéo>_track.csv` et `<vidéo>_track.npy`.

**Données exportées (CSV)** : pour chaque frame, statut (`ok` / `perdu`), les 4 coins suivis
(`x1 y1` … `x4 y4`), le centre, la rotation (degrés) et l'échelle de la zone, en pixels de la vidéo
d'origine : de quoi refaire l'incrustation dans un autre logiciel (After Effects, Blender, Nuke).
Le `.npy` contient les homographies 3x3 (référence → frame), `NaN` si la frame n'a pas été suivie.

---

## Fichiers

| Fichier | Rôle |
|---|---|
| `tracker.py` | **le cœur du projet** : le tracker (`PlanarTracker`) et les outils géométriques |
| `compositing.py` | incrustation de l'image (corner pin / taille fixe), dessin du cadre |
| `video.py` | chargement de la vidéo, session de suivi, exports vidéo et données |
| `app.py` | interface graphique (Tkinter) |
| `track.py` | ligne de commande |
| `samples/` | vidéo et images de test |

---

## Comment ça marche

Le tracker estime, pour chaque frame, l'**homographie** H (matrice 3x3) qui envoie les coordonnées de la
frame de référence vers la frame courante. Une homographie est le modèle **exact** du mouvement apparent
d'une surface plane filmée par une caméra, quel que soit le mouvement de la caméra ou de la surface :
c'est pour cela qu'on parle de *planar tracking*. Les 4 coins suivis sont simplement H appliquée aux
coins de la zone.

```
 frame t-1 ──(1) flot optique KLT──► frame t
                    │  RANSAC : mouvement entre les deux frames
                    ▼
               H prédite
                    │
 image de référence ──déformée par H prédite──► (2) recalage sur la frame t
                                                    éclairage normalisé, KLT,
                                                    RANSAC depuis la référence
                    │
                    ▼
     (3) contrôles : assez de points retrouvés ? forme plausible ?
                     quelle part de la surface est visible ?
            │ oui                                  │ non
            ▼                                      ▼
            H                                    PERDU ──► (4) ré-détection SIFT dans toute
                                                             l'image, à chaque frame,
                                                             jusqu'à retrouver la surface
```

**0. Initialisation.** Dans la zone, on détecte jusqu'à 300 points d'intérêt (coins de Shi-Tomasi,
affinés au sous-pixel), **répartis sur une grille** : une homographie calculée avec des points tous
regroupés dans un coin serait très imprécise sur les coins opposés. On calcule aussi les descripteurs
SIFT de la zone, qui serviront à la retrouver si elle est perdue.

**1. Prédiction (frame à frame).** Les points sont suivis de la frame précédente à la frame courante par
le flot optique de **Lucas-Kanade pyramidal** (KLT). Deux précautions classiques :
- un **modèle à vitesse constante** (le mouvement de la frame précédente se répète) sert de point de
  départ, ce qui permet de suivre des mouvements rapides ;
- une **vérification aller-retour** (*forward-backward*) : chaque point est suivi de t-1 vers t puis de t
  vers t-1 ; s'il ne revient pas à moins d'un pixel de son départ, on l'élimine.

Le mouvement entre les deux frames est estimé par **RANSAC**, qui écarte les points aberrants (reflets,
objets qui passent devant…). Composé avec la transformation précédente, il donne une H prédite.

**2. Recalage sur la référence (anti-dérive).** Si l'on se contentait de l'étape 1, les petites erreurs
s'additionneraient d'une frame à l'autre (dérive). On déforme donc l'**image de référence** avec la H
prédite : elle a alors le même aspect que la surface dans la frame courante. Le KLT réaligne chaque
point entre cette image et la frame courante, puis RANSAC ré-estime H **directement depuis les
positions de référence**. L'erreur ne s'accumule plus, et un point caché puis réapparu est
automatiquement retrouvé. Deux détails importants :
- avant la comparaison, les deux images sont **normalisées localement** (on retire la moyenne locale et
  on divise par l'écart-type local) : le recalage fonctionne même si la luminosité a fortement changé
  depuis la référence (exposition, ombre qui passe) ;
- le seuil de RANSAC est strict (1,5 px), car ces correspondances sont très précises : les points
  légèrement « entraînés » par un objet qui passe devant sont rejetés.

**3. Contrôles.** Une estimation n'est acceptée que si :
- au moins 20 % des points qui devraient être visibles sont retrouvés de façon cohérente (sinon la
  surface est sans doute cachée, et mieux vaut se déclarer perdu que donner une position fausse) ;
- la forme obtenue est plausible : quadrilatère convexe, pas retourné, pas de changement de taille
  brutal d'une frame à l'autre.

Si les points retrouvés ne couvrent qu'une petite partie de la surface (forte occultation, sortie du
cadre), les 8 paramètres de l'homographie ne sont plus bien déterminés : on estime alors un modèle plus
simple (affine, puis similitude, puis translation) **par-dessus la perspective déjà connue**.

**4. Ré-détection.** Quand la surface est perdue, on la cherche dans toute l'image à chaque frame :
appariement des descripteurs **SIFT** de la zone avec ceux de l'image (test du rapport de Lowe), puis
homographie par RANSAC. Le résultat, approximatif, est affiné par l'étape 2 avant d'être accepté.

**Type de mouvement appliqué.** Le suivi estime toujours l'homographie complète ; le choix « Position » ou
« Position + rotation + échelle » ne fait que **réduire ce qui est appliqué à l'image incrustée**
(position du centre de la zone ; rotation de son axe horizontal ; échelle = racine du rapport des aires),
comme les types de suivi d'After Effects.

**Incrustation.** L'image est déformée avec `cv2.warpPerspective` en **alpha prémultiplié** (sinon
l'interpolation crée un liseré sombre au bord des PNG transparents), à partir d'une version réduite
quand elle est affichée beaucoup plus petite que sa taille d'origine (*mip-mapping*, contre l'aliasing).

**Résolution de travail.** La vidéo est gardée en mémoire en 720p maximum (moins si elle est longue) :
navigation, suivi et aperçu sont instantanés. L'export relit la vidéo d'origine et convertit les
homographies en pleine résolution (« suivi sur proxy »).

---
## Limites connues

- **Surfaces planes.** Pour un objet en relief qui tourne sur lui-même (visage, voiture), l'homographie
  n'est qu'une approximation : le recalage sur la référence finit par échouer et le suivi continue
  frame à frame, avec une dérive possible.
- **Ce qui passe devant n'est pas masqué** : l'image incrustée reste dessinée par-dessus (il faudrait un
  masque de l'objet occultant). Quand la surface est entièrement cachée, l'image est masquée (option).
- **Zoom très fort** (x4 et plus par rapport à la référence) : l'image de référence contient moins de
  détails que la frame courante, la précision baisse (≈ 0,5 px au lieu de 0,1 px). Choisir comme
  référence une frame où la surface est grande.
- **Précision sur les cas faciles** : la normalisation de l'éclairage et les contrôles rendent le suivi
  beaucoup plus robuste, au prix de quelques dixièmes de pixel au p95 sur certaines scènes par rapport à
  l'ancienne version (invisible à l'œil).
- **Vitesse** : 50 à 250 images/s en 720p selon la scène ; la ré-détection SIFT (seulement quand la surface
  est perdue) coûte 30 à 100 ms par frame.
- **Mémoire** : la vidéo est gardée en mémoire (720p max, réduite automatiquement si la vidéo est longue).
- **Export** : vidéo `.mp4` (codec MPEG-4, lisible par VLC/QuickTime), **sans le son**.

## Pistes

- Masque d'occultation (segmentation) pour faire passer l'image incrustée derrière ce qui la cache.
- Plusieurs images de référence (*keyframes*) pour les très grands changements d'échelle ou d'angle.
- Suivi de caméra en 3D (matrice essentielle, triangulation, PnP) pour insérer des objets 3D dans la scène.

## Crédits

Textures du banc d'essai : images d'exemple de [scikit-image](https://scikit-image.org) (domaine public / CC0) :
café (Rachel Michetti, CC0), chat (Stefan van der Walt, CC0), fusée (SpaceX, domaine public),
briques et gravier (CC0Textures, CC0).
