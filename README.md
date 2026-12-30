# rgpd-stream

**Français** · [English](README.en.md)

Floute automatiquement les personnes d'un flux vidéo RTSP (webcam, caméra IP) avant de le
republier sur Internet, **sans GPU**. Pensé pour une caméra de plage filmée en 1080p.

> Un flou automatique réduit fortement le risque mais **ne garantit pas l'anonymat à 100 %**.
> Selon l'usage (diffusion publique, vidéosurveillance), l'information des personnes et la
> base légale restent de votre responsabilité.

## Comment ça marche

```
caméra RTSP → ffmpeg (décodage) → détection de personnes → pixellisation → ffmpeg (x264) → RTMP / fichier
```

1. **Détection** : un petit modèle YOLO11n (ONNX, CPU) repère les personnes sur l'image réduite
   à 640 px. Une image sur deux est analysée ; entre deux analyses on réutilise les zones.
2. **Personnes lointaines** : un second thread analyse à pleine résolution quelques « tuiles »
   de 640 px sur la partie basse de l'image (la plage), environ une fois par seconde.
3. **Flou** : chaque boîte est agrandie de 20 % puis pixellisée (mosaïque irréversible).
   L'image d'origine n'est jamais envoyée.
4. **Maintien** : une zone reste floutée 1,5 s après sa dernière détection pour éviter les
   clignotements.
5. **Sortie** : encodage x264 temps réel vers un fichier ou une URL `rtmp://` / `rtsp://`.

## Performances mesurées

Xeon E-2388G, sans GPU, quelques cœurs seulement alloués (service à priorité basse) :
environ 24 images/s sur un flux 1080p à 25 fps, ~660 Mo de RAM.

## Limites

- Les personnes très éloignées (quelques dizaines de pixels de haut), surtout dans la brume,
  peuvent échapper à la détection. À cette taille elles ne sont en pratique pas identifiables.
- Environ une seconde de latence.
- Le détecteur peut flouter à tort un objet (poteau, ombre) : c'est voulu, mieux vaut flouter
  trop que pas assez.

## Installation

```bash
pip install -r requirements.txt            # numpy, opencv, onnxruntime
pip install -r requirements-export.txt     # une seule fois, pour l'export du modèle
python export_model.py                     # crée yolo11n.onnx
```

`ffmpeg` doit être installé et accessible dans le `PATH`.

## Utilisation

Le mot de passe de la caméra ne doit pas être écrit dans le code : passez-le par
l'environnement.

```bash
export RTSP_IN='rtsp://USER:MOTDEPASSE@IP_CAMERA/chemin'
export OUT='rtmp://IP_SERVEUR/app/clef'     # ou un fichier : out.mp4
python blur.py
```

Variables : `WIDTH`/`HEIGHT`, `FPS`, `CONF` (seuil, 0,25), `DETECT_EVERY`, `HOLD_SEC`,
`MARGIN`, `THREADS`, `TILES`, `TILE_Y0` (début de la zone de tuiles, fraction de la hauteur),
`MAX_SEC` (arrêt après N secondes, pour les tests). Voir l'en-tête de `blur.py`.

Notes :
- Certains builds statiques de ffmpeg plantent sur la résolution DNS : utilisez des adresses IP
  dans les URL (ou laissez `relay.py` résoudre le nom pour les sorties supplémentaires).
- `OUT2` permet une seconde destination (voir `relay.py` et `ytfeed.py`, qui maintient un
  direct YouTube avec une image d'attente quand la source coupe ; il faut fournir sa propre
  image `standby.png` et générer `standby.ts` comme indiqué dans `rgpd-ytfeed.env.example`).

## Lancement automatique (systemd)

`rgpd-blur.service` et `rgpd-ytfeed.service` sont des exemples. Les secrets vont dans un
fichier lisible uniquement par root (voir `rgpd-blur.env.example`) :

```bash
sudo cp rgpd-blur.env.example /etc/rgpd-blur.env && sudo chmod 600 /etc/rgpd-blur.env
sudo cp rgpd-blur.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now rgpd-blur
```

Adaptez les chemins (`/opt/rgpd-blur`) et les limites CPU/RAM à votre machine.

## Licence du modèle

Le script n'embarque pas de poids de modèle. Les poids YOLO11 d'Ultralytics sont sous
licence AGPL-3.0 : leur utilisation et leur redistribution sont soumises à cette licence.

## Licence du code

MIT, voir [LICENSE](LICENSE) (hors poids du modèle, voir ci-dessus).
