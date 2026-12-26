#!/usr/bin/env python3
"""Génère yolo11n.onnx (détecteur de personnes, 640 px) à côté de ce script.

Les poids YOLO11 d'Ultralytics sont sous licence AGPL-3.0 : ils ne sont donc pas
distribués avec ce dépôt. Cette étape les télécharge et les convertit une fois.
Dépendances (lourdes, nécessaires seulement pour l'export) :
    pip install -r requirements-export.txt
"""
import os
import shutil

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
path = YOLO("yolo11n.pt").export(format="onnx", imgsz=640, opset=12, simplify=False)
dest = os.path.join(HERE, "yolo11n.onnx")
if os.path.abspath(path) != dest:
    shutil.move(path, dest)
print("Modèle prêt :", dest)
