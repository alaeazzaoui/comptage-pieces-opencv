"""Figures du rapport : étapes du pipeline, exemples réussis et échecs (lot de test)."""
import csv
import json
import random

import cv2
import numpy as np

from compter import ICI, annoter, planche
from detecteur import detecter, lire_image
from entrainement import IMAGES


def mosaique(lignes, params, fichier, cote=330, colonnes=3):
    cases = []
    for r in lignes:
        pieces, e = detecter(lire_image(IMAGES / r["image"]), params)
        img, n = annoter(e["image"], pieces)
        s = cote / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        case = np.full((cote + 40, cote + 10, 3), 255, np.uint8)
        y, x = (cote - img.shape[0]) // 2, (cote - img.shape[1]) // 2
        case[y:y + img.shape[0], x:x + img.shape[1]] = img
        cv2.putText(case, f"Reel : {r['vrai']}   Trouve : {n}", (50, cote + 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 2)
        cases.append(case)
    vue = np.vstack([np.hstack(cases[k:k + colonnes]) for k in range(0, len(cases), colonnes)])
    cv2.imwrite(str(fichier), vue)


def main():
    params = json.loads((ICI / "parametres.json").read_text())
    sortie = ICI / "resultats"
    sortie.mkdir(exist_ok=True)
    img = lire_image(ICI / "images/pieces_reelles.png")
    pieces, e = detecter(img, params)
    res, n = annoter(e["image"], pieces)
    print("photo de demonstration :", n, "pieces (24 reelles)")
    cases = np.hsplit(planche(e, res, n), 5)   # deux rangées, plus lisibles dans le rapport
    vide = np.full_like(cases[0], 255)
    cv2.imwrite(str(sortie / "fig_etapes.png"),
                np.vstack([np.hstack(cases[:3]), np.hstack(cases[3:] + [vide])]))
    with open(ICI / "predictions_test.csv", newline="") as f:
        lignes = [r for r in csv.DictReader(f) if int(r["vrai"]) >= 2]
    random.Random(0).shuffle(lignes)
    reussis = [r for r in lignes if r["vrai"] == r["predit"] and int(r["vrai"]) >= 4][:6]
    echecs = [r for r in lignes if r["vrai"] != r["predit"]][:6]
    mosaique(reussis, params, sortie / "fig_reussis.png")
    mosaique(echecs, params, sortie / "fig_echecs.png")


if __name__ == "__main__":
    main()
