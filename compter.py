"""Compte les pièces dans une ou plusieurs images.

Exemple : python compter.py images/pieces_reelles.png --afficher
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from detecteur import detecter, lire_image

ICI = Path(__file__).parent


def annoter(img, pieces):
    """Dessine le contour et le numéro de chaque pièce (de haut en bas)."""
    sortie = img.copy()
    compteur = 0
    for c in sorted(pieces, key=lambda c: cv2.boundingRect(c)[1]):
        compteur += 1
        cv2.drawContours(sortie, [c], -1, (0, 200, 0), 2)
        (x, y), _ = cv2.minEnclosingCircle(c)
        pos = (int(x) - 8, int(y) + 6)
        cv2.putText(sortie, str(compteur), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4)
        cv2.putText(sortie, str(compteur), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return sortie, compteur


def planche(etapes, resultat, n):
    """Assemble les étapes du pipeline dans une seule image."""
    vues = [("1. Original", etapes["image"]), ("2. Gris + flou", etapes["gris"]),
            ("3. Seuillage adaptatif", etapes["binaire"]), ("4. Formes remplies", etapes["masque"]),
            (f"5. Resultat : {n} piece(s)", resultat)]
    cases = []
    for titre, v in vues:
        if v.ndim == 2:
            v = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)
        bandeau = np.full((34, v.shape[1], 3), 40, np.uint8)
        cv2.putText(bandeau, titre, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cases.append(cv2.copyMakeBorder(np.vstack([bandeau, v]), 4, 4, 4, 4, cv2.BORDER_CONSTANT))
    return np.hstack(cases)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--sortie", type=Path, default=ICI / "resultats", help="dossier de sortie")
    ap.add_argument("--afficher", action="store_true", help="ouvrir une fenêtre")
    args = ap.parse_args()
    params = json.loads((ICI / "parametres.json").read_text())
    args.sortie.mkdir(parents=True, exist_ok=True)
    for chemin in args.images:
        try:
            img = lire_image(chemin)
        except ValueError as e:
            print(e)
            continue
        pieces, etapes = detecter(img, params)
        resultat, n = annoter(etapes["image"], pieces)
        vue = planche(etapes, resultat, n)
        fichier = args.sortie / f"{chemin.stem}_etapes.png"
        fichier.write_bytes(cv2.imencode(".png", vue)[1].tobytes())
        print(f"{chemin.name} : {n} pièce(s) -> {fichier}")
        if args.afficher:
            cv2.imshow(f"{n} piece(s) - appuyer sur une touche", resultat)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
