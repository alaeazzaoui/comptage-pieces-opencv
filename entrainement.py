"""Phase 3 : apprentissage des seuils sur 70 % des images, évaluation sur 30 %."""
import csv
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from detecteur import detecter, disques_internes, extraire_candidats, filtrer, lire_image, pretraiter, segmenter

ICI = Path(__file__).parent
IMAGES = ICI / "dataset/coins_images/coins_images"
SEG = [dict(zip(("flou", "bloc", "C", "fermeture", "internes", "separation"), v)) for v in
       itertools.product((5, 9), (21, 31, 51), (1, 2, 4), (3, 5, 7), (0, 1), (0, 0.6, 0.8, 1.0))]
FILTRES = [dict(zip(("aire_min", "aire_rel", "circ_min"), v)) for v in
           itertools.product((0.0005, 0.001, 0.003), (0.1, 0.15, 0.2, 0.3),
                             (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85))]


def charger():
    """Une entrée par image distincte (doublons exacts retirés), avec son lot."""
    vus, lignes = set(), []
    with open(ICI / "dataset/coins_count_values.csv", newline="") as f:
        for r in csv.DictReader(f):
            chemin = IMAGES / r["folder"] / r["image_name"]
            h = hashlib.md5(chemin.read_bytes()).hexdigest()
            if h not in vus:
                vus.add(h)
                lot = "test" if int(h, 16) % 10 < 3 else "train"
                lignes.append((str(chemin), int(r["coins_count"]), lot))
    return lignes


def compter_toutes_configs(chemin):
    """Nombre de pièces trouvé pour chaque (segmentation, filtre)."""
    cv2.setNumThreads(1)
    img = lire_image(chemin)
    res = np.zeros((len(SEG), len(FILTRES)), np.int32)
    cle = None
    for i, s in enumerate(SEG):
        if cle != (s["flou"], s["bloc"], s["C"], s["fermeture"]):   # segmentation partagée
            cle = (s["flou"], s["bloc"], s["C"], s["fermeture"])
            _, gris = pretraiter(img, s["flou"])
            _, ferme, masque = segmenter(gris, s["bloc"], s["C"], s["fermeture"])
            dedans = disques_internes(ferme)
        cand = extraire_candidats(masque, dedans if s["internes"] else [], s["separation"])
        a, c = [x[1] for x in cand], [x[2] for x in cand]
        for j, f in enumerate(FILTRES):
            res[i, j] = filtrer(a, c, **f).sum()
    return res


def mesures(pred, vrai):
    e = np.abs(pred - vrai)
    return {"images": len(vrai), "exact_%": round(100 * float((e == 0).mean()), 1),
            "a_1_pres_%": round(100 * float((e <= 1).mean()), 1),
            "erreur_moyenne": round(float(e.mean()), 2)}


def main():
    data = charger()
    vrai = np.array([d[1] for d in data])
    train = np.array([d[2] == "train" for d in data])
    print(f"{len(data)} images : {train.sum()} train, {(~train).sum()} test")
    chemins = [d[0] for d, t in zip(data, train) if t]
    with ProcessPoolExecutor(6) as ex:
        tab = np.stack(list(ex.map(compter_toutes_configs, chemins, chunksize=8)))
    # choix : meilleur taux exact sur le lot d'entraînement UNIQUEMENT,
    # départagé par l'erreur moyenne (plafonnée à 10)
    err = np.abs(tab - vrai[train][:, None, None])
    score = (err == 0).mean(0) - 0.01 * np.minimum(err, 10).mean(0)
    i, j = np.unravel_index(score.argmax(), score.shape)
    params = {**SEG[i], **FILTRES[j]}
    (ICI / "parametres.json").write_text(json.dumps(params, indent=2))

    test = [d for d in data if d[2] == "test"]
    pred = np.array([len(detecter(lire_image(d[0]), params)[0]) for d in test])
    v = vrai[~train]
    res = {"parametres": params, "train": mesures(tab[:, i, j], vrai[train]),
           "test": mesures(pred, v),
           "test_reference_toujours_1": mesures(np.ones_like(v), v)}
    for nom, a, b in (("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11+", 11, 999)):
        k = (v >= a) & (v <= b)
        res[f"test_{nom}_pieces"] = mesures(pred[k], v[k])
    (ICI / "resultats.json").write_text(json.dumps(res, indent=2))
    with open(ICI / "predictions_test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "vrai", "predit"])
        w.writerows((Path(d[0]).relative_to(IMAGES).as_posix(), d[1], int(q)) for d, q in zip(test, pred))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
