"""Pipeline classique de détection et comptage de pièces (OpenCV, CPU)."""
import cv2
import numpy as np

TAILLE = 500   # plus grand côté de l'image après redimensionnement
MARGE = 20     # bordure ajoutée pour fermer les pièces qui touchent le bord


def lire_image(chemin):
    """cv2.imread ne gère pas les accents dans les chemins sous Windows."""
    try:
        img = cv2.imdecode(np.fromfile(str(chemin), np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        img = None
    if img is None:
        raise ValueError(f"Image illisible : {chemin}")
    return img


# ---------- Phase 1 : prétraitement ----------
def pretraiter(img, flou):
    """Redimensionnement, marge couleur du fond, niveaux de gris, flou gaussien."""
    h, w = img.shape[:2]
    e = TAILLE / max(h, w)
    img = cv2.resize(img, (max(1, round(w * e)), max(1, round(h * e))),
                     interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LINEAR)
    bord = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    fond = [int(v) for v in np.median(bord, axis=0)]
    img = cv2.copyMakeBorder(img, MARGE, MARGE, MARGE, MARGE, cv2.BORDER_CONSTANT, value=fond)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, cv2.GaussianBlur(gris, (flou, flou), 0)


# ---------- Phase 2 : extraction de caractéristiques ----------
def segmenter(gris, bloc, C, fermeture):
    """Seuillage adaptatif, fermeture, puis remplissage des contours externes."""
    binaire = cv2.adaptiveThreshold(gris, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, bloc, C)
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fermeture, fermeture))
    ferme = cv2.morphologyEx(binaire, cv2.MORPH_CLOSE, noyau)
    contours, _ = cv2.findContours(ferme, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    masque = np.zeros_like(gris)
    cv2.drawContours(masque, contours, -1, 255, cv2.FILLED)
    # l'ouverture coupe les traits fins (texte, ombres) reliés aux pièces
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return binaire, ferme, masque


def circularite(contour):
    """4*pi*Aire / Périmètre² (périmètre de l'enveloppe convexe) : 1 = disque parfait."""
    p = cv2.arcLength(cv2.convexHull(contour), True)
    return 4 * np.pi * cv2.contourArea(contour) / p ** 2 if p else 0.0


def separer(contour, ecart):
    """Sépare des pièces qui se touchent grâce à la transformée de distance.

    Chaque maximum local de la distance au bord est le centre d'un disque
    possible, et sa valeur en est le rayon. On garde les plus grands disques dont
    les centres sont éloignés d'au moins `ecart` fois le rayon du plus grand.
    """
    x, y, w, h = cv2.boundingRect(contour)
    blob = np.zeros((h + 2, w + 2), np.uint8)
    cv2.drawContours(blob, [contour - [x - 1, y - 1]], -1, 255, cv2.FILLED)
    dist = cv2.distanceTransform(blob, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    maxi = (dist >= cv2.dilate(dist, np.ones((9, 9), np.uint8))) & (dist > 0.4 * dist.max())
    ys, xs = np.nonzero(maxi)
    disques = []
    for k in np.argsort(-dist[ys, xs]):
        px, py, r = xs[k], ys[k], dist[ys[k], xs[k]]
        if all(np.hypot(px - a, py - b) > ecart * R for a, b, R in disques):
            disques.append((px, py, r))
    if len(disques) < 2:
        return [contour]
    # chaque pixel du bloc est attribué au disque le plus proche
    gy, gx = np.mgrid[:blob.shape[0], :blob.shape[1]]
    region = np.argmin([np.hypot(gx - a, gy - b) - R for a, b, R in disques], axis=0)
    morceaux = []
    for k in range(len(disques)):
        cs, _ = cv2.findContours(((region == k) & (blob > 0)).astype(np.uint8),
                                 cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cs:
            morceaux.append(max(cs, key=cv2.contourArea) + [x - 1, y - 1])
    return morceaux


def disques_internes(ferme):
    """Contours circulaires situés à l'intérieur d'une forme non circulaire
    (cadre, carte, planche), du plus externe au plus interne."""
    contours, hier = cv2.findContours(ferme, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier, trouves = hier[0], []
    pile = [k for k in range(len(contours)) if hier[k][3] == -1]
    while pile:
        k = pile.pop()
        if cv2.contourArea(contours[k]) < 60:
            continue
        if circularite(contours[k]) >= 0.85:
            if hier[k][3] != -1:
                trouves.append(contours[k])
            continue
        fils = hier[k][2]
        while fils != -1:
            pile.append(fils)
            fils = hier[fils][0]
    return trouves


def extraire_candidats(masque, internes, separation):
    """Liste de (contour, aire relative à l'image, circularité)."""
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    surface = (masque.shape[0] - 2 * MARGE) * (masque.shape[1] - 2 * MARGE)
    candidats = []
    for c in contours:
        aire = cv2.contourArea(c)
        if aire < 60:
            continue
        morceaux = [c]
        if circularite(c) < 0.88:
            dedans = [d for d in internes if cv2.contourArea(d) > 0.005 * aire and
                      cv2.pointPolygonTest(c, tuple(map(float, d.mean(axis=0)[0])), False) > 0]
            if len(dedans) >= 2:
                morceaux = dedans
            elif separation:
                morceaux = separer(c, separation)
        candidats += [(m, cv2.contourArea(m) / surface, circularite(m)) for m in morceaux]
    return candidats


# ---------- Phase 4 : reconnaissance ----------
def filtrer(aires, circs, aire_min, aire_rel, circ_min):
    """Masque booléen des candidats qui respectent les critères appris."""
    aires, circs = np.asarray(aires), np.asarray(circs)
    ok = (aires >= aire_min) & (circs >= circ_min)
    if ok.any():   # taille comparable à celle de la plus grande pièce valide
        ok &= aires >= aire_rel * aires[ok].max()
    return ok


def detecter(img, p):
    """Pipeline complet. Renvoie les contours des pièces et les images des étapes."""
    img, gris = pretraiter(img, p["flou"])
    binaire, ferme, masque = segmenter(gris, p["bloc"], p["C"], p["fermeture"])
    internes = disques_internes(ferme) if p["internes"] else []
    cand = extraire_candidats(masque, internes, p["separation"])
    ok = filtrer([c[1] for c in cand], [c[2] for c in cand],
                 p["aire_min"], p["aire_rel"], p["circ_min"])
    pieces = [c[0] for c, v in zip(cand, ok) if v]
    return pieces, {"image": img, "gris": gris, "binaire": binaire, "masque": masque}
