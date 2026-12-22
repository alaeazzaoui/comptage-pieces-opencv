"""Interface graphique du comptage de pièces (Tkinter + OpenCV).

Lancement : python interface.py

Raccourcis : Ctrl+O ouvrir, Ctrl+S enregistrer, 1 à 5 changer de vue, Échap arrêter la caméra.
"""
import ctypes
import json
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from compter import ICI, annoter
from detecteur import MARGE, detecter, lire_image

# ---------- Apparence ----------
FOND, CARTE, BORD = "#F3F5F4", "#FFFFFF", "#DFE5E1"
VERT, VERT_FONCE, VERT_PALE = "#0B8E36", "#08702A", "#E4F3E9"
NOIR = "#000000"
CONTOUR, CHOISIE = (54, 142, 11), (14, 119, 232)    # couleurs OpenCV (BGR) : vert, orange
POLICE = "Segoe UI"
TYPES = [("Images", "*.png *.jpg *.jpeg *.bmp *.webp"), ("Tous les fichiers", "*.*")]

VUES = [("original", "Original"), ("gris", "1. Gris et flou"), ("binaire", "2. Seuillage"),
        ("masque", "3. Remplissage"), ("resultat", "Résultat")]

# (clé, libellé, min, max, pas, curseur -> paramètre, paramètre -> curseur, format)
REGLAGES = [
    ("flou", "Flou gaussien", 1, 10, 1, lambda v: 2 * int(v) + 1, lambda p: (p - 1) // 2, "{}"),
    ("bloc", "Taille du bloc", 1, 30, 1, lambda v: 2 * int(v) + 1, lambda p: (p - 1) // 2, "{}"),
    ("C", "Constante C", -5, 15, 1, int, int, "{}"),
    ("circ_min", "Circularité minimale", 0.40, 0.95, 0.01, float, float, "{:.2f}"),
    ("aire_rel", "Taille relative minimale", 0.0, 0.60, 0.01, float, float, "{:.2f}"),
    ("separation", "Séparation des pièces collées", 0.0, 1.0, 0.05, float, float, "{:.2f}"),
]


def vers_tk(img):
    """Image OpenCV (BGR) -> image Tkinter, sans passer par un fichier."""
    return tk.PhotoImage(data=cv2.imencode(".ppm", img)[1].tobytes())


def ajuster(img, largeur, hauteur):
    """Redimensionne pour tenir dans la zone. Renvoie l'image et le facteur d'échelle."""
    h, w = img.shape[:2]
    e = min(largeur / w, hauteur / h)
    taille = (max(1, round(w * e)), max(1, round(h * e)))
    return cv2.resize(img, taille, interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_CUBIC), e


class Carte(tk.Frame):
    """Bloc blanc à bord fin, avec un titre facultatif."""

    def __init__(self, parent, titre=None, **kw):
        super().__init__(parent, bg=CARTE, highlightbackground=BORD, highlightthickness=1, **kw)
        if titre:
            tk.Label(self, text=titre, bg=CARTE, fg=NOIR, font=(POLICE, 11, "bold"),
                     anchor="w").pack(fill="x", padx=14, pady=(10, 2))


class Bouton(tk.Label):
    """Bouton plat avec survol (un Label se colore mieux qu'un Button sous Windows)."""

    def __init__(self, parent, texte, action, principal=False, **kw):
        self.normal = VERT if principal else VERT_PALE
        self.survol = VERT_FONCE if principal else "#CDE8D6"
        super().__init__(parent, text=texte, bg=self.normal, fg="#FFFFFF" if principal else NOIR,
                         font=(POLICE, 11, "bold"), cursor="hand2", pady=7, **kw)
        self.bind("<Button-1>", lambda _: action())
        self.bind("<Enter>", lambda _: self.config(bg=self.survol))
        self.bind("<Leave>", lambda _: self.config(bg=self.normal))


class Interface(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Comptage de pièces de monnaie")
        self.configure(bg=FOND)
        self.k = max(1.0, self.winfo_fpixels("1i") / 96)       # facteur d'échelle de l'écran
        l = min(self.px(1360), self.winfo_screenwidth() - 60)
        h = min(self.px(840), self.winfo_screenheight() - 100)
        self.geometry(f"{l}x{h}+30+10")
        self.minsize(min(self.px(1100), l), min(self.px(660), h))
        self.protocol("WM_DELETE_WINDOW", self.fermer)

        self.appris = json.loads((ICI / "parametres.json").read_text())
        self.params = dict(self.appris)
        self.source = None          # image brute en cours d'analyse
        self.nom = ""
        self.etapes, self.pieces = None, []
        self.vue = "resultat"
        self.choix = None           # indice de la pièce mise en évidence
        self.place = (1.0, 0, 0)    # échelle et décalage de l'image dans la grande vue
        self.camera = None
        self.attente = None
        self.photos = {}

        self.style()
        self.entete()
        corps = tk.Frame(self, bg=FOND)
        corps.pack(fill="both", expand=True, padx=self.px(16), pady=self.px(14))
        corps.columnconfigure(1, weight=1)
        corps.rowconfigure(0, weight=1)
        self.panneau_gauche(corps)
        self.panneau_central(corps)
        self.panneau_droit(corps)

        self.bind("<Control-o>", lambda _: self.ouvrir())
        self.bind("<Control-s>", lambda _: self.enregistrer())
        self.bind("<Escape>", lambda _: self.arreter_camera())
        for i, (cle, _) in enumerate(VUES, 1):
            self.bind(str(i), lambda _, c=cle: self.montrer_vue(c))
        self.dessiner()

    def px(self, n):
        return int(n * self.k)

    # ---------- Construction ----------
    def style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("Treeview", font=(POLICE, 10), rowheight=self.px(26), background=CARTE,
                    fieldbackground=CARTE, foreground=NOIR, borderwidth=0)
        s.configure("Treeview.Heading", font=(POLICE, 10, "bold"), background=FOND,
                    foreground=NOIR, relief="flat", borderwidth=0)
        s.map("Treeview", background=[("selected", VERT_PALE)], foreground=[("selected", NOIR)])
        s.map("Treeview.Heading", background=[("active", BORD)])
        s.configure("Vertical.TScrollbar", background=FOND, troughcolor=CARTE, borderwidth=0,
                    arrowcolor=NOIR)

    def entete(self):
        bande = tk.Frame(self, bg=CARTE, padx=self.px(22), pady=self.px(10))
        bande.pack(fill="x")
        self.logos = []
        for nom, cote in (("logo_emsi.png", "left"), ("logo_honoris.png", "right")):
            chemin = ICI / "images" / nom
            if chemin.exists():
                self.logos.append(tk.PhotoImage(file=str(chemin)))
                tk.Label(bande, image=self.logos[-1], bg=CARTE).pack(side=cote)
        titre = tk.Frame(bande, bg=CARTE)
        titre.pack(expand=True)
        tk.Label(titre, text="Comptage de pièces de monnaie", bg=CARTE, fg=NOIR,
                 font=(POLICE, 18, "bold")).pack()
        tk.Label(titre, text="Détection par méthodes classiques avec OpenCV", bg=CARTE, fg=NOIR,
                 font=(POLICE, 10)).pack()
        tk.Frame(self, bg=VERT, height=3).pack(fill="x")

    def panneau_gauche(self, parent):
        g = tk.Frame(parent, bg=FOND, width=self.px(290))
        g.grid(row=0, column=0, sticky="ns", padx=(0, self.px(14)))
        g.pack_propagate(False)
        # placé en premier pour rester visible même si la fenêtre est basse
        Bouton(g, "Enregistrer le résultat", self.enregistrer, principal=True).pack(
            fill="x", side="bottom", pady=(self.px(10), 0))

        image = Carte(g, "Image")
        image.pack(fill="x")
        Bouton(image, "Ouvrir une image…", self.ouvrir, principal=True).pack(fill="x", padx=14)
        self.bouton_camera = Bouton(image, "Caméra en direct", self.basculer_camera)
        self.bouton_camera.pack(fill="x", padx=14, pady=(8, 0))
        self.fichier = tk.Label(image, text="Aucune image", bg=CARTE, fg=NOIR, font=(POLICE, 9),
                                anchor="w")
        self.fichier.pack(fill="x", padx=14, pady=(8, 0))
        tk.Label(image, text="Exemples", bg=CARTE, fg=NOIR, font=(POLICE, 9, "bold"),
                 anchor="w").pack(fill="x", padx=14, pady=(8, 2))
        ligne = tk.Frame(image, bg=CARTE)
        ligne.pack(fill="x", padx=14, pady=(0, 12))
        self.vignettes = []
        exemples = [p for p in sorted((ICI / "images").glob("*"))
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg") and not p.stem.startswith("logo")]
        for k, chemin in enumerate(exemples[:3]):
            try:
                petit, _ = ajuster(lire_image(chemin), self.px(76), self.px(58))
            except ValueError:
                continue
            self.vignettes.append(vers_tk(petit))
            b = tk.Label(ligne, image=self.vignettes[-1], bg=FOND, cursor="hand2",
                         highlightthickness=2, highlightbackground=BORD,
                         width=self.px(76), height=self.px(58))
            b.grid(row=0, column=k, padx=(0, self.px(8)))
            b.bind("<Button-1>", lambda _, c=chemin: self.charger(c))
            b.bind("<Enter>", lambda _, w=b: w.config(highlightbackground=VERT))
            b.bind("<Leave>", lambda _, w=b: w.config(highlightbackground=BORD))

        reglages = Carte(g, "Réglages")
        reglages.pack(fill="x", pady=(self.px(12), 0))
        self.curseurs = {}
        for cle, libelle, mini, maxi, pas, vers_p, depuis_p, fmt in REGLAGES:
            haut = tk.Frame(reglages, bg=CARTE)
            haut.pack(fill="x", padx=14, pady=(2, 0))
            tk.Label(haut, text=libelle, bg=CARTE, fg=NOIR, font=(POLICE, 9)).pack(side="left")
            valeur = tk.Label(haut, bg=CARTE, fg=NOIR, font=(POLICE, 9, "bold"))
            valeur.pack(side="right")
            var = tk.DoubleVar(value=depuis_p(self.appris[cle]))
            tk.Scale(reglages, variable=var, from_=mini, to=maxi, resolution=pas, orient="horizontal",
                     showvalue=False, bg=VERT, troughcolor=BORD, activebackground=VERT_FONCE,
                     highlightthickness=0, bd=0, sliderrelief="flat", width=self.px(10),
                     sliderlength=self.px(18), cursor="hand2",
                     command=lambda _, c=cle: self.regler(c)).pack(fill="x", padx=14)
            self.curseurs[cle] = (var, valeur, vers_p, fmt)
            self.regler(cle, recalculer=False)
        Bouton(reglages, "Revenir aux valeurs apprises", self.reinitialiser).pack(
            fill="x", padx=14, pady=(8, 12))


    def panneau_central(self, parent):
        c = tk.Frame(parent, bg=FOND)
        c.grid(row=0, column=1, sticky="nsew")
        c.rowconfigure(0, weight=1)
        c.columnconfigure(0, weight=1)

        grande = Carte(c)
        grande.grid(row=0, column=0, sticky="nsew")
        self.titre_vue = tk.Label(grande, bg=CARTE, fg=NOIR, font=(POLICE, 12, "bold"), anchor="w")
        self.titre_vue.pack(fill="x", padx=16, pady=(12, 0))
        self.toile = tk.Canvas(grande, bg=CARTE, highlightthickness=0, width=10, height=10)
        self.toile.pack(fill="both", expand=True, padx=12, pady=12)
        self.toile.bind("<Configure>", lambda _: self.dessiner_grande())
        self.toile.bind("<Button-1>", self.clic_image)

        bas = tk.Frame(c, bg=FOND)
        bas.grid(row=1, column=0, sticky="ew", pady=(self.px(12), 0))
        self.miniatures = {}
        for k, (cle, titre) in enumerate(VUES):
            bas.columnconfigure(k, weight=1, uniform="m")
            m = tk.Frame(bas, bg=CARTE, highlightthickness=2, highlightbackground=BORD, cursor="hand2")
            m.grid(row=0, column=k, sticky="ew", padx=(0 if k == 0 else self.px(6), 0))
            toile = tk.Canvas(m, bg=CARTE, highlightthickness=0, height=self.px(84), width=10)
            toile.pack(fill="x", padx=6, pady=(6, 0))
            etiquette = tk.Label(m, text=titre, bg=CARTE, fg=NOIR, font=(POLICE, 9))
            etiquette.pack(pady=(2, 5))
            for w in (m, toile, etiquette):
                w.bind("<Button-1>", lambda _, cl=cle: self.montrer_vue(cl))
            toile.bind("<Configure>", lambda _, cl=cle: self.dessiner_miniature(cl))
            self.miniatures[cle] = (m, toile)

    def panneau_droit(self, parent):
        d = tk.Frame(parent, bg=FOND, width=self.px(250))
        d.grid(row=0, column=2, sticky="ns", padx=(self.px(14), 0))
        d.pack_propagate(False)

        resume = Carte(d)
        resume.pack(fill="x")
        self.nombre = tk.Label(resume, text="–", bg=CARTE, fg=VERT, font=(POLICE, 44, "bold"))
        self.nombre.pack(pady=(10, 0))
        self.unite = tk.Label(resume, text="en attente d'une image", bg=CARTE, fg=NOIR, font=(POLICE, 12))
        self.unite.pack()
        self.duree = tk.Label(resume, text=" ", bg=CARTE, fg=NOIR, font=(POLICE, 9))
        self.duree.pack(pady=(4, 14))

        liste = Carte(d, "Détail des pièces")
        liste.pack(fill="both", expand=True, pady=(self.px(12), 0))
        tk.Label(liste, text="Cliquez sur une pièce pour la repérer.", bg=CARTE, fg=NOIR,
                 font=(POLICE, 9), anchor="w").pack(fill="x", padx=14, pady=(0, 10), side="bottom")
        cadre = tk.Frame(liste, bg=CARTE)
        cadre.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        self.tableau = ttk.Treeview(cadre, columns=("n", "d", "c"), show="headings",
                                    selectmode="browse")
        for col, titre, large in (("n", "N°", 40), ("d", "Diamètre (px)", 100), ("c", "Circularité", 90)):
            self.tableau.heading(col, text=titre)
            self.tableau.column(col, width=self.px(large), anchor="center", stretch=True)
        defil = ttk.Scrollbar(cadre, orient="vertical", command=self.tableau.yview)
        self.tableau.configure(yscrollcommand=defil.set)
        self.tableau.pack(side="left", fill="both", expand=True)
        defil.pack(side="right", fill="y")
        self.tableau.bind("<<TreeviewSelect>>", self.selection_tableau)

    # ---------- Analyse ----------
    def ouvrir(self):
        chemin = filedialog.askopenfilename(parent=self, title="Choisir une image", filetypes=TYPES,
                                            initialdir=ICI / "images")
        if chemin:
            self.charger(chemin)

    def charger(self, chemin):
        self.arreter_camera()
        try:
            img = lire_image(chemin)
        except ValueError:
            messagebox.showerror("Image illisible", "Ce fichier n'est pas une image lisible.", parent=self)
            return
        nom = Path(chemin).name
        self.choix = None
        self.analyser(img, nom if len(nom) <= 34 else nom[:31] + "…")

    def analyser(self, img, nom):
        debut = time.perf_counter()
        try:
            pieces, etapes = detecter(img, self.params)
        except cv2.error:
            messagebox.showerror("Erreur", "L'analyse de cette image a échoué.", parent=self)
            return
        ms = (time.perf_counter() - debut) * 1000
        self.source, self.nom, self.etapes = img, nom, etapes
        # même ordre que compter.annoter : de haut en bas
        self.pieces = []
        for c in sorted(pieces, key=lambda c: cv2.boundingRect(c)[1]):
            (x, y), _ = cv2.minEnclosingCircle(c)
            p = cv2.arcLength(cv2.convexHull(c), True)
            aire = cv2.contourArea(c)
            self.pieces.append({"contour": c, "centre": (x - MARGE, y - MARGE),
                                "diametre": 2 * np.sqrt(aire / np.pi),
                                "circ": 4 * np.pi * aire / p ** 2 if p else 0.0})
        if self.choix is not None and self.choix >= len(self.pieces):
            self.choix = None
        n = len(self.pieces)
        self.nombre.config(text=str(n))
        self.unite.config(text="pièce détectée" if n < 2 else "pièces détectées")
        self.duree.config(text=f"Analyse en {ms:.0f} ms")
        if self.camera is None:
            self.fichier.config(text=nom)
        self.remplir_tableau()
        self.dessiner()

    def regler(self, cle, recalculer=True):
        var, valeur, vers_p, fmt = self.curseurs[cle]
        self.params[cle] = vers_p(var.get())
        texte = fmt.format(self.params[cle])
        if cle == "separation" and self.params[cle] == 0:
            texte = "désactivée"
        valeur.config(text=texte)
        if recalculer and self.source is not None and self.camera is None:
            if self.attente:
                self.after_cancel(self.attente)
            self.attente = self.after(120, lambda: self.analyser(self.source, self.nom))

    def reinitialiser(self):
        for cle, *_, depuis_p, _fmt in REGLAGES:
            self.curseurs[cle][0].set(depuis_p(self.appris[cle]))
            self.regler(cle, recalculer=False)
        if self.source is not None and self.camera is None:
            self.analyser(self.source, self.nom)

    def enregistrer(self):
        if self.etapes is None:
            messagebox.showinfo("Rien à enregistrer", "Analysez d'abord une image.", parent=self)
            return
        base = Path(self.nom).stem if self.nom and self.nom != "Caméra" else "camera"
        chemin = filedialog.asksaveasfilename(parent=self, title="Enregistrer le résultat",
                                              defaultextension=".png", initialfile=f"{base}_resultat.png",
                                              filetypes=[("Image PNG", "*.png"), ("Image JPEG", "*.jpg")])
        if not chemin:
            return
        img, _ = annoter(self.etapes["image"], [p["contour"] for p in self.pieces])
        ok, donnees = cv2.imencode(Path(chemin).suffix or ".png", img[MARGE:-MARGE, MARGE:-MARGE])
        if ok:
            donnees.tofile(chemin)    # tofile accepte les accents dans le chemin

    # ---------- Caméra ----------
    def basculer_camera(self):
        if self.camera is not None:
            self.arreter_camera()
            return
        self.config(cursor="watch")
        self.update_idletasks()
        cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.config(cursor="")
        if not cam.isOpened():
            cam.release()
            messagebox.showerror("Caméra", "Aucune caméra n'est disponible.", parent=self)
            return
        self.camera = cam
        self.choix = None
        self.bouton_camera.config(text="Arrêter la caméra")
        self.fichier.config(text="Caméra en direct")
        self.image_camera()

    def image_camera(self):
        if self.camera is None:
            return
        ok, img = self.camera.read()
        if ok:
            self.analyser(img, "Caméra")
        self.after(20, self.image_camera)

    def arreter_camera(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None
            self.bouton_camera.config(text="Caméra en direct")
            if self.nom == "Caméra":
                self.fichier.config(text="Caméra (image figée)")

    def fermer(self):
        self.arreter_camera()
        self.destroy()

    # ---------- Affichage ----------
    def image_vue(self, cle, largeur, hauteur, badges=True):
        """Image de la vue `cle` ajustée à la zone, avec les pièces dessinées pour le résultat."""
        img = self.etapes["image" if cle in ("original", "resultat") else cle][MARGE:-MARGE, MARGE:-MARGE]
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img, e = ajuster(img, largeur, hauteur)
        if cle != "resultat":
            return img, e
        img = np.ascontiguousarray(img)
        epais = 3 if badges else 2
        for i, p in enumerate(self.pieces):
            pts = ((p["contour"].reshape(-1, 2) - MARGE) * e).round().astype(np.int32)
            couleur = CHOISIE if i == self.choix else CONTOUR
            cv2.polylines(img, [pts], True, couleur, epais + 2 if i == self.choix else epais, cv2.LINE_AA)
            if not badges:
                continue
            cx, cy = int(p["centre"][0] * e), int(p["centre"][1] * e)
            texte = str(i + 1)
            (tw, th), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
            r = max(tw, th) // 2 + 7
            cv2.circle(img, (cx, cy), r, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), r, couleur, 2, cv2.LINE_AA)
            cv2.putText(img, texte, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_DUPLEX, 0.55,
                        (0, 0, 0), 1, cv2.LINE_AA)
        return img, e

    def dessiner(self):
        self.dessiner_grande()
        for cle in self.miniatures:
            self.dessiner_miniature(cle)

    def dessiner_grande(self):
        t = self.toile
        t.delete("all")
        l, h = t.winfo_width(), t.winfo_height()
        self.titre_vue.config(text="Pièces détectées" if self.vue == "resultat" else dict(VUES)[self.vue])
        if l < 20 or h < 20:
            return
        if self.etapes is None:
            t.create_text(l // 2, h // 2 - self.px(14), text="Ouvrez une image pour commencer",
                          fill=NOIR, font=(POLICE, 15, "bold"))
            t.create_text(l // 2, h // 2 + self.px(16), fill=NOIR, font=(POLICE, 10),
                          text="ou cliquez sur un exemple, ou lancez la caméra")
            return
        img, e = self.image_vue(self.vue, l, h)
        self.photos["grande"] = vers_tk(img)
        self.place = (e, (l - img.shape[1]) // 2, (h - img.shape[0]) // 2)
        t.create_image(l // 2, h // 2, image=self.photos["grande"])

    def dessiner_miniature(self, cle):
        cadre, t = self.miniatures[cle]
        cadre.config(highlightbackground=VERT if cle == self.vue else BORD)
        t.delete("all")
        l, h = t.winfo_width(), t.winfo_height()
        if self.etapes is None or l < 10 or h < 10:
            return
        img, _ = self.image_vue(cle, l, h, badges=False)
        self.photos[cle] = vers_tk(img)
        t.create_image(l // 2, h // 2, image=self.photos[cle])

    def montrer_vue(self, cle):
        self.vue = cle
        self.dessiner_grande()
        for c, (cadre, _) in self.miniatures.items():
            cadre.config(highlightbackground=VERT if c == cle else BORD)

    def remplir_tableau(self):
        self.tableau.delete(*self.tableau.get_children())
        for i, p in enumerate(self.pieces):
            self.tableau.insert("", "end", iid=str(i),
                                values=(i + 1, f"{p['diametre']:.0f}", f"{p['circ']:.2f}"))
        if self.choix is not None:
            self.tableau.selection_set(str(self.choix))

    def selection_tableau(self, _):
        sel = self.tableau.selection()
        choix = int(sel[0]) if sel else None
        if choix != self.choix:
            self.choix = choix
            if self.camera is None:
                self.dessiner()

    def clic_image(self, ev):
        if self.etapes is None or not self.pieces:
            return
        e, ox, oy = self.place
        x, y = (ev.x - ox) / e + MARGE, (ev.y - oy) / e + MARGE
        for i, p in enumerate(self.pieces):
            if cv2.pointPolygonTest(p["contour"], (float(x), float(y)), False) >= 0:
                self.tableau.selection_set(str(i))
                self.tableau.see(str(i))
                return
        self.tableau.selection_remove(*self.tableau.selection())


if __name__ == "__main__":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)   # texte net sous Windows
    except (AttributeError, OSError):
        pass
    Interface().mainloop()
