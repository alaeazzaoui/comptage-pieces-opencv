"""Interface graphique du comptage de pièces (Tkinter).

Lancement : python interface.py
"""
import ctypes
import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2

from compter import ICI, annoter
from detecteur import MARGE, detecter, lire_image

VERT, VERT_CLAIR, FOND, BLANC, NOIR = "#0B8E36", "#BFE3CB", "#EFF7F1", "#FFFFFF", "#000000"
POLICE = "Segoe UI"
TYPES = [("Images", "*.png *.jpg *.jpeg *.bmp *.webp"), ("Tous les fichiers", "*.*")]


def vers_tk(img, largeur, hauteur):
    """Convertit une image OpenCV en image Tkinter, ajustée à la zone donnée."""
    h, w = img.shape[:2]
    e = min(largeur / w, hauteur / h)
    taille = (max(1, round(w * e)), max(1, round(h * e)))
    img = cv2.resize(img, taille, interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_CUBIC)
    return tk.PhotoImage(data=cv2.imencode(".png", img)[1].tobytes())


class Vue(tk.Frame):
    """Cadre blanc avec un titre et une image qui suit la taille de la fenêtre."""

    def __init__(self, parent, titre, taille=13):
        super().__init__(parent, bg=BLANC, padx=12, pady=10, width=10, height=10)
        self.pack_propagate(False)   # la grille seule fixe la taille des cadres
        tk.Label(self, text=titre, bg=BLANC, fg=NOIR, font=(POLICE, taille, "bold"),
                 anchor="w").pack(fill="x")
        self.zone = tk.Canvas(self, bg=BLANC, highlightthickness=0, width=10, height=10)
        self.zone.pack(fill="both", expand=True, pady=(6, 0))
        self.zone.bind("<Configure>", lambda _: self.dessiner())
        self.img = self.photo = None

    def montrer(self, img):
        self.img = img
        self.dessiner()

    def dessiner(self):
        self.zone.delete("all")
        l, h = self.zone.winfo_width(), self.zone.winfo_height()
        if self.img is not None and l > 10 and h > 10:
            self.photo = vers_tk(self.img, l, h)
            self.zone.create_image(l // 2, h // 2, image=self.photo)


class Interface(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Comptage de pièces de monnaie")
        self.configure(bg=FOND)
        l, h = min(1280, self.winfo_screenwidth() - 80), min(800, self.winfo_screenheight() - 120)
        self.geometry(f"{l}x{h}+40+20")
        self.minsize(1000, 600)
        self.params = json.loads((ICI / "parametres.json").read_text())

        entete = tk.Frame(self, bg=BLANC, padx=24, pady=12)
        entete.pack(fill="x")
        self.logos = []
        for nom, cote in (("logo_emsi.png", "left"), ("logo_honoris.png", "right")):
            chemin = ICI / "images" / nom
            if chemin.exists():
                self.logos.append(tk.PhotoImage(file=str(chemin)))
                tk.Label(entete, image=self.logos[-1], bg=BLANC).pack(side=cote)
        tk.Label(entete, text="Comptage de pièces de monnaie", bg=BLANC, fg=NOIR,
                 font=(POLICE, 18, "bold")).pack(expand=True)
        tk.Frame(self, bg=VERT, height=3).pack(fill="x")

        barre = tk.Frame(self, bg=FOND, padx=24, pady=12)
        barre.pack(fill="x")
        tk.Button(barre, text="Choisir une image", command=self.choisir, bg=VERT_CLAIR, fg=NOIR,
                  activebackground=VERT, relief="flat", cursor="hand2", padx=22, pady=8,
                  font=(POLICE, 13, "bold")).pack(side="left")
        self.nombre = tk.Label(barre, bg=FOND, fg=NOIR, font=(POLICE, 28, "bold"))
        self.nombre.pack(side="right")
        self.fichier = tk.Label(barre, text="Aucune image choisie", bg=FOND, fg=NOIR,
                                font=(POLICE, 12))
        self.fichier.pack(side="left", padx=18)

        corps = tk.Frame(self, bg=FOND, padx=18)
        corps.pack(fill="both", expand=True, pady=(0, 14))
        corps.rowconfigure(0, weight=5, uniform="l")
        corps.rowconfigure(1, weight=3, uniform="l")
        for c in range(6):
            corps.columnconfigure(c, weight=1, uniform="c")
        self.vues = {}
        for cle, titre, ligne, col, large, taille in (
                ("original", "Photo d'origine", 0, 0, 3, 13),
                ("resultat", "Pièces détectées", 0, 3, 3, 13),
                ("gris", "1. Gris et flou", 1, 0, 2, 11),
                ("binaire", "2. Seuillage adaptatif", 1, 2, 2, 11),
                ("masque", "3. Formes remplies", 1, 4, 2, 11)):
            self.vues[cle] = Vue(corps, titre, taille)
            self.vues[cle].grid(row=ligne, column=col, columnspan=large, sticky="nsew", padx=6, pady=6)

    def choisir(self):
        chemin = filedialog.askopenfilename(parent=self, title="Choisir une image", filetypes=TYPES,
                                            initialdir=ICI / "images")
        if chemin:
            self.analyser(chemin)

    def analyser(self, chemin):
        try:
            pieces, etapes = detecter(lire_image(chemin), self.params)
        except (ValueError, cv2.error):
            messagebox.showerror("Image illisible", "Ce fichier n'est pas une image lisible.", parent=self)
            return
        resultat, n = annoter(etapes["image"], pieces)
        for cle, img in (("original", etapes["image"]), ("resultat", resultat), ("gris", etapes["gris"]),
                         ("binaire", etapes["binaire"]), ("masque", etapes["masque"])):
            self.vues[cle].montrer(img[MARGE:-MARGE, MARGE:-MARGE])
        self.nombre.config(text=f"{n} pièce{'s' if n > 1 else ''}")
        nom = Path(chemin).name
        self.fichier.config(text=nom if len(nom) <= 45 else nom[:42] + "...")


if __name__ == "__main__":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)   # texte net sous Windows
    except (AttributeError, OSError):
        pass
    Interface().mainloop()
