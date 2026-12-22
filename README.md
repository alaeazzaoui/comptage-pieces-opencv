# Détection et comptage de pièces de monnaie

Le programme localise les pièces de monnaie sur une photo et les compte, avec des méthodes classiques de vision par ordinateur (OpenCV). Il n'utilise aucun réseau de neurones et fonctionne sur un simple processeur.

![Interface graphique : 6 pièces détectées, la pièce 2 sélectionnée](resultats/interface.png)

Projet du module Vision par ordinateur, EMSI, 2026 / 2027.
Sujet 10 : *Object Detection and Counting with Classical Methods*.

- **Réalisé par :** Alae Azzaoui et Saad Berrhout
- **Encadré par :** Pr. Houda Orchi
- **Rapport complet :** [Rapport_Comptage_Pieces.pdf](Rapport_Comptage_Pieces.pdf)

## Résultats

Évaluation sur 460 images de test, jamais utilisées pour régler les seuils :

| Méthode | Comptage exact | À une pièce près | Erreur moyenne |
|---|---|---|---|
| **Notre programme** | **68,0 %** | **79,1 %** | **1,43 pièce** |
| Référence naïve (toujours « 1 pièce ») | 30,7 % | 55,9 % | 3,88 pièces |

Le score dépend beaucoup du nombre de pièces dans l'image :

| Pièces dans l'image | 1 | 2 | 3 à 5 | 6 à 10 | 11 et plus |
|---|---|---|---|---|---|
| Comptage exact | 91,5 % | 81,0 % | 47,8 % | 46,8 % | 36,4 % |

## Installation

Il faut Python 3 avec Tkinter (inclus dans l'installateur Windows de python.org). Les commandes ci-dessous sont pour Windows, à lancer depuis le dossier du projet :

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Utilisation

### Interface graphique

```
.venv\Scripts\python interface.py
```

Cliquer sur « Ouvrir une image », sur l'un des trois exemples, ou sur « Caméra en direct » pour compter les pièces filmées par la webcam. L'interface affiche :

- le nombre de pièces et le temps de calcul ;
- la photo avec les pièces entourées et numérotées ;
- les étapes du traitement en miniatures (cliquer dessus, ou touches 1 à 5, pour les agrandir) ;
- un tableau avec le diamètre et la circularité de chaque pièce. Cliquer sur une pièce, dans l'image ou dans le tableau, l'entoure en orange.

Les curseurs du panneau « Réglages » modifient les paramètres. Le comptage se met à jour aussitôt. « Revenir aux valeurs apprises » remet les valeurs de `parametres.json`. « Enregistrer le résultat » sauvegarde l'image annotée.

Raccourcis : Ctrl+O ouvrir, Ctrl+S enregistrer, Échap arrêter la caméra.

### Ligne de commande

```
.venv\Scripts\python compter.py images\exemple_6_pieces.jpg --afficher
```

Le nombre de pièces s'affiche dans le terminal et l'image des étapes est enregistrée dans `resultats/`. On peut donner plusieurs images à la suite.

### Photos d'exemple

| Image | Pièces réelles | Pièces trouvées |
|---|---|---|
| `images/exemple_6_pieces.jpg` | 6 | 6 |
| `images/exemple_14_pieces.jpg` | 14 | 14 |
| `images/pieces_reelles.png` | 24 | 22 |

Pour de meilleurs résultats, prendre la photo de dessus, sur un fond uni, avec des pièces peu superposées.

## Méthode

1. **Prétraitement :** redimensionnement à 500 pixels, niveaux de gris, flou gaussien.
2. **Extraction de caractéristiques :** seuillage adaptatif, contours externes, séparation des pièces qui se touchent par transformée de distance, puis calcul de l'aire et de la circularité (4π × Aire / Périmètre²).
3. **Apprentissage :** recherche sur grille des meilleurs seuils, parmi 36 288 combinaisons, sur 968 images d'entraînement.
4. **Reconnaissance :** les formes qui respectent les seuils sont entourées, numérotées et comptées.

![Étapes du traitement sur une photo de 24 pièces](resultats/fig_etapes.png)

## Limites

- Le programme oublie des pièces plus souvent qu'il n'en invente : 120 totaux trop bas et 27 trop hauts, sur 147 erreurs.
- Les cas difficiles sont les pièces superposées, les fonds texturés, les vues inclinées et les faibles contrastes.
- Seule la forme est analysée : un bouton ou un jeton rond serait compté comme une pièce.

## Organisation du projet

| Fichier | Rôle |
|---|---|
| `interface.py` | Interface graphique |
| `compter.py` | Comptage en ligne de commande |
| `detecteur.py` | Phases 1, 2 et 4 : prétraitement, extraction, reconnaissance |
| `entrainement.py` | Phase 3 : réglage des seuils et évaluation |
| `figures_rapport.py` | Création des figures du rapport |
| `parametres.json` | Seuils appris |
| `resultats.json`, `predictions_test.csv` | Résultats de l'évaluation |
| `images/` | Photos d'exemple et logos |
| `resultats/` | Images produites par le programme |

## Refaire l'évaluation

Le jeu de données n'est pas inclus dans le dépôt. Il n'est utile que pour relancer l'apprentissage ou recréer les figures.

1. Télécharger [Count Coins Image Dataset](https://www.kaggle.com/datasets/balabaskar/count-coins-image-dataset) sur Kaggle.
2. Le décompresser dans `dataset/`, pour obtenir :

```
dataset/
├── coins_count_values.csv
└── coins_images/
    └── coins_images/
        ├── all_coins/
        ├── euro_coins/
        └── ...
```

3. Lancer l'apprentissage (compter plus d'une heure), puis les figures :

```
.venv\Scripts\python entrainement.py
.venv\Scripts\python figures_rapport.py
```

## Sources

- Jeu de données : [Count Coins Image Dataset](https://www.kaggle.com/datasets/balabaskar/count-coins-image-dataset), Bala Baskar, Kaggle, domaine public (CC0). Les deux photos `exemple_*` en sont tirées.
- `images/pieces_reelles.png` : image « coins » de la bibliothèque [scikit-image](https://scikit-image.org).
- [Documentation OpenCV](https://docs.opencv.org)
