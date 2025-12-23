# Projet de Traitement d'Images

Ce projet est une boîte à outils en ligne de commande (CLI) pour appliquer une variété d'algorithmes de traitement d'images. Elle fournie une interface interactive permet de manipuler une image en choisissant des traitements classés par catégories, de personnaliser leurs paramètres, et de visualiser les résultats.

## Fonctionnalités

- **Interface en Ligne de Commande Interactive :** Une CLI basée sur des menus pour une utilisation simple et intuitive, améliorée avec la bibliothèque `rich`.
- **Personnalisation des Paramètres :** Pour chaque algorithme individuel, l'utilisateur peut définir ses propres paramètres (gamma, taille du noyau, seuil, etc.).
- **Exécution Groupée :** Appliquez tous les algorithmes d'une catégorie ou même l'ensemble des algorithmes disponibles en une seule commande.
- **Barres de Progression :** Suivez l'avancement des traitements groupés grâce à une barre de progression claire.
- **Rapports HTML :** Générez automatiquement un rapport HTML auto-contenu après une exécution groupée pour visualiser et comparer facilement l'image originale et tous les résultats.
- **Navigation Facile :** Options pour revenir en arrière ou quitter disponibles à chaque étape du processus.
- **Structure de Projet Claire :** Le code source, les images de résultats et les rapports sont organisés dans des dossiers dédiés.

## Algorithmes Implémentés

Voici la liste des algorithmes de traitement d'images disponibles, classés par catégorie :

#### 1. Gestion de l'histogramme & Ponctuel

Ici, on travaille sur la dynamique de l'image (l'étalement des niveaux de gris).

- **Étirement linéaire & Saturation :** Pour redonner du punch à une image trop sombre ou trop "grise".
- **Correction Gamma :** Ajustement non-linéaire de la luminosité (typiquement pour les écrans).
- **Égalisation d'histogramme :** Pour aplatir l'histogramme et maximiser le contraste global.
- **Opérations arithmétiques :** Addition d'images ou interpolation (plus proche voisin) pour le redimensionnement.
- _Note : L'implémentation utilise des **LUT (Look Up Table)** pour optimiser les calculs sur les 256 niveaux de gris._

#### 2. Filtrage Spatial (Convolution)

Application de masques sur le voisinage des pixels.

- **Filtres Passe-bas (Moyenneur, Gaussien) :** Pour lisser l'image et atténuer le bruit. J'ai intégré le noyau Gaussien 5x5 spécifique (somme des coefficients = 98).
- **Filtres non-linéaires :** Le filtre **Médian** (redoutable contre le bruit "poivre et sel") ainsi que les filtres Min et Max.
- _Note : Contrairement aux filtres linéaires, le Médian ne peut pas s'implémenter par un produit de convolution._

#### 3. Détection de Contours

Recherche des variations brusques d'intensité (discontinuités).

- **Gradients (Sobel, Roberts) :** Calcul de la magnitude et de la direction du gradient à l'aide de la dérivée première.
- **Laplacien :** Utilisation de la dérivée seconde pour détecter les passages par zéro (plus précis mais sensible au bruit).
- **Transformée de Hough :** Pour extraire des lignes géométriques. J'utilise la représentation polaire $(\rho, \theta)$ pour gérer les droites verticales sans avoir de pente infinie.

#### 4. Segmentation

Le but est ici d'isoler des objets ou de diviser l'image en zones homogènes.

- **Seuillage (Otsu & Adaptatif) :** Passage en binaire. Otsu calcule automatiquement le seuil optimal en minimisant la variance intra-classe. Le seuillage adaptatif, lui, s'ajuste aux variations d'éclairage local.
- **K-Means :** Groupement des pixels en $k$ classes selon leur intensité.
- **Croissance de région :** On part d'un pixel "germe" (seed) et on étend la zone selon un critère de similarité.

#### 5. Domaine Fréquentiel (Fourier)

Passage dans l'espace des fréquences via la FFT.

- **Visualisation du Spectre :** Affichage de la norme en échelle logarithmique $\log(1 + |F(u,v)|)$ pour que ce soit lisible.
- **Filtrage par multiplication :** On applique des masques circulaires (Passe-bas/Passe-haut) directement dans le spectre avant de revenir dans le domaine spatial par FFT inverse.

## Structure du Projet

Le projet est organisé comme suit pour une meilleure clarté :

```
.
├── main.py             # Script principal interactif pour lancer les traitements
├── requirements.txt    # Liste des dépendances Python
├── README.md           # Ce fichier
├── src/                # Dossier contenant tous les modules de code source
│   ├── constraste.py
│   ├── convolution.py
│   ├── contours.py
│   ├── segmentation.py
│   ├── transforme_fourrier.py
│   └── image.png       # L'image par défaut utilisée par l'application
└── results/            # Dossier où sont sauvegardées toutes les images générées
    ├── contraste/
    ├── convolution/
    ├── contours/
    ├── segmentation/
    └── fourier/
```

## Prérequis

- **Python 3.8** ou une version plus récente.
- `pip` pour l'installation des dépendances.

## Installation

1.  Clonez (ou téléchargez) ce dépôt sur votre machine locale.
2.  Ouvrez un terminal et naviguez jusqu'à la racine du projet.
3.  Installez les dépendances nécessaires en utilisant le fichier `requirements.txt` :
    ```bash
    pip install -r requirements.txt
    ```

## Utilisation

Pour lancer l'application, exécutez le script `main.py` depuis la racine du projet :

```bash
python3 main.py
```

- Un menu d'aide s'affichera au démarrage.
- Suivez les instructions pour sélectionner une image.
- Naviguez dans les menus en utilisant les numéros correspondants à vos choix.
- Lorsque vous sélectionnez un algorithme spécifique, vous aurez la possibilité de personnaliser ses paramètres.
- À la fin d'une exécution groupée, un rapport `report_JJMMHH_HHMMSS.html` sera généré à la racine du projet si vous l'acceptez.

## Dépendances

Ce projet utilise les bibliothèques Python suivantes :

- **Pillow** : Pour la manipulation d'images (ouverture, sauvegarde, manipulation de pixels).
- **NumPy** : Pour les calculs numériques, notamment pour la Transformée de Fourier.
- **Rich** : Pour créer une interface en ligne de commande riche et esthétique (couleurs, panneaux, barres de progression).
