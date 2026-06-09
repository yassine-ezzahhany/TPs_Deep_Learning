# TP 4 : Transfer Learning sur CIFAR-10 avec VGG-16

Ce TP implémente une stratégie d'apprentissage par transfert (Transfer Learning) en utilisant le modèle pré-entraîné VGG-16 sur ImageNet pour classifier le dataset CIFAR-10. Il met en œuvre un dégel progressif (fine-tuning multi-phases) et une optimisation de l'architecture du classifieur.

## Structure du projet
- `src/main.py` : Script d'entraînement multi-phases. Il charge le modèle VGG-16 pré-entraîné, modifie l'architecture avec un Pooling Moyen Adaptatif, entraîne le classifieur seul (Phase 1), dégèle partiellement les blocs convolutifs supérieurs (Phase 2), puis applique un dégel total avec des taux d'apprentissage discriminatifs et une décroissance cosinusoïdale (Phase 3).
- `requirements.txt` : Dépendances logicielles.
- `results/` : Dossier contenant les courbes d'apprentissage comparatives de perte et de précision et les poids du modèle final.

## Optimisations apportées
- **Global Average Pooling (GAP)** : Le classifieur d'origine de VGG-16 nécessite 25 millions de paramètres dans sa première couche linéaire. Nous l'avons remplacé par une couche `AdaptiveAvgPool2d((1, 1))` suivie d'une couche Dense de 256 unités. Cette modification réduit le nombre de paramètres de classification de 99,9%, accélère considérablement l'apprentissage et limite fortement l'overfitting.
- **Entraînement par étapes (discriminative learning)** :
  - Phase 1 : Tête de classification seule (lr = 1e-3).
  - Phase 2 : Dégel des blocs 4 & 5 avec des taux d'apprentissage faibles.
  - Phase 3 : Dégel complet avec Cosine Annealing (lr dégressif).
- **Stabilité & Vitesse** : Utilisation d'un sous-ensemble de données CIFAR-10 pour l'exécution rapide sur CPU/Colab sans compromis sur la validation théorique de la méthodologie.

## Comment exécuter le TP

1. Créez et activez un environnement virtuel isolé :
   ```bash
   # Création
   python -m venv venv

   # Activation
   # Sur Windows (PowerShell) :
   .\venv\Scripts\Activate.ps1
   # Sur Windows (CMD) :
   .\venv\Scripts\activate.bat
   # Sur Linux/macOS :
   source venv/bin/activate
   ```

2. Installez les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

3. Exécutez le script :
   ```bash
   python src/main.py
   ```
