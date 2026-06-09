# TP 3 : Classification d'images sur Fashion-MNIST

Ce TP met en œuvre deux approches de classification d'images pour le dataset Fashion-MNIST (10 classes d'articles de mode en niveaux de gris) :
1. **From Scratch (FashionCNN)** : Un réseau de neurones convolutif personnalisé construit avec PyTorch, stabilisé par `BatchNorm2d` et régularisé par `Dropout`.
2. **Transfer Learning (ResNet18)** : Une architecture pré-entraînée sur ImageNet, adaptée aux images à canal unique grâce à un transformateur personnalisé qui duplique les canaux (1 canal -> 3 canaux) et applique un pooling adaptatif pour la classification.

## Structure du projet
- `src/main.py` : Script d'entraînement et d'évaluation pour les deux modèles. Il implémente les boucles d'apprentissage PyTorch complètes et génère des courbes comparatives.
- `requirements.txt` : Dépendances PyTorch et utilitaires.
- `results/` : Dossier contenant les figures de courbes de perte et de précision pour chaque modèle.

## Optimisations apportées
- **FashionCNN** : Intégration de Batch Normalization après les couches de convolution, et réduction du taux de dropout (0.25) pour conserver la capacité de représentation.
- **Transfer Learning** : Afin d'éviter les lenteurs extrêmes du redimensionnement (28x28 -> 224x224) sur les 60 000 images sur CPU, le script utilise un sous-ensemble (Subset) représentatif pour démontrer la convergence ultra-rapide de l'apprentissage par transfert.
- **Visualisation** : Suivi des métriques de validation à chaque époque et sauvegarde des courbes de perte et de précision.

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

3. Exécutez le script principal :
   ```bash
   python src/main.py
   ```
