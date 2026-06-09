# TP 2 : Custom CNN sur CIFAR-10

Ce TP a pour objectif de concevoir un réseau de neurones convolutif (CNN) optimisé à partir de zéro (from scratch) pour classifier les images couleur du dataset CIFAR-10. Il introduit des techniques avancées pour lutter contre le surapprentissage et améliorer la généralisation du modèle.

## Structure du projet
- `src/main.py` : Script d'entraînement complet. Il définit les couches de Data Augmentation, conçoit une architecture VGG-style avec Batch Normalization et Dropout, gère l'entraînement avec réduction de learning rate et arrêt précoce (Early Stopping), puis évalue les performances via un rapport de classification et une matrice de confusion.
- `requirements.txt` : Dépendances logicielles.
- `results/` : Dossier contenant les figures de courbes d'entraînement, la matrice de confusion normalisée et le rapport textuel.

## Améliorations par rapport au code original
1. **Architecture améliorée** : Passage d'un CNN simple à une architecture VGG à 3 blocs convolutifs doubles avec plus de filtres (32 -> 64 -> 128).
2. **Normalisation & Régularisation** : Ajout systématique de couches `BatchNormalization` après chaque convolution, et de `Dropout` après chaque max-pooling (0.2 -> 0.3 -> 0.4) et couche dense (0.5).
3. **Data Augmentation** : Ajout de transformations d'images en ligne (RandomFlip, RandomRotation, RandomZoom) directement intégrées dans le modèle séquentiel.
4. **Callbacks d'Optimisation** : Utilisation de `ReduceLROnPlateau` pour réduire le learning rate en cas de stagnation de la validation loss, et `EarlyStopping` pour éviter le surapprentissage prolongé.
5. **Rapport de confusion clair** : Tracé d'une matrice de confusion avec les étiquettes en texte ('avion', 'voiture', etc.) au lieu d'indices numériques bruts.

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

2. Installez les dépendances nécessaires :
   ```bash
   pip install -r requirements.txt
   ```

3. Exécutez le script d'entraînement :
   ```bash
   python src/main.py
   ```
