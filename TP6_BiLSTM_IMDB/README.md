# TP 6 : Analyse de Sentiment sur IMDB par BiLSTM

Ce TP implémente un modèle de classification de textes pour l'analyse des sentiments sur le dataset d'avis de films IMDB. Il utilise un réseau de neurones récurrents LSTM bidirectionnels empilés, précédé d'une couche convolutive 1D (Conv1D) pour la réduction de dimension temporelle et l'extraction de motifs locaux.

## Structure du projet
- `src/main.py` : Script d'entraînement principal. Il télécharge le dataset IMDB, applique la vectorisation de texte (TextVectorization), définit le modèle avec Conv1D et BiLSTM régularisé, s'entraîne avec des callbacks de contrôle et évalue les performances.
- `requirements.txt` : Dépendances nécessaires.
- `results/` : Dossier contenant les figures de performances d'apprentissage et le rapport d'évaluation.

## Optimisations apportées
1. **Contrôle du Vocabulaire & Séquençage** : Limitation de la taille du dictionnaire à 15 000 tokens et augmentation de la longueur de séquence à 150 (pour capturer de plus longs contextes).
2. **Couche Conv1D Pré-LSTM** : Ajout d'une couche `Conv1D` de taille de noyau 5 et d'un `MaxPooling1D` avant les couches récurrentes. Cela extrait des n-grams locaux et réduit de moitié la longueur temporelle de la séquence, accélérant l'entraînement de 2x et stabilisant le gradient.
3. **Régularisation Anti-Overfitting** :
   - Ajout de `SpatialDropout1D(0.3)` après la couche d'Embedding pour désactiver des canaux de caractéristiques entiers.
   - Ajout de dropout classique (0.25) et de recurrent dropout (0.2) dans les couches LSTM.
   - Ajout de `Dropout(0.5)` avant la décision finale.
4. **Callbacks de Convergence** : Intégration de `EarlyStopping` et `ReduceLROnPlateau` pour arrêter l'apprentissage dès que la validation loss commence à remonter, sauvegardant ainsi les meilleurs poids.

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
