# TP 1 : Vanishing & Exploding Gradients

Ce TP étudie le phénomène de disparition et d'explosion du gradient dans les réseaux de neurones profonds, et démontre l'impact des fonctions d'activation, de l'initialisation des poids et de la normalisation par lots (Batch Normalization).

## Structure du projet
- `src/main.py` : Script principal pour générer les données synthétiques, définir et entraîner trois modèles profonds (Sigmoid, ReLU, et ReLU avec BatchNorm + He Initializer), suivre les gradients de chaque couche à chaque époque et générer les graphiques de performance.
- `requirements.txt` : Dépendances requises.
- `results/` : Dossier généré contenant les graphiques comparatifs.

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

2. Installez les dépendances requises dans l'environnement virtuel :
   ```bash
   pip install -r requirements.txt
   ```

3. Lancez l'entraînement et l'analyse :
   ```bash
   python src/main.py
   ```

## Résultats attendus
Le script produit deux graphiques clés sous `results/` :
- `training_performance.png` : Compare les courbes de perte (Loss) d'entraînement et d'exactitude (Accuracy) de validation. On observe que le modèle Sigmoid stagne en raison du gradient évanescent, tandis que ReLU converge et ReLU + BatchNorm + He converge encore plus rapidement et de manière stable.
- `gradient_flow_comparison.png` : Affiche sur une échelle logarithmique la norme des gradients des poids de chaque couche. On observe que pour la Sigmoid, le gradient s'effondre exponentiellement de la dernière couche vers la première (input layer), alors que pour ReLU + BatchNorm, les gradients restent stables à toutes les profondeurs.
