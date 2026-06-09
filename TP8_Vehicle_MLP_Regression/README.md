# TP 8 : Vehicle Attributes, Fuel Consumption and Emission (MLP Regression)

Ce TP implémente un réseau de neurones de type Perceptron Multicouche (MLP) sous PyTorch pour réaliser une régression multi-variable prédisant la consommation de carburant et les émissions de $CO_2$ des véhicules en fonction de leurs attributs physiques (cylindrée, cylindres, transmission, type de carburant).

## Structure du projet
- `src/main.py` : Script principal. Il récupère de manière automatisée le jeu de données d'émissions de $CO_2$ du Canada (si absent), applique le codage One-Hot pour les variables catégorielles et standardise les entrées, construit le modèle MLP régularisé en PyTorch, s'entraîne avec des optimisateurs dynamiques, et évalue les performances via les scores R2 et RMSE.
- `requirements.txt` : Dépendances requises.
- `results/` : Dossier contenant les figures de perte d'entraînement, le graphe comparatif prédictions vs réalité et les poids du modèle final.

## Caractéristiques techniques de l'implémentation
1. **Prétraitement par Pipelines** : Utilisation de `ColumnTransformer` de Scikit-Learn combinant `StandardScaler` pour les variables numériques et `OneHotEncoder` pour les variables catégorielles afin de construire un vecteur d'entrée propre pour le MLP.
2. **Architecture du Réseau** :
   - Couche d'entrée linéaire.
   - Utilisation systématique de `BatchNorm1d` et `Dropout(0.2)` après les activations `ReLU` pour stabiliser l'apprentissage des features hétérogènes.
   - Couche finale linéaire sans activation (nécessaire pour la régression non bornée).
3. **Optimisation** : Algorithme d'optimisation Adam associé à un planificateur de réduction de taux d'apprentissage `ReduceLROnPlateau` basé sur la perte d'entraînement.
4. **Calcul de Métriques de Régression** : Évaluation quantitative par le coefficient de détermination $R^2$ et la racine de l'erreur quadratique moyenne (RMSE).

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
