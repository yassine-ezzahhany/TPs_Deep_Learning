# TP 5 : Prédiction de la Consommation Électrique par Stacked LSTM avec Attention

Ce TP implémente un modèle réseau de neurones récurrent à mémoire court/long terme empilé (Stacked LSTM) augmenté d'un mécanisme d'attention temporelle pour réaliser des prévisions multivariées sur la consommation d'électricité d'un foyer.

## Structure du projet
- `src/main.py` : Script d'exécution principal. Il s'occupe de télécharger automatiquement le jeu de données depuis le dépôt UCI (si absent), de prétraiter les séries chronologiques, de créer des fenêtres temporelles de 60 minutes, de définir et d'entraîner le modèle Attention-LSTM sur GPU ou CPU, puis de générer des rapports statistiques.
- `requirements.txt` : Dépendances nécessaires (PyTorch, Pandas, Scikit-Learn).
- `results/` : Dossier contenant les figures de prévision, l'historique des pertes et les poids du meilleur modèle.

## Optimisations par rapport au code original
1. **Téléchargement automatique** : Script autonome capable de récupérer, d'extraire et de nettoyer automatiquement le dataset brut de consommation électrique de 120 Mo s'il n'est pas présent localement.
2. **Mécanisme d'attention temporelle** : Au lieu d'extraire uniquement le dernier état caché `lstm_out[:, -1, :]` du LSTM (ce qui provoque une perte de contexte sur de longues séquences), le modèle projette les états cachés pour calculer des poids d'importance et en faire la somme pondérée (Context Vector), augmentant ainsi la précision.
3. **Chargement de données PyTorch** : Utilisation des structures `TensorDataset` et `DataLoader` pour bénéficier d'un shuffling des mini-batches à chaque époque d'entraînement.
4. **Validation et Suivi des pertes** : Split 80/10/10 pour surveiller la validation loss et stopper l'entraînement au meilleur point (sauvegarde des meilleurs poids).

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

2. Installez les dépendances requises :
   ```bash
   pip install -r requirements.txt
   ```

3. Exécutez le script principal :
   ```bash
   python src/main.py
   ```
