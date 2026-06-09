# TP 7 : Analyse de Sentiment de Critiques de Vêtements (Keras RNN)

Ce TP conçoit un système d'analyse de sentiments basé sur un réseau de neurones récurrents GRU bidirectionnels pour classifier les critiques textuelles du dataset d'e-commerce de vêtements (`Clothing-Review.csv`).

## Structure du projet
- `src/main.py` : Script principal. Il localise le dataset dans le workspace, applique un nettoyage de texte rigoureux (tokenisation puis lemmatisation via NLTK, suppression des mots vides et de la ponctuation), fusionne proprement les champs textuels, construit et entraîne le modèle RNN (GRU), puis l'évalue sur l'ensemble de test.
- `requirements.txt` : Dépendances nécessaires.
- `results/` : Dossier contenant les figures de performances d'entraînement et le rapport d'évaluation.

## Bugs résolus et optimisations
1. **Correction du bug de lemmatisation** : Le code original appelait `lemmatize` sur la phrase entière, ce qui n'effectuait aucune lemmatisation. Le nouveau code tokenise la phrase en mots avec `word_tokenize` de NLTK, applique la lemmatisation sur chaque mot, puis reforme le texte.
2. **Correction du bug de concaténation** : La concaténation de type `Title+Review Text+Class Name` sans espace fusionnait les mots des fins et débuts de colonnes. Les colonnes sont maintenant jointes avec un séparateur d'espace.
3. **Remplacement de SimpleRNN par GRU bidirectionnel** : L'utilisation de `SimpleRNN` entraînait une disparition rapide du gradient sur les phrases. L'utilisation d'une couche `GRU` bidirectionnelle avec dropout récurrent permet de conserver l'information à long terme et d'améliorer grandement l'exactitude.
4. **Allongement de la séquence** : La longueur maximale des séquences a été portée à 80 (au lieu de 40) afin de conserver la majorité des critiques sans troncature excessive.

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
