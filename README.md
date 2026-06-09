# Travaux Pratiques (TPs) de Deep Learning - Module FSTS

Ce dossier contient l'ensemble des travaux pratiques (TPs) du module de Deep Learning, réorganisés, optimisés et isolés dans des environnements dédiés pour éviter tout conflit de dépendances.

---

## 📂 Structure du dossier

Chaque TP possède son propre dossier structuré de la manière suivante :
- `src/main.py` : Le code source Python optimisé.
- `requirements.txt` : Les dépendances spécifiques au TP.
- `README.md` : Guide explicatif des optimisations et consignes d'exécution.

---

## 🛠️ Configuration Automatique des Environnements (Recommandé)

Pour faciliter le travail de correction, un script centralisé de configuration `setup_envs.py` est fourni à la racine de ce dossier. Il se charge de :
1. Créer l'environnement virtuel local `venv` spécifique au TP sélectionné.
2. Mettre à jour `pip` dans cet environnement pour éviter les conflits sous Windows.
3. Installer l'ensemble des dépendances nécessaires.

### Comment utiliser le script :

1. Ouvrez un terminal dans ce dossier (`Tps_deepLearning/`).
2. Lancez le script en mode interactif :
   ```bash
   python setup_envs.py
   ```
   *Suivez ensuite les instructions à l'écran pour choisir le TP à configurer.*

3. **Alternative en ligne de commande** :
   - Pour configurer un TP spécifique (ex: TP 1) :
     ```bash
     python setup_envs.py --tp 1
     ```
   - Pour configurer tous les TPs d'un coup (Attention : cette opération télécharge beaucoup de packages et peut prendre du temps) :
     ```bash
     python setup_envs.py --all
     ```

---

## 🚀 Comment exécuter un TP individuellement

Une fois l'environnement configuré via le script ci-dessus, vous pouvez lancer le TP en suivant ces étapes simples :

1. Déplacez-vous dans le dossier du TP concerné (ex: `TP1_vanishing_gradients`) :
   ```bash
   cd TP1_vanishing_gradients
   ```

2. Activez l'environnement virtuel local :
   - **Sur Windows (PowerShell) :**
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **Sur Windows (CMD) :**
     ```cmd
     .\venv\Scripts\activate.bat
     ```
   - **Sur Linux / macOS :**
     ```bash
     source venv/bin/activate
     ```

3. Exécutez le script d'entraînement :
   ```bash
   python src/main.py
   ```

---

## 📊 Rapport de Synthèse Comparative
Un rapport global comparant les anciennes et les nouvelles performances, et décrivant en détail les axes d'améliorations et les bugs résolus est disponible à la racine du dossier de travail :
*   [Rapport_TPs_Deep_Learning.md](../Rapport_TPs_Deep_Learning.md) (Version Markdown)
*   [Rapport_TPs_Deep_Learning.html](../Rapport_TPs_Deep_Learning.html) (Version HTML Premium)
