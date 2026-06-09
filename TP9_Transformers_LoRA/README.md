# TP 9 : Transformers et Fine-Tuning Efficace (PEFT / LoRA)

Ce TP démontre le concept de fine-tuning efficace en termes de paramètres (PEFT - Parameter-Efficient Fine-Tuning) en utilisant l'adaptation de bas rang (LoRA - Low-Rank Adaptation) pour adapter un modèle de langage pré-entraîné (Transformer) à une tâche de classification d'émotions.

## Structure du projet
- `src/main.py` : Script d'entraînement principal. Il charge un modèle léger de type BERT (`bert-tiny`), configure l'adaptateur LoRA avec la classe `LoraConfig` de la bibliothèque `peft`, injecte les adaptateurs dans les projections d'attention du modèle de base, effectue l'entraînement avec la classe `Trainer` d'Hugging Face sur un ensemble d'émotions, puis sauvegarde les poids légers des adaptateurs entraînés.
- `requirements.txt` : Dépendances requises (Transformers, Peft, Datasets, PyTorch).
- `results/` : Dossier contenant le modèle d'adaptateur sauvegardé (`lora_adapter`) et les métriques d'évaluation.

## Caractéristiques techniques de l'implémentation
1. **LoRA Configuration** :
   - Cible les projections d'attention (`query` et `value`).
   - Utilisation d'un rang $r = 8$ pour limiter drastiquement les calculs.
   - Facteur d'échelle `lora_alpha = 16`.
2. **Paramètres Entraînables minimisés** : Gel complet des paramètres du modèle de base ($W_0$). Seules les matrices adaptatrices $A$ et $B$ sont entraînées, représentant environ **0,6%** des paramètres globaux du modèle, réduisant considérablement la consommation de mémoire VRAM.
3. **Execution rapide** : Utilisation du modèle compact `bert-tiny` (seulement ~17 Mo) garantissant un apprentissage stable et instantané sur CPU ou GPU.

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

3. Exécutez le script d'entraînement :
   ```bash
   python src/main.py
   ```
