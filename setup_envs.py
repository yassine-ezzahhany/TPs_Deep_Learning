import os
import subprocess
import sys
import argparse

# List of TP folders
tps = [
    "TP1_vanishing_gradients",
    "TP2_CIFAR10_CNN",
    "TP3_FashionMNIST_CNN_DenseNet",
    "TP4_Transfer_Learning_CIFAR10",
    "TP5_Prediction_Electric_LSTM",
    "TP6_BiLSTM_IMDB",
    "TP7_RNN_Keras_Clothing",
    "TP8_Vehicle_MLP_Regression",
    "TP9_Transformers_LoRA"
]

def setup_venv(tp_folder):
    tp_path = os.path.abspath(tp_folder)
    if not os.path.exists(tp_path):
        print(f"❌ Dossier introuvable : {tp_folder}")
        return

    print(f"\n==================================================")
    print(f" Configuration de l'environnement pour {tp_folder}")
    print(f"==================================================")

    venv_path = os.path.join(tp_path, "venv")
    
    # 1. Create Virtual Environment
    if not os.path.exists(venv_path):
        print(f"Création de l'environnement virtuel dans {venv_path}...")
        try:
            subprocess.run([sys.executable, "-m", "venv", "venv"], cwd=tp_path, check=True)
            print("✅ Environnement virtuel créé avec succès.")
        except subprocess.CalledProcessError as e:
            print(f"❌ Erreur lors de la création de l'environnement virtuel : {e}")
            return
    else:
        print("ℹ️ L'environnement virtuel 'venv' existe déjà.")

    # 2. Determine python executable in venv
    if os.name == 'nt': # Windows
        python_exe = os.path.join(venv_path, "Scripts", "python.exe")
    else: # Linux/macOS
        python_exe = os.path.join(venv_path, "bin", "python")

    # 3. Install Requirements
    req_file = os.path.join(tp_path, "requirements.txt")
    if os.path.exists(req_file):
        print(f"Installation des dépendances depuis requirements.txt...")
        try:
            # Upgrade pip first inside venv using python -m pip to prevent lock issues on Windows
            subprocess.run([python_exe, "-m", "pip", "install", "--upgrade", "pip"], check=True)
            # Install requirements using python -m pip install
            subprocess.run([python_exe, "-m", "pip", "install", "-r", "requirements.txt"], cwd=tp_path, check=True)
            print("✅ Dépendances installées avec succès.")
        except subprocess.CalledProcessError as e:
            print(f"❌ Erreur lors de l'installation des dépendances : {e}")
    else:
        print("⚠️ Aucun fichier requirements.txt trouvé.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Configuration d'environnements virtuels isolés pour chaque TP.")
    parser.add_argument("--tp", type=int, choices=range(1, 10), help="Numéro du TP à configurer (1 à 9)")
    parser.add_argument("--all", action="store_true", help="Configurer tous les TPs (peut prendre du temps)")
    
    args = parser.parse_args()

    if args.all:
        for tp in tps:
            setup_venv(tp)
    elif args.tp:
        setup_venv(tps[args.tp - 1])
    else:
        # Interactive mode
        print("=== Script de configuration des environnements virtuels ===")
        print("Sélectionnez le TP à configurer :")
        for i, tp in enumerate(tps, 1):
            print(f" [{i}] {tp}")
        print(" [a] Configurer tous les TPs (Attention : long)")
        print(" [q] Quitter")
        
        choice = input("\nVotre choix : ").strip().lower()
        if choice == 'a':
            for tp in tps:
                setup_venv(tp)
        elif choice == 'q':
            sys.exit(0)
        else:
            try:
                idx = int(choice)
                if 1 <= idx <= 9:
                    setup_venv(tps[idx - 1])
                else:
                    print("Choix invalide.")
            except ValueError:
                print("Choix invalide.")
