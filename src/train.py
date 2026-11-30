"""
PlantGuard AI — Module 3 : Entraînement
========================================
Pipeline d'entraînement en deux phases :
  Phase 1 — Transfer Learning  : base MobileNetV2 gelée, LR = 1e-3, 20 epochs
  Phase 2 — Fine-tuning        : 30 dernières couches dégelées, LR = 1e-5, 10 epochs

Logs, checkpoints et rapport de métriques sauvegardés dans reports/ et models/.
Support GPU CUDA automatique via TensorFlow.
"""

import os
import json
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.models import load_model

# Imports internes
import sys
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing import build_train_generator, build_val_generator, CLASS_NAMES
from model import build_model, compile_model, unfreeze_top_layers

# ─── Chemins par défaut ──────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).parent.parent
DATA_DIR    = ROOT_DIR / "data"
MODELS_DIR  = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

MODEL_SAVE_PATH = str(MODELS_DIR / "plantguard_mobilenetv2.keras")

# ─── Hyperparamètres ─────────────────────────────────────────────────────────
EPOCHS_PHASE1  = 20
EPOCHS_PHASE2  = 10
BATCH_SIZE     = 32
LR_PHASE1      = 1e-3
LR_PHASE2      = 1e-5
PATIENCE_ES    = 7       # EarlyStopping patience
PATIENCE_RLR   = 3       # ReduceLROnPlateau patience
FINE_TUNE_LAYERS = 30    # Couches dégelées en Phase 2


def get_callbacks(phase: int) -> list:
    """
    Retourne les callbacks Keras pour une phase d'entraînement donnée.

    Callbacks inclus :
    - ModelCheckpoint : sauvegarde le meilleur modèle (val_accuracy)
    - EarlyStopping   : arrêt anticipé si val_accuracy stagne
    - ReduceLROnPlateau : réduit le LR si val_loss stagne
    - TensorBoard     : logs pour TensorBoard
    - CSVLogger       : exporte les métriques par epoch en CSV
    """
    log_dir = str(REPORTS_DIR / f"tb_logs_phase{phase}")

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=PATIENCE_ES,
            restore_best_weights=True,
            verbose=1,
            min_delta=1e-4,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=PATIENCE_RLR,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
        ),
        tf.keras.callbacks.CSVLogger(
            str(REPORTS_DIR / f"training_log_phase{phase}.csv"),
            append=False,
        ),
    ]


def plot_training_history(history_p1, history_p2=None, save_path: str = None):
    """
    Trace et sauvegarde les courbes d'entraînement (accuracy & loss).
    """
    acc  = history_p1.history["accuracy"]
    val_acc  = history_p1.history["val_accuracy"]
    loss = history_p1.history["loss"]
    val_loss = history_p1.history["val_loss"]

    if history_p2:
        acc      += history_p2.history["accuracy"]
        val_acc  += history_p2.history["val_accuracy"]
        loss     += history_p2.history["loss"]
        val_loss += history_p2.history["val_loss"]
        phase1_end = len(history_p1.history["accuracy"])
    else:
        phase1_end = None

    epochs_range = range(1, len(acc) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("PlantGuard AI — Courbes d'Entraînement", fontsize=14, fontweight="bold")

    # Accuracy
    axes[0].plot(epochs_range, acc, label="Train Accuracy", color="#4CAF50", linewidth=2)
    axes[0].plot(epochs_range, val_acc, label="Val Accuracy", color="#2196F3", linewidth=2, linestyle="--")
    if phase1_end:
        axes[0].axvline(x=phase1_end + 0.5, color="orange", linestyle=":", linewidth=1.5, label="Fine-tuning →")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(epochs_range, loss, label="Train Loss", color="#FF5722", linewidth=2)
    axes[1].plot(epochs_range, val_loss, label="Val Loss", color="#9C27B0", linewidth=2, linestyle="--")
    if phase1_end:
        axes[1].axvline(x=phase1_end + 0.5, color="orange", linestyle=":", linewidth=1.5, label="Fine-tuning →")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"📊 Graphique sauvegardé → {save_path}")
    plt.show()
    plt.close()


def evaluate_and_report(model, val_gen, save_path: str = None) -> dict:
    """
    Évalue le modèle sur le jeu de validation et génère un rapport JSON.
    """
    from sklearn.metrics import classification_report, confusion_matrix
    import seaborn as sns

    print("\n🔍 Évaluation finale sur le jeu de validation...")
    val_gen.reset()

    # Prédictions
    y_pred_probs = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes[:len(y_pred)]

    # Rapport de classification
    report = classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
    )
    print("\n" + classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="YlOrRd",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        ax=ax
    )
    ax.set_title("Matrice de Confusion — PlantGuard AI")
    ax.set_ylabel("Réel")
    ax.set_xlabel("Prédit")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    cm_path = str(REPORTS_DIR / "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    print(f"🗂️  Matrice de confusion → {cm_path}")
    plt.close()

    # Sauvegarde JSON
    if save_path:
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"📄 Rapport JSON → {save_path}")

    return report


def train(
    train_dir: str = None,
    val_dir: str   = None,
    skip_finetune: bool = False,
):
    """
    Pipeline d'entraînement complet (Phase 1 + Phase 2 optionnelle).
    """
    # ── Initialisation ──────────────────────────────────────────────────────
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_dir = train_dir or str(DATA_DIR / "train")
    val_dir   = val_dir   or str(DATA_DIR / "val")

    # ── GPU Info ────────────────────────────────────────────────────────────
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"🖥️  GPU détecté : {gpus[0].name}")
    else:
        print("💻 Aucun GPU — Entraînement sur CPU (plus lent)")

    # ── Générateurs de données ───────────────────────────────────────────────
    print(f"\n📂 Chargement des données depuis {train_dir}")
    train_gen = build_train_generator(train_dir, BATCH_SIZE)
    val_gen   = build_val_generator(val_dir, BATCH_SIZE)

    print(f"   Train : {train_gen.samples} images | {train_gen.num_classes} classes")
    print(f"   Val   : {val_gen.samples} images   | {val_gen.num_classes} classes")

    # ── Vérification et gestion Phase 1 / Phase 2 ───────────────────────────
    history_p1 = None

    if os.path.exists(MODEL_SAVE_PATH):
        print(f"\n🔄 Modèle de la Phase 1 déjà trouvé à : {MODEL_SAVE_PATH}")
        print("⚡ Chargement direct du modèle existant pour passer à la Phase 2 (Fine-Tuning)...")
        model = load_model(MODEL_SAVE_PATH)
        # Note : history_p1 est simulé/ignoré si on recharge un modèle déjà entraîné
    else:
        # ── Phase 1 : Transfer Learning ───────────────────────────────────────
        print("\n" + "="*55)
        print(" Phase 1 — Transfer Learning (base MobileNetV2 gelée)")
        print("="*55)

        model = build_model(freeze_base=True)
        model = compile_model(model, learning_rate=LR_PHASE1)
        model.summary(line_length=85)

        t0 = time.time()
        history_p1 = model.fit(
            train_gen,
            epochs=EPOCHS_PHASE1,
            validation_data=val_gen,
            callbacks=get_callbacks(phase=1),
            verbose=1,
        )
        print(f"\n⏱️  Phase 1 terminée en {(time.time()-t0)/60:.1f} min")

    history_p2 = None

    # ── Phase 2 : Fine-Tuning ───────────────────────────────────────────────
    if not skip_finetune:
        print("\n" + "="*55)
        print(" Phase 2 — Fine-Tuning (30 dernières couches dégelées)")
        print("="*55)

        model = unfreeze_top_layers(model, num_layers=FINE_TUNE_LAYERS, learning_rate=LR_PHASE2)

        t1 = time.time()
        history_p2 = model.fit(
            train_gen,
            epochs=EPOCHS_PHASE2,
            validation_data=val_gen,
            callbacks=get_callbacks(phase=2),
            verbose=1,
        )
        print(f"\n⏱️  Phase 2 terminée en {(time.time()-t1)/60:.1f} min")

    # ── Sauvegarde finale ───────────────────────────────────────────────────
    model.save(MODEL_SAVE_PATH)
    print(f"\n💾 Modèle final sauvegardé → {MODEL_SAVE_PATH}")

    # ── Visualisation (si l'historique P1 est disponible) ────────────────────
    if history_p1 is not None:
        plot_training_history(
            history_p1,
            history_p2,
            save_path=str(REPORTS_DIR / "training_curves.png"),
        )
    else:
        print("ℹ️ Tracé des courbes ignoré car le modèle a été chargé directement depuis le disque.")

    # ── Rapport d'évaluation ────────────────────────────────────────────────
    evaluate_and_report(
        model,
        val_gen,
        save_path=str(REPORTS_DIR / "classification_report.json"),
    )

    print("\n✅ Entraînement terminé avec succès !")
    print(f"   Modèle : {MODEL_SAVE_PATH}")
    print(f"   Rapports : {REPORTS_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PlantGuard AI — Entraînement")
    parser.add_argument("--train_dir",     type=str, default=None, help="Chemin dossier train")
    parser.add_argument("--val_dir",       type=str, default=None, help="Chemin dossier val")
    parser.add_argument("--skip_finetune", action="store_true",    help="Ignorer le fine-tuning")
    args = parser.parse_args()

    train(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        skip_finetune=args.skip_finetune,
    )