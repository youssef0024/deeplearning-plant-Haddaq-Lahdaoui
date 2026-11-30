"""
PlantGuard AI — Module 1 : Prétraitement des données
======================================================
Fonctions de chargement d'images, redimensionnement (224x224)
et Data Augmentation pour l'entraînement du modèle MobileNetV2.

Classes cibles (PlantVillage dataset) :
  0 - Tomato_Bacterial_spot
  1 - Tomato_Early_blight
  2 - Tomato_healthy
  3 - Tomato_Late_blight
"""

import os
import numpy as np
from pathlib import Path
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─── Constantes ─────────────────────────────────────────────────────────────
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
SEED        = 42

CLASS_NAMES = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
]

CLASS_LABELS = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# ─── Générateurs Keras ───────────────────────────────────────────────────────

def build_train_generator(train_dir: str, batch_size: int = BATCH_SIZE):
    """
    Retourne un ImageDataGenerator avec augmentation pour le jeu d'entraînement.
    Applique la normalisation MobileNetV2 (préprocess_input).
    """
    datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=False,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )
    generator = datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=True,
        seed=SEED,
    )
    return generator


def build_val_generator(val_dir: str, batch_size: int = BATCH_SIZE):
    """
    Retourne un ImageDataGenerator sans augmentation pour la validation.
    Applique uniquement la normalisation MobileNetV2.
    """
    datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
    )
    generator = datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=False,
        seed=SEED,
    )
    return generator


# ─── Prétraitement d'une image individuelle ──────────────────────────────────

def load_and_preprocess_image(image_source) -> np.ndarray:
    """
    Charge et prétraite une image unique pour l'inférence.

    Paramètres
    ----------
    image_source : str | Path | PIL.Image | np.ndarray
        Source de l'image (chemin, objet PIL ou tableau numpy BGR/RGB).

    Retourne
    --------
    np.ndarray : tableau de forme (1, 224, 224, 3), valeurs normalisées [-1, 1].
    """
    if isinstance(image_source, (str, Path)):
        img = Image.open(str(image_source)).convert("RGB")
    elif isinstance(image_source, np.ndarray):
        img = Image.fromarray(image_source.astype(np.uint8)).convert("RGB")
    elif isinstance(image_source, Image.Image):
        img = image_source.convert("RGB")
    else:
        raise TypeError(f"Type non supporté : {type(image_source)}")

    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)  # (1, 224, 224, 3)


def decode_predictions(probs: np.ndarray) -> list[dict]:
    """
    Décode le vecteur de probabilités en liste triée de dicts.

    Paramètres
    ----------
    probs : np.ndarray de forme (num_classes,)

    Retourne
    --------
    list[dict] : [{'class': ..., 'probability': ..., 'index': ...}, ...]
        Triée par probabilité décroissante.
    """
    results = [
        {"class": CLASS_NAMES[i], "probability": float(probs[i]), "index": i}
        for i in range(len(CLASS_NAMES))
    ]
    return sorted(results, key=lambda x: x["probability"], reverse=True)


# ─── Utilitaire dataset info ─────────────────────────────────────────────────

def dataset_summary(data_dir: str) -> dict:
    """
    Parcourt le dossier dataset et retourne les statistiques par classe.

    Retourne
    --------
    dict : {'class_name': {'count': int, 'path': str}, ...}
    """
    summary = {}
    base = Path(data_dir)
    for cls in CLASS_NAMES:
        cls_path = base / cls
        if cls_path.exists():
            files = list(cls_path.glob("*.jpg")) + list(cls_path.glob("*.png")) + list(cls_path.glob("*.JPG"))
            summary[cls] = {"count": len(files), "path": str(cls_path)}
        else:
            summary[cls] = {"count": 0, "path": str(cls_path)}
    return summary


if __name__ == "__main__":
    # Test rapide de prétraitement
    print("=== PlantGuard AI — Module Prétraitement ===")
    print(f"IMG_SIZE   : {IMG_SIZE}")
    print(f"BATCH_SIZE : {BATCH_SIZE}")
    print(f"Classes    : {CLASS_NAMES}")

    # Vérification de l'arborescence data/
    data_dir = Path(__file__).parent.parent / "data"
    if data_dir.exists():
        print(f"\n📂 Résumé dataset ({data_dir}):")
        for split in ["train", "val"]:
            split_dir = data_dir / split
            if split_dir.exists():
                s = dataset_summary(str(split_dir))
                print(f"  [{split}]")
                for cls, info in s.items():
                    print(f"    {cls}: {info['count']} images")
    else:
        print(f"\n⚠️  Dossier data/ introuvable ({data_dir}). Placez-y vos images.")
