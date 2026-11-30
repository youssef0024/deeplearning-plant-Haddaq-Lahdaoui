import random
import shutil
from pathlib import Path

# 1. Racine du projet (remonte d'un niveau car ce script est dans src/)
ROOT_DIR = Path(__file__).resolve().parent.parent

# 2. Chemins exacts selon ton arborescence VS Code
SOURCE_DIR = ROOT_DIR / "PlantVillage"
TRAIN_DIR  = ROOT_DIR / "data" / "train"
VAL_DIR    = ROOT_DIR / "data" / "val"

# 3. Les 4 classes exactes attendues par preprocessing.py
TARGET_CLASSES = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
]

SPLIT_RATIO = 0.8  # 80% train, 20% val
SEED = 42


def split_data():
    random.seed(SEED)

    if not SOURCE_DIR.exists():
        print(f"❌ Dossier source introuvable : {SOURCE_DIR}")
        return

    print(f"📂 Source : {SOURCE_DIR}")
    print(f"🎯 Cibles : {TRAIN_DIR} (80%) & {VAL_DIR} (20%)\n")

    for class_name in TARGET_CLASSES:
        src_class_dir = SOURCE_DIR / class_name
        if not src_class_dir.exists():
            print(f"⚠️ Dossier introuvable : {src_class_dir}")
            continue

        # Récupérer toutes les images sans toucher aux originaux
        images = sorted([
            f for f in src_class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ])
        random.shuffle(images)

        # Séparation 80% / 20%
        split_idx = int(len(images) * SPLIT_RATIO)
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]

        # Créer les sous-dossiers de destination
        dst_train = TRAIN_DIR / class_name
        dst_val = VAL_DIR / class_name
        dst_train.mkdir(parents=True, exist_ok=True)
        dst_val.mkdir(parents=True, exist_ok=True)

        # Copier les fichiers (les originaux dans PlantVillage restent intacts)
        for img in train_imgs:
            shutil.copy2(img, dst_train / img.name)
        for img in val_imgs:
            shutil.copy2(img, dst_val / img.name)

        print(f"✅ {class_name:25s} → Train: {len(train_imgs):4d} | Val: {len(val_imgs):4d}")

    print("\n🎉 Copie et répartition terminées ! Les originaux dans PlantVillage sont conservés.")


if __name__ == "__main__":
    split_data()