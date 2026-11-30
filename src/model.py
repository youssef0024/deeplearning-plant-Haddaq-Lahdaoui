"""
PlantGuard AI — Module 2 : Architecture du Modèle
===================================================
Transfer Learning avec MobileNetV2 (ImageNet) :
  - Base convolutive gelée (feature extractor)
  - Tête de classification personnalisée (4 classes PlantVillage)

Fine-tuning progressif supporté via unfreeze_top_layers().
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.regularizers import l2

# ─── Constantes ─────────────────────────────────────────────────────────────
NUM_CLASSES   = 4
IMG_SHAPE     = (224, 224, 3)
DROPOUT_RATE  = 0.4
L2_REG        = 1e-4
DENSE_UNITS   = 256


# ─── Construction du modèle ────────────────────────────────________________  

def build_model(
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = DROPOUT_RATE,
    dense_units: int = DENSE_UNITS,
    l2_reg: float = L2_REG,
    freeze_base: bool = True,
) -> Model:
    """
    Construit et retourne le modèle PlantGuard basé sur MobileNetV2.
    """
    # Base MobileNetV2 pré-entraînée sur ImageNet
    base_model = MobileNetV2(
        input_shape=IMG_SHAPE,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = not freeze_base

    # Entrée
    inputs = tf.keras.Input(shape=IMG_SHAPE, name="image_input")

    # Feature extraction (en mode inférence pour BN de la base)
    x = base_model(inputs, training=False)

    # Tête de classification personnalisée
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dense(
        dense_units,
        activation="relu",
        kernel_regularizer=l2(l2_reg),
        name="dense_head",
    )(x)
    x = layers.Dropout(dropout_rate, name="dropout_head")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs, outputs, name="PlantGuard_MobileNetV2")
    return model


def compile_model(
    model: Model,
    learning_rate: float = 1e-3,
) -> Model:
    """
    Compile le modèle avec Adam, CategoricalCrossentropy et les métriques standard.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=[
            "accuracy",
            tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_accuracy"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def unfreeze_top_layers(model: Model, num_layers: int = 30, learning_rate: float = 1e-5) -> Model:
    """
    Dégèle les `num_layers` dernières couches du bloc MobileNetV2 pour le fine-tuning.
    Récupère la base MobileNetV2 de manière sécurisée par son nom.
    """
    # Recherche sécurisée du sous-modèle MobileNetV2 à l'intérieur du modèle global
    base_model = None
    for layer in model.layers:
        if "mobilenetv2" in layer.name:
            base_model = layer
            break
            
    if base_model is None:
        raise ValueError("❌ Erreur : Le modèle MobileNetV2 n'a pas été trouvé dans le modèle principal.")

    base_model.trainable = True

    # Geler tout sauf les `num_layers` dernières couches
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False
    for layer in base_model.layers[-num_layers:]:
        layer.trainable = True

    # Recompiler avec un LR plus faible
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=[
            "accuracy",
            tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_accuracy"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    print(f"✅ Fine-tuning activé : {num_layers} dernières couches dégelées (LR={learning_rate})")
    return model


def model_summary(model: Model) -> None:
    """Affiche un résumé détaillé du modèle."""
    model.summary(line_length=90)
    total_params      = model.count_params()
    trainable_p       = sum([tf.size(w).numpy() for w in model.trainable_weights])
    non_trainable_p = total_params - trainable_p
    print(f"\n📊 Paramètres entraînables   : {trainable_p:,}")
    print(f"📊 Paramètres gelés          : {non_trainable_p:,}")
    print(f"📊 Total                     : {total_params:,}")


if __name__ == "__main__":
    print("=== PlantGuard AI — Module Architecture ===")
    model = build_model(freeze_base=True)
    model = compile_model(model, learning_rate=1e-3)
    model_summary(model)