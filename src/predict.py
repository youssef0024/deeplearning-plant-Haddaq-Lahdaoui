"""
PlantGuard AI — Module 4 : Inférence
======================================
Chargement du modèle entraîné et prédiction de maladies sur une image.

Fournit :
  - predict_image()       : prédiction unique avec score de confiance
  - predict_batch()       : prédiction sur plusieurs images
  - PlantGuardPredictor   : classe singleton (chargement unique du modèle)

Recommandations agronomiques intégrées par classe prédite.
"""

import numpy as np
from pathlib import Path
from typing import Union
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).parent))
from preprocessing import load_and_preprocess_image, decode_predictions, CLASS_NAMES

# ─── Chemin modèle par défaut ────────────────────────────────────────────────
DEFAULT_MODEL_PATH = str(Path(__file__).parent.parent / "models" / "plantguard_mobilenetv2.keras")

# ─── Recommandations agronomiques ───────────────────────────────────────────
RECOMMENDATIONS = {
    "Tomato_Bacterial_spot": {
        "severity": "⚠️ Modérée",
        "description": (
            "Tache bactérienne causée par *Xanthomonas campestris*. "
            "Se manifeste par de petites taches brun foncé entourées d'un halo jaunâtre."
        ),
        "actions": [
            "🌿 Retirer et détruire immédiatement les feuilles infectées.",
            "💧 Éviter l'irrigation par aspersion — privilégier l'irrigation au goutte-à-goutte.",
            "🧪 Appliquer un fongicide à base de cuivre (Bouillie Bordelaise).",
            "🔄 Pratiquer la rotation des cultures sur 2–3 ans.",
            "🌱 Utiliser des semences certifiées et des variétés résistantes.",
        ],
        "urgency": "Traitement sous 48–72 h recommandé.",
        "color": "#FF8C00",
    },
    "Tomato_Early_blight": {
        "severity": "⚠️ Modérée à Élevée",
        "description": (
            "Alternariose précoce causée par *Alternaria solani*. "
            "Taches concentriques brunes en forme de cible sur les vieilles feuilles."
        ),
        "actions": [
            "✂️ Éliminer les feuilles du bas présentant des symptômes.",
            "🌬️ Améliorer la circulation d'air entre les plants (taille, espacement).",
            "🧪 Appliquer du mancozèbe ou du chlorothalonil de manière préventive.",
            "🌧️ Éviter les excès d'humidité foliaire — irriguer le matin.",
            "🍅 Récolter les fruits sains avant contamination avancée.",
        ],
        "urgency": "Traitement hebdomadaire préventif recommandé.",
        "color": "#FF5722",
    },
    "Tomato_healthy": {
        "severity": "✅ Saine",
        "description": (
            "Plante en bonne santé ! Aucun signe de maladie détecté. "
            "Continuez vos bonnes pratiques culturales."
        ),
        "actions": [
            "💧 Maintenir une irrigation régulière et contrôlée.",
            "🌿 Surveiller régulièrement l'apparition de nouveaux symptômes.",
            "🧹 Maintenir la propreté de la parcelle (mauvaises herbes, résidus).",
            "🔬 Effectuer des analyses de sol périodiques.",
            "🌞 Assurer une bonne exposition au soleil (6–8 h/jour).",
        ],
        "urgency": "Aucune action urgente requise.",
        "color": "#4CAF50",
    },
    "Tomato_Late_blight": {
        "severity": "🔴 Élevée — Urgente",
        "description": (
            "Mildiou tardif causé par *Phytophthora infestans*. "
            "Maladie très agressive pouvant détruire une récolte entière en quelques jours. "
            "Taches huileuses verdâtres évoluant vers le brun-noir."
        ),
        "actions": [
            "🚨 ISOLER immédiatement les plantes atteintes pour éviter la propagation.",
            "🗑️ Détruire (brûler) les plantes fortement infectées — NE PAS COMPOSTER.",
            "🧪 Appliquer du métalaxyl ou du cymoxanil en traitement d'urgence.",
            "🌧️ Réduire drastiquement l'humidité foliaire — couvrir si possible.",
            "📢 Alerter les parcelles voisines — la maladie se propage par le vent.",
            "🔄 Rotation des cultures obligatoire la saison suivante.",
        ],
        "urgency": "🚨 ACTION IMMÉDIATE REQUISE — Sous 24 h.",
        "color": "#D32F2F",
    },
}


# ─── Classe Predictor (Singleton) ────────────────────────────────────────────

class PlantGuardPredictor:
    """
    Classe singleton pour le chargement et l'inférence du modèle PlantGuard.

    Utilise un pattern singleton pour éviter de recharger le modèle à chaque
    prédiction (important pour Streamlit avec st.cache_resource).

    Exemple
    -------
    >>> predictor = PlantGuardPredictor()
    >>> result = predictor.predict("path/to/image.jpg")
    >>> print(result['top_prediction']['class'], result['top_prediction']['probability'])
    """
    _instance = None
    _model    = None

    def __new__(cls, model_path: str = DEFAULT_MODEL_PATH):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_model(model_path)
        return cls._instance

    def _load_model(self, model_path: str):
        """Charge le modèle Keras depuis le disque."""
        import tensorflow as tf
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"❌ Modèle introuvable : {model_path}\n"
                f"   → Lancez d'abord l'entraînement : python src/train.py"
            )
        print(f"🔄 Chargement du modèle depuis {model_path}...")
        self._model = tf.keras.models.load_model(model_path)
        print(f"✅ Modèle chargé — {self._model.count_params():,} paramètres")

    def predict(
        self,
        image_source: Union[str, Path, "np.ndarray", "Image.Image"],
        threshold: float = 0.5,
    ) -> dict:
        """
        Prédit la maladie sur une image et retourne les résultats complets.

        Paramètres
        ----------
        image_source : chemin, numpy array ou PIL.Image
        threshold    : seuil de confiance minimum pour valider la prédiction

        Retourne
        --------
        dict avec les clés :
          - top_prediction : {'class', 'probability', 'index'}
          - all_predictions: liste triée de toutes les classes
          - recommendation : dict avec description + actions
          - is_confident   : bool (si probabilité > threshold)
          - raw_probs      : np.ndarray des probabilités brutes
        """
        # Prétraitement
        img_array = load_and_preprocess_image(image_source)

        # Inférence
        raw_probs = self._model.predict(img_array, verbose=0)[0]  # (num_classes,)

        # Décodage
        all_predictions = decode_predictions(raw_probs)
        top             = all_predictions[0]

        return {
            "top_prediction":  top,
            "all_predictions": all_predictions,
            "recommendation":  RECOMMENDATIONS.get(top["class"], {}),
            "is_confident":    top["probability"] >= threshold,
            "raw_probs":       raw_probs,
        }

    def predict_batch(self, image_sources: list, threshold: float = 0.5) -> list[dict]:
        """
        Prédit sur une liste d'images.

        Retourne
        --------
        list[dict] : liste des résultats (même format que predict())
        """
        return [self.predict(src, threshold=threshold) for src in image_sources]

    @property
    def model(self):
        return self._model


# ─── Fonctions de commodité ──────────────────────────────────────────────────

def predict_image(
    image_source,
    model_path: str = DEFAULT_MODEL_PATH,
    threshold: float = 0.5,
) -> dict:
    """
    Fonction de commodité pour une prédiction rapide sans instancier la classe.
    """
    predictor = PlantGuardPredictor(model_path=model_path)
    return predictor.predict(image_source, threshold=threshold)


def format_result_text(result: dict) -> str:
    """Formate le résultat de prédiction en texte lisible."""
    top  = result["top_prediction"]
    reco = result["recommendation"]
    conf = "✅ Confiant" if result["is_confident"] else "⚠️ Peu confiant"

    lines = [
        f"{'='*50}",
        f" PlantGuard AI — Résultat de Diagnostic",
        f"{'='*50}",
        f"  Classe prédite   : {top['class'].replace('_', ' ')}",
        f"  Confiance        : {top['probability']*100:.1f}% ({conf})",
        f"  Sévérité         : {reco.get('severity', 'N/A')}",
        f"",
        f"  Description      : {reco.get('description', '')}",
        f"",
        f"  Recommandations :",
    ]
    for action in reco.get("actions", []):
        lines.append(f"    {action}")
    lines.append(f"")
    lines.append(f"  Urgence : {reco.get('urgency', '')}")
    lines.append(f"{'='*50}")

    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    print("=== PlantGuard AI — Module Inférence ===")
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        print(f"Image : {image_path}")
        result = predict_image(image_path)
        print(format_result_text(result))
        print("\nToutes les probabilités :")
        for pred in result["all_predictions"]:
            bar = "█" * int(pred["probability"] * 30)
            print(f"  {pred['class']:35s} {pred['probability']*100:5.1f}% {bar}")
    else:
        print("Usage : python src/predict.py <chemin_image>")
        print("Exemple : python src/predict.py data/val/Tomato_Late_blight/image001.jpg")
