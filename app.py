"""
PlantGuard AI — Module 5 : Interface Web Streamlit
====================================================
Application interactive de diagnostic des maladies des plantes de tomate.

Fonctionnalités :
  - Upload d'image (JPG, PNG, WEBP)
  - Capture webcam en temps réel
  - Visualisation des probabilités (bar chart interactif Plotly)
  - Recommandations agronomiques détaillées par maladie
  - Historique de session
  - Mode démo (sans modèle entraîné)

Lancement : streamlit run app.py
"""

import sys
import io
import time
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from PIL import Image

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ─── Configuration de la page ────────────────────────────────────────────────
st.set_page_config(
    page_title="PlantGuard AI — Diagnostic Phytosanitaire",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/plantguard-ai",
        "About": "PlantGuard AI v1.0 — Détection de maladies par Deep Learning",
    },
)

# ─── Chemin projet ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR / "src"))

# ─── CSS Personnalisé ─────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Variables & Reset ── */
:root {
  --primary:    #2E7D32;
  --primary-lt: #4CAF50;
  --accent:     #81C784;
  --danger:     #D32F2F;
  --warning:    #FF8F00;
  --bg-dark:    #0D1117;
  --bg-card:    #161B22;
  --bg-card2:   #1F2937;
  --text-main:  #E6EDF3;
  --text-muted: #8B949E;
  --border:     #30363D;
  --radius:     12px;
  --shadow:     0 4px 24px rgba(0,0,0,0.4);
}

/* ── App Background ── */
.stApp {
  background: linear-gradient(135deg, #0D1117 0%, #0F1923 50%, #0D1117 100%);
  color: var(--text-main);
  font-family: 'Inter', sans-serif;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0D2010 0%, #0D1117 100%) !important;
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stMarkdown { color: var(--text-main); }

/* ── Metric Cards ── */
[data-testid="metric-container"] {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1rem;
  box-shadow: var(--shadow);
  transition: transform 0.2s ease;
}
[data-testid="metric-container"]:hover { transform: translateY(-2px); }
[data-testid="metric-container"] [data-testid="metric-label"] { color: var(--text-muted) !important; }
[data-testid="metric-container"] [data-testid="metric-value"] { color: var(--primary-lt) !important; }

/* ── Buttons ── */
.stButton > button {
  background: linear-gradient(135deg, var(--primary) 0%, var(--primary-lt) 100%);
  color: white;
  border: none;
  border-radius: 8px;
  font-weight: 600;
  letter-spacing: 0.5px;
  padding: 0.5rem 1.5rem;
  transition: all 0.2s ease;
  box-shadow: 0 2px 8px rgba(46,125,50,0.4);
}
.stButton > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 16px rgba(76,175,80,0.5);
}

/* ── File Uploader ── */
[data-testid="stFileUploader"] {
  background: var(--bg-card) !important;
  border: 2px dashed var(--primary-lt) !important;
  border-radius: var(--radius) !important;
  transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
  border-color: var(--accent) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
  background: var(--bg-card) !important;
  border-radius: 10px;
  padding: 4px;
}
.stTabs [data-baseweb="tab"] {
  color: var(--text-muted) !important;
  border-radius: 8px !important;
}
.stTabs [aria-selected="true"] {
  background: var(--primary) !important;
  color: white !important;
}

/* ── Cards ── */
.plant-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.2rem 1.5rem;
  margin-bottom: 1rem;
  box-shadow: var(--shadow);
  transition: all 0.25s ease;
}
.plant-card:hover { border-color: var(--primary-lt); transform: translateY(-2px); }

/* ── Disease Badge ── */
.disease-badge {
  display: inline-block;
  padding: 0.3rem 0.9rem;
  border-radius: 20px;
  font-weight: 700;
  font-size: 0.85rem;
  letter-spacing: 0.5px;
  margin-bottom: 0.5rem;
}
.badge-healthy   { background: rgba(76,175,80,0.2); color: #81C784; border: 1px solid #4CAF50; }
.badge-warning   { background: rgba(255,152,0,0.2); color: #FFB74D; border: 1px solid #FF9800; }
.badge-danger    { background: rgba(211,47,47,0.2); color: #EF9A9A; border: 1px solid #D32F2F; }

/* ── Action items ── */
.action-item {
  background: rgba(46,125,50,0.1);
  border-left: 3px solid var(--primary-lt);
  border-radius: 0 6px 6px 0;
  padding: 0.5rem 0.8rem;
  margin: 0.4rem 0;
  font-size: 0.9rem;
  transition: background 0.2s;
}
.action-item:hover { background: rgba(46,125,50,0.2); }

/* ── Progress bar override ── */
.stProgress .st-bo { background-color: var(--primary-lt); }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-dark); }
::-webkit-scrollbar-thumb { background: var(--primary); border-radius: 3px; }

/* ── Header ── */
.main-header {
  background: linear-gradient(135deg, rgba(46,125,50,0.15) 0%, rgba(129,199,132,0.08) 100%);
  border: 1px solid rgba(76,175,80,0.3);
  border-radius: 16px;
  padding: 1.5rem 2rem;
  margin-bottom: 1.5rem;
  text-align: center;
}
.main-header h1 {
  font-size: 2.4rem;
  font-weight: 800;
  background: linear-gradient(135deg, #81C784, #4CAF50, #2E7D32);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  margin: 0;
}
.main-header p {
  color: var(--text-muted);
  font-size: 1rem;
  margin: 0.4rem 0 0 0;
}

/* ── Confidence Meter ── */
.confidence-meter {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 0.5rem 0;
}
.confidence-label { font-size: 0.85rem; color: var(--text-muted); min-width: 80px; }
.confidence-value { font-size: 1.1rem; font-weight: 700; }

/* ── History item ── */
.history-item {
  background: var(--bg-card2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.6rem 1rem;
  margin-bottom: 0.5rem;
  font-size: 0.85rem;
  display: flex;
  align-items: center;
  gap: 10px;
}

/* ── Info boxes ── */
.info-box {
  background: rgba(33,150,243,0.1);
  border: 1px solid rgba(33,150,243,0.3);
  border-radius: 8px;
  padding: 0.8rem 1rem;
  font-size: 0.9rem;
  margin: 0.5rem 0;
}

/* ── Responsive ── */
@media (max-width: 768px) {
  .main-header h1 { font-size: 1.8rem; }
}
</style>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)


# ─── Chargement du modèle ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_predictor():
    """Charge le prédicteur en cache (une seule fois par session serveur)."""
    model_path = ROOT_DIR / "models" / "plantguard_mobilenetv2.keras"
    if not model_path.exists():
        return None  # Mode démo
    try:
        from predict import PlantGuardPredictor
        return PlantGuardPredictor(model_path=str(model_path))
    except Exception as e:
        st.warning(f"⚠️ Erreur chargement modèle : {e}")
        return None


# ─── Helpers visuels ─────────────────────────────────────────────────────────

def get_badge_class(class_name: str) -> str:
    if "healthy" in class_name.lower():
        return "badge-healthy"
    elif "Late_blight" in class_name:
        return "badge-danger"
    return "badge-warning"


def build_probability_chart(all_predictions: list, colors: dict = None) -> go.Figure:
    """Construit un graphique Plotly des probabilités."""
    DEFAULT_COLORS = {
        "Tomato_Bacterial_spot": "#FF8C00",
        "Tomato_Early_blight":   "#FF5722",
        "Tomato_healthy":        "#4CAF50",
        "Tomato_Late_blight":    "#D32F2F",
    }
    colors = colors or DEFAULT_COLORS

    classes = [p["class"].replace("_", " ") for p in all_predictions]
    probs   = [p["probability"] * 100 for p in all_predictions]
    bar_colors = [DEFAULT_COLORS.get(p["class"], "#90A4AE") for p in all_predictions]

    fig = go.Figure(go.Bar(
        x=probs,
        y=classes,
        orientation="h",
        marker=dict(
            color=bar_colors,
            line=dict(color="rgba(255,255,255,0.1)", width=1),
        ),
        text=[f"{p:.1f}%" for p in probs],
        textposition="outside",
        textfont=dict(color="white", size=12, family="Inter"),
        hovertemplate="<b>%{y}</b><br>Probabilité : %{x:.2f}%<extra></extra>",
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(22,27,34,0.8)",
        font=dict(family="Inter", color="#E6EDF3"),
        xaxis=dict(
            range=[0, 115],
            gridcolor="rgba(255,255,255,0.05)",
            title=dict(text="Probabilité (%)", font=dict(size=11)),
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            categoryorder="total ascending",
        ),
        margin=dict(l=10, r=10, t=10, b=40),
        height=220,
        showlegend=False,
    )
    return fig


def build_gauge_chart(value: float, title: str = "Confiance") -> go.Figure:
    """Construit une jauge de confiance."""
    color = "#4CAF50" if value >= 0.8 else "#FF9800" if value >= 0.5 else "#D32F2F"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        number=dict(suffix="%", font=dict(size=28, color=color, family="Inter")),
        title=dict(text=title, font=dict(size=13, color="#8B949E", family="Inter")),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=1, tickcolor="#30363D"),
            bar=dict(color=color, thickness=0.25),
            bgcolor="rgba(22,27,34,0.5)",
            borderwidth=1,
            bordercolor="#30363D",
            steps=[
                dict(range=[0, 50],  color="rgba(211,47,47,0.15)"),
                dict(range=[50, 80], color="rgba(255,152,0,0.15)"),
                dict(range=[80, 100],color="rgba(76,175,80,0.15)"),
            ],
            threshold=dict(
                line=dict(color=color, width=3),
                thickness=0.8,
                value=value * 100,
            ),
        ),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        height=200,
        margin=dict(l=20, r=20, t=30, b=10),
        font=dict(family="Inter"),
    )
    return fig


def display_recommendation(result: dict):
    """Affiche les recommandations agronomiques de manière visuelle."""
    reco = result.get("recommendation", {})
    top  = result["top_prediction"]

    if not reco:
        st.warning("Aucune recommandation disponible.")
        return

    badge_cls = get_badge_class(top["class"])
    severity  = reco.get("severity", "N/A")
    urgency   = reco.get("urgency", "")
    color     = reco.get("color", "#4CAF50")

    st.markdown(f"""
    <div class="plant-card" style="border-left: 4px solid {color};">
      <span class="disease-badge {badge_cls}">{top['class'].replace('_', ' ')}</span>
      <div style="font-size:0.95rem; color:#8B949E; margin-bottom:0.6rem;">
        Sévérité : <strong style="color:{color}">{severity}</strong>
      </div>
      <p style="font-size:0.9rem; color:#C9D1D9; margin-bottom:0.8rem;">
        {reco.get('description', '')}
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**🌱 Actions recommandées :**")
    for action in reco.get("actions", []):
        st.markdown(f'<div class="action-item">{action}</div>', unsafe_allow_html=True)

    if urgency:
        urgency_color = "#D32F2F" if "IMMÉDIATE" in urgency or "🚨" in urgency else "#FF9800"
        st.markdown(f"""
        <div style="background:rgba({urgency_color.replace('#','').upper()[:2]+',' if False else ''}33,47,47,0.2);
                    border:1px solid {urgency_color};border-radius:8px;padding:0.6rem 1rem;margin-top:0.8rem;">
          <strong style="color:{urgency_color}">⏰ Urgence : {urgency}</strong>
        </div>
        """, unsafe_allow_html=True)


def run_inference(image: Image.Image, predictor, confidence_threshold: float) -> dict | None:
    """Exécute la prédiction et retourne le résultat, ou None si erreur."""
    try:
        with st.spinner("🔬 Analyse en cours..."):
            start_t = time.time()
            result  = predictor.predict(image, threshold=confidence_threshold)
            elapsed = time.time() - start_t
        result["_inference_time"] = elapsed
        return result
    except Exception as e:
        st.error(f"❌ Erreur pendant l'inférence : {e}")
        return None


def display_demo_result():
    """Affiche un résultat factice en mode démo (sans modèle)."""
    st.markdown("""
    <div class="info-box" style="background:rgba(255,152,0,0.1);border-color:rgba(255,152,0,0.4);">
      <strong>⚠️ Mode Démo</strong> — Aucun modèle entraîné détecté.<br>
      Lancez <code>python src/train.py</code> pour entraîner le modèle, puis rechargez l'application.
    </div>
    """, unsafe_allow_html=True)

    # Données factices
    demo_probs = {
        "Tomato_Bacterial_spot": 0.08,
        "Tomato_Early_blight":   0.12,
        "Tomato_healthy":        0.72,
        "Tomato_Late_blight":    0.08,
    }
    demo_preds = [{"class": k, "probability": v, "index": i}
                  for i, (k, v) in enumerate(demo_probs.items())]
    demo_preds.sort(key=lambda x: x["probability"], reverse=True)

    demo_result = {
        "top_prediction":  demo_preds[0],
        "all_predictions": demo_preds,
        "recommendation":  {},  # vide en démo
        "is_confident":    True,
        "raw_probs":       np.array(list(demo_probs.values())),
        "_inference_time": 0.0,
    }
    return demo_result


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────

def render_sidebar(predictor):
    """Rend la barre latérale de configuration."""
    with st.sidebar:
        # Logo / Titre
        st.markdown("""
        <div style="text-align:center;padding:1rem 0 0.5rem;">
          <div style="font-size:3rem;">🌿</div>
          <div style="font-size:1.3rem;font-weight:800;color:#4CAF50;">PlantGuard AI</div>
          <div style="font-size:0.75rem;color:#8B949E;margin-top:2px;">v1.0 · Deep Learning</div>
        </div>
        <hr style="border-color:#30363D;margin:0.8rem 0;">
        """, unsafe_allow_html=True)

        # Statut modèle
        if predictor:
            st.markdown("""
            <div style="background:rgba(76,175,80,0.15);border:1px solid #4CAF50;
                        border-radius:8px;padding:0.5rem 0.8rem;text-align:center;margin-bottom:1rem;">
              <span style="color:#81C784;font-size:0.85rem;">✅ Modèle chargé</span>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:rgba(255,152,0,0.15);border:1px solid #FF9800;
                        border-radius:8px;padding:0.5rem 0.8rem;text-align:center;margin-bottom:1rem;">
              <span style="color:#FFB74D;font-size:0.85rem;">⚠️ Mode démo</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("### ⚙️ Paramètres")

        confidence_threshold = st.slider(
            "Seuil de confiance",
            min_value=0.3, max_value=0.95, value=0.5, step=0.05,
            help="En dessous de ce seuil, la prédiction est considérée 'peu confiante'.",
        )

        st.markdown("---")
        st.markdown("### 🌿 Classes détectées")

        class_info = [
            ("🟡", "Bacterial Spot",  "Modérée"),
            ("🟠", "Early Blight",   "Élevée"),
            ("🟢", "Healthy",        "—"),
            ("🔴", "Late Blight",    "Urgente"),
        ]
        for emoji, name, sev in class_info:
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:8px;padding:4px 0;font-size:0.85rem;">
              <span>{emoji}</span>
              <div>
                <div style="color:#E6EDF3;font-weight:500;">Tomate — {name}</div>
                <div style="color:#8B949E;font-size:0.75rem;">Sévérité : {sev}</div>
              </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 📊 Session")

        history = st.session_state.get("history", [])
        st.metric("Analyses effectuées", len(history))

        if history:
            if st.button("🗑️ Effacer l'historique", use_container_width=True):
                st.session_state.history = []
                st.rerun()

        st.markdown("---")
        st.markdown("""
        <div style="font-size:0.75rem;color:#8B949E;text-align:center;">
          PlantGuard AI · MobileNetV2<br>
          Dataset : PlantVillage (4 classes)<br>
          © 2024 · Deep Learning Project
        </div>
        """, unsafe_allow_html=True)

    return confidence_threshold


# ─── PAGE PRINCIPALE ─────────────────────────────────────────────────────────

def main():
    # Initialisation de l'état de session
    if "history" not in st.session_state:
        st.session_state.history = []

    # Chargement du modèle
    predictor = load_predictor()

    # Sidebar
    confidence_threshold = render_sidebar(predictor)

    # ── Header principal ──────────────────────────────────────────────────────
    st.markdown("""
    <div class="main-header">
      <h1>🌿 PlantGuard AI</h1>
      <p>Diagnostic intelligent des maladies foliaires de la tomate par Deep Learning (MobileNetV2)</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Métriques rapides ─────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("🧠 Architecture",   "MobileNetV2")
    with col2: st.metric("🌱 Classes",         "4 maladies")
    with col3: st.metric("📐 Résolution",      "224 × 224 px")
    with col4: st.metric("⚡ Dataset",         "PlantVillage")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Onglets principaux ────────────────────────────────────────────────────
    tab_upload, tab_webcam, tab_history, tab_about = st.tabs([
        "📤 Upload d'image",
        "📷 Webcam",
        "📋 Historique",
        "ℹ️ À propos",
    ])

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 1 — UPLOAD
    # ─────────────────────────────────────────────────────────────────────────
    with tab_upload:
        col_upload, col_result = st.columns([1, 1], gap="large")

        with col_upload:
            st.markdown("#### 📁 Charger une image")
            uploaded = st.file_uploader(
                "Glissez ou sélectionnez une image",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                label_visibility="collapsed",
            )

            if uploaded:
                image = Image.open(uploaded).convert("RGB")
                st.image(image, caption=f"📸 {uploaded.name}", use_container_width=True)

                analyze_btn = st.button(
                    "🔬 Analyser la plante",
                    use_container_width=True,
                    type="primary",
                )
            else:
                st.markdown("""
                <div class="info-box">
                  <strong>💡 Conseils pour de meilleurs résultats :</strong><br>
                  • Photo nette de la feuille, centrée<br>
                  • Bonne luminosité (lumière naturelle idéale)<br>
                  • Formats acceptés : JPG, PNG, WEBP, BMP
                </div>
                """, unsafe_allow_html=True)
                image, analyze_btn = None, False

        with col_result:
            if uploaded and analyze_btn:
                # Modèle disponible ou mode démo
                if predictor:
                    result = run_inference(image, predictor, confidence_threshold)
                else:
                    result = display_demo_result()
                    st.warning("Mode démo : résultats simulés")

                if result:
                    top  = result["top_prediction"]
                    conf = top["probability"]

                    # ── Résultat principal ──────────────────────────────────
                    st.markdown("#### 🎯 Diagnostic")

                    c1, c2 = st.columns([1, 1])
                    with c1:
                        st.plotly_chart(
                            build_gauge_chart(conf, "Confiance IA"),
                            use_container_width=True,
                        )
                    with c2:
                        badge = get_badge_class(top["class"])
                        is_conf_txt = "✅ Confiant" if result["is_confident"] else "⚠️ Peu confiant"
                        st.markdown(f"""
                        <div style="padding-top:1.5rem;">
                          <div style="font-size:0.85rem;color:#8B949E;margin-bottom:0.3rem;">Classe prédite</div>
                          <div style="font-size:1.1rem;font-weight:700;color:#E6EDF3;margin-bottom:0.5rem;">
                            {top['class'].replace('_', ' ')}
                          </div>
                          <div style="font-size:0.85rem;color:#8B949E;margin-bottom:0.3rem;">Niveau de confiance</div>
                          <div style="font-size:1rem;font-weight:600;">{is_conf_txt}</div>
                          <div style="font-size:0.8rem;color:#8B949E;margin-top:0.5rem;">
                            ⏱️ Temps : {result.get('_inference_time', 0)*1000:.0f} ms
                          </div>
                        </div>
                        """, unsafe_allow_html=True)

                    # ── Distribution probabilités ───────────────────────────
                    st.markdown("#### 📊 Distribution des probabilités")
                    st.plotly_chart(
                        build_probability_chart(result["all_predictions"]),
                        use_container_width=True,
                    )

                    # ── Recommandations ─────────────────────────────────────
                    st.markdown("#### 🌱 Recommandations Agronomiques")
                    if predictor:
                        display_recommendation(result)

                    # ── Ajout à l'historique ────────────────────────────────
                    st.session_state.history.append({
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "filename":  uploaded.name,
                        "class":     top["class"],
                        "confidence":conf,
                    })

            elif not uploaded:
                st.markdown("""
                <div style="display:flex;flex-direction:column;align-items:center;
                            justify-content:center;height:300px;color:#8B949E;">
                  <div style="font-size:4rem;margin-bottom:1rem;">🌿</div>
                  <div style="font-size:1rem;font-weight:600;">Chargez une image pour commencer</div>
                  <div style="font-size:0.85rem;margin-top:0.5rem;">
                    Le diagnostic apparaîtra ici
                  </div>
                </div>
                """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 2 — WEBCAM
    # ─────────────────────────────────────────────────────────────────────────
    with tab_webcam:
        st.markdown("#### 📷 Capture Webcam en Temps Réel")
        st.markdown("""
        <div class="info-box">
          <strong>📌 Instructions :</strong> Autorisez l'accès à la caméra, positionnez la feuille,
          puis cliquez sur <em>"Capturer & Analyser"</em>.
        </div>
        """, unsafe_allow_html=True)

        col_cam, col_cam_result = st.columns([1, 1], gap="large")

        with col_cam:
            cam_image = st.camera_input("Pointez votre caméra vers la feuille à analyser")

        with col_cam_result:
            if cam_image:
                image_cam = Image.open(cam_image).convert("RGB")

                if predictor:
                    result_cam = run_inference(image_cam, predictor, confidence_threshold)
                else:
                    result_cam = display_demo_result()
                    st.warning("Mode démo : résultats simulés")

                if result_cam:
                    top_cam = result_cam["top_prediction"]

                    st.markdown("#### 🎯 Résultat")
                    st.plotly_chart(
                        build_gauge_chart(top_cam["probability"], "Confiance"),
                        use_container_width=True,
                    )
                    st.plotly_chart(
                        build_probability_chart(result_cam["all_predictions"]),
                        use_container_width=True,
                    )

                    if predictor:
                        display_recommendation(result_cam)

                    # Historique
                    st.session_state.history.append({
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "filename":  "📷 Webcam",
                        "class":     top_cam["class"],
                        "confidence":top_cam["probability"],
                    })
            else:
                st.markdown("""
                <div style="display:flex;flex-direction:column;align-items:center;
                            justify-content:center;height:250px;color:#8B949E;">
                  <div style="font-size:4rem;margin-bottom:1rem;">📷</div>
                  <div>Activez la webcam pour commencer</div>
                </div>
                """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 3 — HISTORIQUE
    # ─────────────────────────────────────────────────────────────────────────
    with tab_history:
        st.markdown("#### 📋 Historique des Analyses")

        history = st.session_state.get("history", [])
        if not history:
            st.markdown("""
            <div style="text-align:center;color:#8B949E;padding:3rem;">
              <div style="font-size:3rem;margin-bottom:1rem;">📋</div>
              <div>Aucune analyse effectuée dans cette session.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Métriques de session
            total    = len(history)
            healthy  = sum(1 for h in history if "healthy" in h["class"].lower())
            diseased = total - healthy
            avg_conf = np.mean([h["confidence"] for h in history]) * 100

            m1, m2, m3, m4 = st.columns(4)
            with m1: st.metric("Total analysées",   total)
            with m2: st.metric("🟢 Saines",          healthy)
            with m3: st.metric("🔴 Malades",         diseased)
            with m4: st.metric("⚡ Confiance moy.",  f"{avg_conf:.1f}%")

            st.markdown("<br>", unsafe_allow_html=True)

            # Distribution des classes (graphique)
            class_counts = {}
            for h in history:
                c = h["class"].replace("_", " ")
                class_counts[c] = class_counts.get(c, 0) + 1

            if class_counts:
                fig_hist = px.pie(
                    values=list(class_counts.values()),
                    names=list(class_counts.keys()),
                    title="Répartition des diagnostics",
                    color_discrete_sequence=["#FF8C00", "#FF5722", "#4CAF50", "#D32F2F"],
                    hole=0.4,
                )
                fig_hist.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Inter", color="#E6EDF3"),
                    legend=dict(bgcolor="rgba(0,0,0,0)"),
                    height=280,
                    margin=dict(l=0, r=0, t=40, b=0),
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            # Liste
            st.markdown("**Détail :**")
            for i, h in enumerate(reversed(history)):
                badge = "🟢" if "healthy" in h["class"].lower() else ("🔴" if "Late" in h["class"] else "🟡")
                st.markdown(f"""
                <div class="history-item">
                  <span style="color:#8B949E;font-size:0.8rem;">#{total-i}</span>
                  <span>{badge}</span>
                  <span style="flex:1;color:#C9D1D9;">{h['filename']}</span>
                  <span style="color:#8B949E;">{h['class'].replace('_',' ')}</span>
                  <span style="color:#4CAF50;font-weight:600;">{h['confidence']*100:.1f}%</span>
                  <span style="color:#8B949E;font-size:0.8rem;">{h['timestamp']}</span>
                </div>
                """, unsafe_allow_html=True)

            # Export JSON
            if st.download_button(
                "📥 Exporter l'historique (JSON)",
                data=json.dumps(history, indent=2, ensure_ascii=False),
                file_name=f"plantguard_history_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                mime="application/json",
                use_container_width=True,
            ):
                st.success("✅ Historique exporté !")

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 4 — À PROPOS
    # ─────────────────────────────────────────────────────────────────────────
    with tab_about:
        col_a, col_b = st.columns([1, 1], gap="large")

        with col_a:
            st.markdown("""
            #### 🔬 À propos de PlantGuard AI

            **PlantGuard AI** est un système de diagnostic phytosanitaire
            basé sur l'intelligence artificielle, conçu pour détecter les
            maladies des tomates en temps réel à partir d'images foliaires.

            ---

            #### 🧠 Architecture Technique

            | Composant         | Détail                        |
            |-------------------|-------------------------------|
            | Base CNN          | MobileNetV2 (ImageNet)        |
            | Framework         | TensorFlow / Keras            |
            | Interface         | Streamlit                     |
            | Résolution        | 224 × 224 pixels              |
            | Dataset           | PlantVillage (4 classes)      |
            | Entraînement      | Transfer Learning + Fine-tuning |

            ---

            #### 📂 Classes de Maladies

            | Classe               | Pathogène                      | Sévérité  |
            |----------------------|--------------------------------|-----------|
            | Bacterial Spot       | *Xanthomonas campestris*       | Modérée   |
            | Early Blight         | *Alternaria solani*            | Modérée–Élevée |
            | Healthy              | —                              | Aucune    |
            | Late Blight          | *Phytophthora infestans*       | 🚨 Urgente |
            """)

        with col_b:
            st.markdown("""
            #### 🛠️ Pipeline de développement

            ```
            PlantVillage Dataset
                  ↓
            Prétraitement (224×224, augmentation)
                  ↓
            MobileNetV2 (feature extractor)
                  ↓
            Tête Dense personnalisée (4 classes)
                  ↓
            Entraînement Phase 1 (Transfer Learning)
                  ↓
            Fine-Tuning Phase 2 (30 couches)
                  ↓
            Modèle .keras sauvegardé
                  ↓
            Interface Streamlit (Upload / Webcam)
            ```

            ---

            #### 📁 Arborescence du projet

            ```
            plantguard-ai/
            ├── app.py                # Interface Streamlit
            ├── requirements.txt      # Dépendances
            ├── data/
            │   ├── train/            # Données entraînement
            │   └── val/              # Données validation
            ├── models/
            │   └── plantguard_mobilenetv2.keras
            ├── reports/
            │   ├── training_curves.png
            │   ├── confusion_matrix.png
            │   └── classification_report.json
            └── src/
                ├── preprocessing.py  # Prétraitement
                ├── model.py          # Architecture
                ├── train.py          # Entraînement
                └── predict.py        # Inférence
            ```

            ---

            #### 🚀 Lancement rapide

            ```bash
            # 1. Entraîner le modèle
            python src/train.py

            # 2. Lancer l'interface
            streamlit run app.py

            # 3. Prédiction CLI
            python src/predict.py data/val/image.jpg
            ```
            """)


if __name__ == "__main__":
    main()
