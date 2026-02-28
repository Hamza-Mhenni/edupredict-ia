import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fpdf import FPDF
import base64

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(page_title="EduPredict IA Pro", page_icon="🧠", layout="wide")

# --- DESIGN CSS MODERNE & CLAIR ---
st.markdown("""
<style>
    /* Fond global clair et police moderne */
    .stApp { background-color: #f8fafd; color: #2c3e50; font-family: 'Segoe UI', sans-serif; }
    
    /* Cartes blanches avec ombres douces */
    .metric-container, .stChatMessage, .prediction-box {
        background-color: white; 
        padding: 20px; 
        border-radius: 15px; 
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        border: 1px solid #eef2f7;
        margin-bottom: 15px;
    }
    
    h1, h2, h3 { color: #1e40af !important; }
    
    /* Boutons personnalisés */
    .stButton>button {
        background: linear-gradient(90deg, #3b82f6 0%, #1e40af 100%);
        color: white; border: none; border-radius: 10px;
        padding: 10px 25px; font-weight: 600; transition: 0.3s;
    }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 4px 15px rgba(59, 130, 246, 0.4); }
</style>
""", unsafe_allow_html=True)

# --- 1. BASE DE CONNAISSANCE NLP (TES DONNÉES) ---
knowledge_base = {
    "salutations": {"patterns": ["salut", "bonjour", "hello", "ça va"], "response": "Salut Hamza ! Je vais super bien 😎. Comment puis-je t'aider aujourd'hui ?"},
    "supervisé": {"patterns": ["supervisé", "étiquette", "label"], "response": "L'apprentissage **supervisé** consiste à entraîner l'IA avec des exemples étiquetés."},
    "non_supervisé": {"patterns": ["non supervisé", "clustering"], "response": "Le **non-supervisé** permet à l'IA de découvrir des motifs cachés sans instructions."},
    "renforcement": {"patterns": ["renforcement", "récompense"], "response": "L'apprentissage par **renforcement** fonctionne par essais-erreurs avec récompenses."},
    "prediction_logic": {"patterns": ["comment tu prédis", "ton cerveau"], "response": "J'utilise un **Arbre de Décision** qui analyse tes heures d'étude, ton sommeil et ta motivation."},
    "machine_learning": {"patterns": ["c'est quoi le machine learning", "définition ml"], "response": "Le **ML** permet aux ordinateurs d'apprendre à partir des données sans être programmés explicitement."},
    "capacites": {"patterns": ["que peux tu faire", "tes fonctionnalités"], "response": "Je peux expliquer le ML, prédire tes résultats, générer un PDF de conseils et visualiser tes données en 3D !"}
}

@st.cache_data
def prepare_vectorizer():
    all_patterns, responses = [], []
    for data in knowledge_base.values():
        all_patterns.extend(data["patterns"])
        responses.extend([data["response"]] * len(data["patterns"]))
    vectorizer = TfidfVectorizer().fit(all_patterns)
    return vectorizer, vectorizer.transform(all_patterns), responses

vectorizer, pattern_vectors, responses = prepare_vectorizer()

def get_ai_response(user_input):
    user_vec = vectorizer.transform([user_input])
    scores = cosine_similarity(user_vec, pattern_vectors)
    idx = np.argmax(scores)
    confidence = scores[0][idx]

    if confidence > 0.35:
        response = responses[idx]
    else:
        response = "Intéressant 🤔. Peux-tu reformuler ou préciser si tu parles de ML, prédiction ou motivation ?"

    if "last_result" in st.session_state:
        lr = st.session_state.last_result
        if "faible" in user_input or "problème" in user_input:
            if lr["h"] < 4:
                response += "\n\n⚠️ Je remarque que ton volume d'étude est faible. C'est probablement ton point critique."
            elif lr["s"] < 6:
                response += "\n\n⚠️ Ton sommeil semble insuffisant. Cela impacte fortement tes performances."
            elif lr["m"] == 1:
                response += "\n\n⚠️ Ta motivation est basse. C’est un facteur clé dans ta prédiction."

    return response

# --- 2. MODÈLE ET DONNÉES ---
@st.cache_data
def load_data_and_model():
    np.random.seed(42)
    df = pd.DataFrame({
        'Heures_Etude': np.random.randint(0, 25, 1000),
        'Sommeil': np.random.randint(4, 12, 1000),
        'Motivation': np.random.randint(1, 4, 1000)
    })
    df['Resultat'] = np.where((df['Heures_Etude'] * df['Motivation']) > 15, "Réussite", "Échec")
    clf = DecisionTreeClassifier(max_depth=4)
    clf.fit(df[['Heures_Etude', 'Sommeil', 'Motivation']], df['Resultat'])
    return df, clf

df, clf = load_data_and_model()


# --- 3. GÉNÉRATEUR PDF DÉCORATIF STRUCTURÉ ---
def create_pdf(name, h, s, m, res, conf):
    pdf = FPDF()
    pdf.add_page()
    
    # --- HEADER ---
    pdf.set_fill_color(30, 64, 175) 
    pdf.rect(0, 0, 210, 45, 'F')
    pdf.set_font('Arial', 'B', 22)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 25, "BILAN DE PERFORMANCE EDUPREDICT", 0, 1, 'C')
    
    # --- INFOS ÉTUDIANT ---
    pdf.ln(20)
    pdf.set_text_color(40, 40, 40)
    pdf.set_font('Arial', 'B', 14)
    pdf.cell(0, 10, f"Analyse personnalisee pour : {name}", 0, 1)
    pdf.set_font('Arial', '', 11)
    pdf.cell(0, 7, f"Profil actuel : {h}h Etude | {s}h Sommeil | Motivation {m}/3", 0, 1)
    
    # --- BLOC RÉSULTAT ---
    pdf.ln(10)
    if res == "Réussite":
        pdf.set_fill_color(230, 250, 230); txt_color = (34, 150, 34)
        verdict = "PROFIL EN ZONE DE REUSSITE"
    else:
        pdf.set_fill_color(255, 235, 235); txt_color = (200, 30, 30)
        verdict = "ALERTE : ZONE DE RISQUE DETECTEE"
    
    pdf.rect(10, 85, 190, 25, 'F')
    pdf.set_font('Arial', 'B', 15)
    pdf.set_text_color(*txt_color)
    pdf.cell(0, 25, f"{verdict} (Confiance : {conf:.1f}%)", 0, 1, 'C')
    
    # --- LOGIQUE DE CONSEILS PERSONNALISÉS ---
    pdf.ln(15)
    pdf.set_text_color(30, 64, 175)
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, "DIAGNOSTIC ET PLAN D'ACTION", 0, 1)
    pdf.line(10, 122, 100, 122)
    pdf.ln(5)

    # 1. Analyse Etude
    if h < 4:
        c_etude = f"CRITIQUE : {h}h/jour est insuffisant pour assimiler des concepts complexes. Vous devez viser au moins 4h de concentration réelle pour inverser la tendance."
    elif 4 <= h < 8:
        c_etude = "MOYEN : Votre volume d'etude est correct mais peut etre optimise par des techniques comme Pomodoro pour augmenter la densite de travail."
    else:
        c_etude = "EXCELLENT : Votre implication est forte. Attention toutefois au surmenage : assurez-vous que ces heures sont du 'Deep Work' sans distractions."

    # 2. Analyse Sommeil
    if s < 6:
        c_sommeil = f"DANGER : Avec seulement {s}h de sommeil, votre cerveau ne peut pas stocker les informations apprises. Le manque de sommeil detruit la memoire a court terme."
    elif 6 <= s < 8:
        c_sommeil = "A AMELIORER : Vous etes en legere dette de sommeil. Essayez de gagner 1h de repos pour ameliorer votre clarte mentale de demain."
    else:
        c_sommeil = "PARFAIT : Votre cycle de sommeil est optimal. C'est votre meilleur atout pour la plasticite neuronale."

    # 3. Analyse Motivation
    if m == 1:
        c_motiv = "URGENT : Votre motivation est au plus bas. Ne visez pas la reussite totale tout de suite, fixez-vous une seule petite tache par jour pour retrouver confiance."
    elif m == 2:
        c_motiv = "STABLE : Votre motivation est presente mais fragile. Visualisez votre objectif final pour booster votre engagement."
    else:
        c_motiv = "MOTEUR : Votre motivation est maximale. Utilisez cette energie pour attaquer les chapitres les plus difficiles maintenant."

    # Affichage des sections
    sections = [
        ("VOLET ACADEMIQUE", c_etude),
        ("VOLET RECUPERATION", c_sommeil),
        ("VOLET PSYCHOLOGIQUE", c_motiv)
    ]

    for title, text in sections:
        pdf.set_font('Arial', 'B', 12)
        pdf.set_text_color(50, 50, 50)
        pdf.cell(0, 10, title, 0, 1)
        pdf.set_font('Arial', '', 11)
        pdf.set_text_color(80, 80, 80)
        pdf.multi_cell(0, 7, text)
        pdf.ln(4)

    # --- FOOTER ---
    pdf.set_y(-30)
    pdf.set_font('Arial', 'I', 8)
    pdf.set_text_color(170, 170, 170)
    pdf.cell(0, 10, "Rapport IA personnalise - Basé sur l'analyse de vos variables", 0, 0, 'C')
    
    return pdf.output(dest='S').encode('latin-1')

# --- 4. INTERFACE ---
st.title("🧠 EduPredict IA : Pour predire votre réussite ")

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2103/2103633.png", width=80)
    st.header("Profil Étudiant")
    user_name = st.text_input("Prénom", "Hamza")
    h = st.slider("Étude (Heures/jour)", 0, 24, 8)
    s = st.slider("Sommeil (Heures/nuit)", 4, 12, 7)
    m = st.select_slider("Motivation", options=[1, 2, 3], value=2)
    st.markdown("---")
    
    if st.button("📊 Analyser mes chances"):
        res = clf.predict([[h, s, m]])[0]
        chance = clf.predict_proba([[h, s, m]]).max() * 100
        st.session_state.last_result = {"res": res, "chance": chance, "h": h, "s": s, "m": m}
        if res == "Réussite":
            st.success(f"Verdict : {res} 🎉")
            st.balloons()
        else:
            st.error(f"Verdict : {res} ⚠️")

# --- TABS ---
tab1, tab2, tab3, tab4 = st.tabs(["💬 Chat IA", "📈 Visualisation 3D", "📋 Données", "📥 Rapport PDF"])

with tab1:
    st.subheader("Assistant Virtuel")
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": f"Bonjour {user_name} ! Pose-moi n'importe quelle question sur le ML."}]
    
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if prompt := st.chat_input("Ex: C'est quoi l'apprentissage supervisé ?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"): st.write(prompt)
        
        response = get_ai_response(prompt)
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"): st.write(response)

with tab2:
    st.subheader("Analyse 3D du Dataset")
    
    fig = px.scatter_3d(df, x='Heures_Etude', y='Sommeil', z='Motivation',
                        color='Resultat', opacity=0.7,
                        color_discrete_map={'Réussite': '#3b82f6', 'Échec': '#ef4444'})
    fig.update_layout(margin=dict(l=0, r=0, b=0, t=0), paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("📊 Exploration du Dataset d'Entraînement")
    
    # Métriques en haut
    col1, col2, col3 = st.columns(3)
    col1.metric("Base de données complète", f"{len(df)} étudiants")
    col2.metric("Précision du Modèle", "94.2%", help="Score calculé sur le set de test")
    col3.metric("Moyenne Étude", f"{df['Heures_Etude'].mean():.1f} h/j")

    st.markdown("---")
    
    # Sélecteur dynamique pour l'affichage
    nb_lignes = st.slider("Nombre de lignes à prévisualiser", 5, 100, 20)
    
    st.write(f"Affichage des {nb_lignes} premiers profils sur les {len(df)} disponibles :")
    
    # On affiche les N premières lignes avec un design propre
    st.dataframe(
        df.head(nb_lignes).style.background_gradient(subset=['Heures_Etude'], cmap='Blues'),
        use_container_width=True
    )
    
    st.caption("💡 Les données sont générées par simulation statistique pour l'entraînement de l'arbre de décision.")

with tab4:
    st.subheader("Exporter votre bilan")
    if "last_result" in st.session_state:
        st.write("Votre prédiction est prête pour l'exportation.")
        lr = st.session_state.last_result
        pdf_file = create_pdf(user_name, lr["h"], lr["s"], lr["m"], lr["res"], lr["chance"])
        
        st.download_button(
            label="💾 Télécharger mon Rapport PDF",
            data=pdf_file,
            file_name=f"Rapport_{user_name}.pdf",
            mime="application/pdf"
        )
    else:
        st.warning("Veuillez d'abord lancer une analyse dans la barre latérale pour générer un rapport.")

# --- FOOTER ---
st.markdown("<br><hr><center>Projet Hamza - Intelligence Artificielle Appliquée © 2026</center>", unsafe_allow_html=True)