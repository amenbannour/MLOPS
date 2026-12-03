import streamlit as st
import pandas as pd
import joblib
from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION STREAMLIT
# ============================================================

st.set_page_config(
    page_title="Prédiction Réadmission",
    page_icon="🏥",
    layout="wide"
)


# ============================================================
# COULEURS TEMPORAIRES
# ============================================================

st.markdown("""
<style>

:root {
    --med-scheme: dark;
    --med-bg: #08111f;
    --med-surface: #101a2d;
    --med-raised: #162238;
    --med-ink: #f8fafc;
    --med-muted: #94a3b8;
    --med-accent: #22b8b2;
    --med-soft: rgba(34, 184, 178, 0.10);
    --med-line: rgba(148, 163, 184, 0.16);
    --med-shadow: rgba(0, 0, 0, 0.22);
    --med-glass: rgba(15, 23, 42, 0.82);
}

.page-intro {
    max-width: 850px;
    color: var(--med-muted);
    font-size: 1rem;
    line-height: 1.7;
    margin-bottom: 1rem;
}

.prediction-eyebrow {
    display: inline-block;
    font-size: .68rem;
    font-weight: 750;
    letter-spacing: .17em;
    color: var(--med-accent);
    margin-bottom: .5rem;
}

.step-number {
    color: var(--med-accent);
    font-size: .75rem;
    font-weight: 750;
    letter-spacing: .1em;
    margin-bottom: .3rem;
}

.step-title {
    font-size: 1rem;
    font-weight: 700;
    margin-bottom: .2rem;
}

.step-text {
    color: var(--med-muted);
    font-size: .82rem;
    line-height: 1.5;
}

.prediction-note {
    margin-top: 1rem;
    color: var(--med-muted);
    font-size: .78rem;
    line-height: 1.6;
}


/* ============================================================
   JAUGE
   ============================================================ */

.risk-gauge-container {
    margin-top: 1.6rem;
    margin-bottom: 1.7rem;
}

.risk-gauge-title {
    font-size: .82rem;
    color: var(--med-muted);
    margin-bottom: .8rem;
}

.risk-gauge {
    width: 100%;
    height: 14px;
    border-radius: 999px;
    background:
        linear-gradient(
            to right,
            #22c55e 0%,
            #22c55e 30%,
            #f59e0b 30%,
            #f59e0b 50%,
            #ef4444 50%,
            #ef4444 100%
        );
    position: relative;
    overflow: visible;
}

.risk-pointer {
    position: absolute;
    top: -5px;
    width: 4px;
    height: 24px;
    background: #ffffff;
    border-radius: 4px;
    box-shadow: 0 0 10px rgba(255,255,255,.55);
    transform: translateX(-50%);
}

.risk-bubble {
    position: absolute;
    top: -42px;
    transform: translateX(-50%);
    padding: 5px 9px;
    border-radius: 8px;
    background: var(--med-surface);
    border: 1px solid var(--med-line);
    color: var(--med-ink);
    font-size: .74rem;
    font-weight: 700;
    white-space: nowrap;
    box-shadow: 0 6px 18px var(--med-shadow);
}

.gauge-labels {
    display: flex;
    justify-content: space-between;
    margin-top: .55rem;
    color: var(--med-muted);
    font-size: .72rem;
}

.threshold-note {
    margin-top: .45rem;
    color: var(--med-muted);
    font-size: .72rem;
}

.threshold-note strong {
    color: var(--med-ink);
}


/* ============================================================
   INTERPRETATION
   ============================================================ */

.interpretation-card {
    margin-top: 1rem;
    padding: 1.2rem 1.4rem;
    border: 1px solid var(--med-line);
    border-left: 4px solid var(--med-accent);
    border-radius: 15px;
    background: var(--med-surface);
}

.interpretation-title {
    font-size: .8rem;
    color: var(--med-accent);
    font-weight: 750;
    letter-spacing: .06em;
    margin-bottom: .45rem;
}

.interpretation-text {
    color: var(--med-muted);
    font-size: .9rem;
    line-height: 1.65;
}


/* ============================================================
   FACTEURS
   ============================================================ */

.factor-card {
    background: var(--med-surface);
    border: 1px solid var(--med-line);
    border-radius: 16px;
    padding: 1rem 1.1rem;
    height: 100%;
    transition: .2s ease;
}

.factor-card:hover {
    border-color: var(--med-accent);
    transform: translateY(-2px);
    box-shadow: 0 8px 24px var(--med-shadow);
}

.factor-icon {
    font-size: 1rem;
    margin-bottom: .45rem;
}

.factor-label {
    color: var(--med-muted);
    font-size: .72rem;
    margin-bottom: .25rem;
}

.factor-value {
    color: var(--med-ink);
    font-size: 1rem;
    font-weight: 700;
}


/* ============================================================
   MINI REPÈRES
   ============================================================ */

.model-reference {
    margin-top: .8rem;
    padding: .85rem 1rem;
    border-radius: 12px;
    border: 1px solid var(--med-line);
    background: rgba(255,255,255,.015);
    color: var(--med-muted);
    font-size: .77rem;
}

.model-reference strong {
    color: var(--med-ink);
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# CHARGEMENT DU CSS DU GROUPE
# ============================================================

try:
    with open("style.css", "r", encoding="utf-8") as css_file:
        css = css_file.read()

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )

except FileNotFoundError:
    st.warning(
        "Le fichier style.css n'a pas été trouvé. "
        "Place-le dans le même dossier que app.py."
    )


# ============================================================
# CHARGEMENT DU MODELE
# ============================================================

@st.cache_resource
def load_resources():

    preprocessor = joblib.load("preprocessor.pkl")

    model = XGBClassifier()
    model.load_model("xgb_readmission_model.json")

    return preprocessor, model


preprocessor, model = load_resources()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<span class="prediction-eyebrow">ANALYSE PRÉDICTIVE</span>',
    unsafe_allow_html=True
)

st.title("🏥 Risque de réadmission")

st.markdown(
    '<div class="page-intro">'
    "Estimez le risque qu'un patient diabétique soit réadmis "
    'dans les <strong>30 jours suivant sa sortie</strong>. '
    "Renseignez les informations du patient puis lancez l'analyse."
    "</div>",
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# GUIDE RAPIDE
# ============================================================

with st.container(key="workflow_guide"):

    st.subheader("Comment utiliser l'outil ?")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            '<div class="step-number">01</div>'
            '<div class="step-title">Renseigner</div>'
            '<div class="step-text">'
            "Complétez les informations disponibles concernant le patient."
            "</div>",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            '<div class="step-number">02</div>'
            '<div class="step-title">Analyser</div>'
            '<div class="step-text">'
            "Lancez l'analyse lorsque les informations nécessaires sont renseignées."
            "</div>",
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            '<div class="step-number">03</div>'
            '<div class="step-title">Interpréter</div>'
            '<div class="step-text">'
            "Consultez la probabilité estimée de réadmission à 30 jours."
            "</div>",
            unsafe_allow_html=True
        )


st.write("")


# ============================================================
# FORMULAIRE PATIENT
# ============================================================

with st.container(key="record_workspace"):

    st.subheader("Informations du patient")

    st.caption(
        "Les informations sont organisées par catégorie "
        "pour faciliter la saisie."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "👤 Profil",
            "🏨 Séjour",
            "💊 Traitement",
            "🩺 Diagnostics"
        ]
    )


    # ========================================================
    # PROFIL
    # ========================================================

    with tab1:

        st.write("")

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.selectbox(
                "Tranche d'âge",
                [
                    "[0-10)",
                    "[10-20)",
                    "[20-30)",
                    "[30-40)",
                    "[40-50)",
                    "[50-60)",
                    "[60-70)",
                    "[70-80)",
                    "[80-90)",
                    "[90-100)"
                ],
                index=6
            )

        with col2:
            gender = st.selectbox(
                "Genre",
                ["Female", "Male"]
            )

        with col3:
            race = st.selectbox(
                "Race",
                [
                    "Caucasian",
                    "AfricanAmerican",
                    "Hispanic",
                    "Asian",
                    "Other",
                    "Unknown"
                ]
            )

        medical_specialty = st.text_input(
            "Spécialité médicale",
            value="Unknown",
            help="Utilisez Unknown si la spécialité n'est pas disponible."
        )


    # ========================================================
    # SEJOUR
    # ========================================================

    with tab2:

        st.write("")

        col1, col2, col3 = st.columns(3)

        with col1:
            admission_type_id = st.number_input(
                "Type d'admission ID",
                min_value=1,
                max_value=8,
                value=1
            )

            time_in_hospital = st.slider(
                "Durée d'hospitalisation (jours)",
                min_value=1,
                max_value=14,
                value=4
            )

            number_inpatient = st.number_input(
                "Hospitalisations précédentes",
                min_value=0,
                value=0
            )

        with col2:
            admission_source_id = st.number_input(
                "Source d'admission ID",
                min_value=1,
                max_value=25,
                value=7
            )

            number_emergency = st.number_input(
                "Passages précédents aux urgences",
                min_value=0,
                value=0
            )

            number_outpatient = st.number_input(
                "Consultations ambulatoires précédentes",
                min_value=0,
                value=0
            )

        with col3:
            num_lab_procedures = st.number_input(
                "Procédures de laboratoire",
                min_value=0,
                value=40
            )

            num_procedures = st.number_input(
                "Nombre de procédures",
                min_value=0,
                value=1
            )

            number_diagnoses = st.number_input(
                "Nombre de diagnostics",
                min_value=1,
                value=8
            )


    # ========================================================
    # TRAITEMENT
    # ========================================================

    with tab3:

        st.write("")

        col1, col2, col3 = st.columns(3)

        with col1:
            num_medications = st.number_input(
                "Nombre de médicaments",
                min_value=0,
                value=15
            )

            insulin = st.selectbox(
                "Insuline",
                ["No", "Steady", "Up", "Down"]
            )

            diabetesMed = st.selectbox(
                "Traitement antidiabétique",
                ["Yes", "No"]
            )

        with col2:
            metformin = st.selectbox(
                "Metformin",
                ["No", "Steady", "Up", "Down"]
            )

            glipizide = st.selectbox(
                "Glipizide",
                ["No", "Steady", "Up", "Down"]
            )

            glyburide = st.selectbox(
                "Glyburide",
                ["No", "Steady", "Up", "Down"]
            )

        with col3:
            change = st.selectbox(
                "Modification du traitement",
                ["No", "Ch"]
            )

            max_glu_serum = st.selectbox(
                "Maximum glucose serum",
                ["None", "Norm", ">200", ">300"]
            )

            A1Cresult = st.selectbox(
                "Résultat HbA1c",
                ["None", "Norm", ">7", ">8"]
            )


    # ========================================================
    # DIAGNOSTICS
    # ========================================================

    with tab4:

        st.write("")

        diag_options = [
            "Circulatory",
            "Respiratory",
            "Digestive",
            "Diabetes",
            "Injury",
            "Musculoskeletal",
            "Genitourinary",
            "Neoplasms",
            "Other",
            "Unknown"
        ]

        col1, col2, col3 = st.columns(3)

        with col1:
            diag_1_group = st.selectbox(
                "Diagnostic principal",
                diag_options
            )

        with col2:
            diag_2_group = st.selectbox(
                "Diagnostic secondaire",
                diag_options
            )

        with col3:
            diag_3_group = st.selectbox(
                "Diagnostic complémentaire",
                diag_options
            )


# ============================================================
# DATAFRAME PATIENT
# ============================================================

patient = pd.DataFrame(
    [
        {
            "age": age,
            "gender": gender,
            "race": race,
            "admission_type_id": admission_type_id,
            "admission_source_id": admission_source_id,
            "time_in_hospital": time_in_hospital,
            "medical_specialty": medical_specialty,
            "num_lab_procedures": num_lab_procedures,
            "num_procedures": num_procedures,
            "num_medications": num_medications,
            "number_outpatient": number_outpatient,
            "number_emergency": number_emergency,
            "number_inpatient": number_inpatient,
            "number_diagnoses": number_diagnoses,
            "max_glu_serum": max_glu_serum,
            "A1Cresult": A1Cresult,
            "insulin": insulin,
            "metformin": metformin,
            "glipizide": glipizide,
            "glyburide": glyburide,
            "change": change,
            "diabetesMed": diabetesMed,
            "diag_1_group": diag_1_group,
            "diag_2_group": diag_2_group,
            "diag_3_group": diag_3_group
        }
    ]
)


# ============================================================
# BOUTON
# ============================================================

st.write("")

analyse = st.button(
    "Analyser le risque de réadmission",
    type="primary",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if analyse:

    patient_encoded = preprocessor.transform(patient)

    probability = model.predict_proba(
        patient_encoded
    )[0][1]

    threshold = 0.50

    prediction = int(
        probability >= threshold
    )

    risk_percent = probability * 100


    # ========================================================
    # INTERPRETATION
    # ========================================================

    if probability >= 0.50:

        status = "Risque élevé de réadmission"

        description = (
            "Le modèle identifie ce profil comme présentant "
            "un risque de réadmission dans les 30 jours "
            "supérieur au seuil de décision retenu."
        )

        detailed_interpretation = (
            "Le score dépasse le seuil de décision fixé à 50 %. "
            "Le patient peut donc être considéré comme prioritaire "
            "pour une surveillance complémentaire ou un suivi renforcé."
        )

    elif probability >= 0.30:

        status = "Risque intermédiaire"

        description = (
            "Le profil présente certains éléments associés "
            "à une réadmission précoce, mais la probabilité "
            "reste inférieure au seuil de classification."
        )

        detailed_interpretation = (
            "Le risque estimé se situe dans une zone intermédiaire. "
            "Le profil ne dépasse pas le seuil de classification, "
            "mais certains facteurs méritent une attention particulière."
        )

    else:

        status = "Risque faible"

        description = (
            "Le modèle estime actuellement un faible risque "
            "de réadmission dans les 30 jours pour ce profil."
        )

        detailed_interpretation = (
            "Le risque prédit est inférieur à 30 %. "
            "Le modèle ne détecte pas de signal de risque élevé "
            "pour le profil actuellement renseigné."
        )


    # ========================================================
    # CARTE RESULTAT
    # ========================================================

    result_html = (
        f'<div class="result-card">'
        f'<small>ESTIMATION DU RISQUE À 30 JOURS</small>'
        f'<div class="result-estimate">'
        f'{risk_percent:.1f} %'
        f'<span>probabilité estimée de réadmission</span>'
        f'</div>'
        f'<h3>{status}</h3>'
        f'<p>{description}</p>'
        f'</div>'
    )

    st.markdown(
        result_html,
        unsafe_allow_html=True
    )


    # ========================================================
    # JAUGE
    # ========================================================

    safe_pointer = min(
        max(risk_percent, 1),
        99
    )

    gauge_html = (
        f'<div class="risk-gauge-container">'
        f'<div class="risk-gauge-title">Niveau de risque estimé</div>'
        f'<div class="risk-gauge">'
        f'<div class="risk-bubble" style="left:{safe_pointer:.1f}%">'
        f'{risk_percent:.1f} %'
        f'</div>'
        f'<div class="risk-pointer" style="left:{safe_pointer:.1f}%"></div>'
        f'</div>'
        f'<div class="gauge-labels">'
        f'<span>Faible</span>'
        f'<span>Modéré</span>'
        f'<span>Élevé</span>'
        f'</div>'
        f'<div class="threshold-note">'
        f'Seuil de décision du modèle : <strong>50 %</strong>'
        f'</div>'
        f'</div>'
    )

    st.markdown(
        gauge_html,
        unsafe_allow_html=True
    )


    # ========================================================
    # INTERPRETATION
    # ========================================================

    interpretation_html = (
        f'<div class="interpretation-card">'
        f'<div class="interpretation-title">INTERPRÉTATION</div>'
        f'<div class="interpretation-text">'
        f'{detailed_interpretation}'
        f'</div>'
        f'</div>'
    )

    st.markdown(
        interpretation_html,
        unsafe_allow_html=True
    )


    # ========================================================
    # FACTEURS DU PROFIL
    # ========================================================

    st.write("")
    st.subheader("Facteurs du profil")

    f1, f2, f3, f4 = st.columns(4)

    with f1:
        st.markdown(
            f'<div class="factor-card">'
            f'<div class="factor-icon">🏥</div>'
            f'<div class="factor-label">Hospitalisations précédentes</div>'
            f'<div class="factor-value">{number_inpatient}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with f2:
        st.markdown(
            f'<div class="factor-card">'
            f'<div class="factor-icon">🚑</div>'
            f'<div class="factor-label">Passages aux urgences</div>'
            f'<div class="factor-value">{number_emergency}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with f3:
        st.markdown(
            f'<div class="factor-card">'
            f'<div class="factor-icon">🛏️</div>'
            f'<div class="factor-label">Durée du séjour</div>'
            f'<div class="factor-value">{time_in_hospital} jours</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with f4:
        st.markdown(
            f'<div class="factor-card">'
            f'<div class="factor-icon">🩺</div>'
            f'<div class="factor-label">Nombre de diagnostics</div>'
            f'<div class="factor-value">{number_diagnoses}</div>'
            f'</div>',
            unsafe_allow_html=True
        )


    # ========================================================
    # MINI REPÈRES
    # ========================================================

    st.markdown(
        '<div class="model-reference">'
        '<strong>Repères :</strong> '
        'risque faible &lt; 30 % · '
        'risque intermédiaire 30–50 % · '
        'risque élevé ≥ 50 %.'
        '</div>',
        unsafe_allow_html=True
    )


    # ========================================================
    # PROFIL ANALYSE
    # ========================================================

    st.write("")

    with st.expander("👤 Voir le profil analysé"):

        col1, col2, col3 = st.columns(3)

        with col1:

            st.markdown("#### Patient")

            st.write(f"**Âge :** {age}")
            st.write(f"**Genre :** {gender}")
            st.write(f"**Race :** {race}")
            st.write(f"**Spécialité :** {medical_specialty}")

        with col2:

            st.markdown("#### Historique")

            st.write(
                f"**Durée du séjour :** {time_in_hospital} jours"
            )

            st.write(
                f"**Hospitalisations précédentes :** {number_inpatient}"
            )

            st.write(
                f"**Urgences précédentes :** {number_emergency}"
            )

            st.write(
                f"**Consultations ambulatoires :** {number_outpatient}"
            )

        with col3:

            st.markdown("#### Informations cliniques")

            st.write(
                f"**Nombre de diagnostics :** {number_diagnoses}"
            )

            st.write(
                f"**Médicaments :** {num_medications}"
            )

            st.write(
                f"**Insuline :** {insulin}"
            )

            st.write(
                f"**Diagnostic principal :** {diag_1_group}"
            )


    # ========================================================
    # NOTE
    # ========================================================

    st.markdown(
        '<div class="prediction-note">'
        "Cette estimation est générée par un modèle de Machine Learning. "
        "Elle constitue un outil d'aide à la prédiction et ne remplace "
        "pas l'évaluation ni la décision d'un professionnel de santé."
        "</div>",
        unsafe_allow_html=True
    )


# ============================================================
# BAS DE PAGE
# ============================================================

st.divider()


# ============================================================
# A PROPOS DU MODELE
# ============================================================

with st.expander("📊 À propos du modèle"):

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Modèle")

        st.write("**Algorithme :** XGBoost Classifier")
        st.write("**Type :** Classification binaire")
        st.write("**Classe positive :** réadmission < 30 jours")
        st.write("**Seuil de classification :** 0,50")

    with col2:

        st.markdown("#### Performances")

        st.write("**Accuracy :** 66,15 %")
        st.write("**Recall :** 55,44 %")
        st.write("**F1-score :** 26,77 %")
        st.write("**ROC-AUC :** 0,656")
        st.write("**PR-AUC :** 0,209")


# ============================================================
# VARIABLES IMPORTANTES
# ============================================================

with st.expander("🧠 Variables importantes"):

    st.write(
        "Parmi les variables qui contribuent le plus "
        "aux prédictions du modèle :"
    )

    st.markdown(
        """
        - Hospitalisations précédentes
        - Traitement antidiabétique
        - Diagnostic principal
        - Passages précédents aux urgences
        - Durée d'hospitalisation
        - Nombre de diagnostics
        - Tranche d'âge
        - Certaines spécialités médicales
        """
    )

    st.caption(
        "L'importance prédictive d'une variable "
        "ne démontre pas une relation causale."
    )


# ============================================================
# A PROPOS DU PROJET
# ============================================================

with st.expander("ℹ️ À propos du projet"):

    st.write(
        """
        Cette application a été développée dans le cadre
        d'un projet Data Science & Analytics à ESPRIT.
        """
    )

    st.write(
        "**Dataset :** "
        "Diabetes 130-US Hospitals for Years 1999–2008"
    )

    st.write(
        "**Objectif métier :** identifier les patients diabétiques "
        "présentant un risque de réadmission dans les "
        "30 jours suivant leur sortie."
    )

    st.write(
        "**Objectif Data Science :** développer un modèle "
        "de classification binaire permettant d'estimer "
        "ce risque."
    )