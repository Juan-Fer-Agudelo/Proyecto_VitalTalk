import streamlit as st
import requests
import pandas as pd
from openai import OpenAI

# Configuración de página para modo oscuro y layout ancho
st.set_page_config(
    page_title="VitalTalk - Sistema Médico Avanzado",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS INYECTADO PARA ESTILO LIGHT MODE PREMIUM TURQUESA ---
st.markdown("""
    <style>
    /* Fondo principal light */
    .stApp {
        background-color: #f8fafc;
        color: #1e293b;
    }
    
    /* Contenedores y Tarjetas */
    [data-testid="stVerticalBlock"] > div:has(div.card) {
        background-color: transparent;
    }
    
    .card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 15px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        margin-bottom: 1rem;
    }
    
    /* Títulos y Acentos Turquesa */
    h1, h2, h3 {
        color: #00adb5 !important;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
    }
    
    .accent-text {
        color: #00adb5;
        font-weight: bold;
    }

    /* Botón EFECTUAR PREDICCIÓN con degradado Turquesa */
    .stButton > button {
        background: linear-gradient(90deg, #00adb5 0%, #008080 100%) !important;
        color: white !important;
        border: 1px solid #00adb5 !important;
        border-radius: 10px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stButton > button:hover {
        border-color: #008080 !important;
        box-shadow: 0 0 15px rgba(0, 173, 181, 0.4) !important;
        transform: translateY(-2px);
    }

    /* Botón Turquesa Alternativo/Destacado para Cardiología */
    div.heart-btn > div > button {
        background: linear-gradient(90deg, #00adb5 0%, #005f73 100%) !important;
        border-color: #005f73 !important;
    }
    div.heart-btn > div > button:hover {
        border-color: #00adb5 !important;
        box-shadow: 0 0 15px rgba(0, 173, 181, 0.5) !important;
    }

    /* Input text area y otros widgets */
    .stTextArea textarea, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
        background-color: #ffffff !important;
        color: #1e293b !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
    }
    
    label {
        color: #475569 !important;
        font-size: 0.85rem !important;
    }

    /* Header y Footer */
    .header-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 1rem 0;
        border-bottom: 1px solid #e2e8f0;
        margin-bottom: 2rem;
    }
    
    .footer-container {
        display: flex;
        justify-content: center;
        gap: 10px;
        margin-top: 3rem;
        padding: 1rem;
        border-top: 1px solid #e2e8f0;
    }
    
    .member-capsule {
        background-color: #f1f5f9;
        border: 1px solid #00adb5;
        color: #1e293b;
        padding: 4px 15px;
        border-radius: 20px;
        font-size: 0.8rem;
    }

    /* Iconos y mensajes vacíos */
    .empty-results {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        height: 400px;
        color: #64748b;
    }
    
    .microscope-icon {
        font-size: 80px;
        margin-bottom: 20px;
        opacity: 0.4;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LÓGICA DE BACKEND ---
def get_fallback_ai_response(prediction, probabilities, input_data):
    label = "RIESGO DETECTADO" if prediction == 1 else "SIN RIESGO APARENTE"
    color = "#ef4444" if prediction == 1 else "#10b981"
    
    # --- Extracción de variables ---
    age = input_data.get('Age')
    sex = "Masculino" if input_data.get('Sex') == 'M' else "Femenino"
    cp = input_data.get('ChestPainType')
    rbp = input_data.get('RestingBP')
    chol = input_data.get('Cholesterol')
    fbs = "Sí" if input_data.get('FastingBS') == 1 else "No"
    recg = input_data.get('RestingECG')
    mhr = input_data.get('MaxHR')
    exang = "Sí" if input_data.get('ExerciseAngina') == 'Y' else "No"
    oldpeak = input_data.get('Oldpeak')
    slope = input_data.get('ST_Slope')

    # --- Lógica de Sistema Experto con Textos Organizados ---
    sections = {
        "hemodinamica": [],
        "sintomatologia": [],
        "electrocardiografia": [],
        "metabolismo": []
    }
    
    # 1. Hemodinámica
    if rbp >= 140: sections["hemodinamica"].append(f"🚩 **Hipertensión Estadio 2 ({rbp} mmHg):** Presión arterial significativamente elevada. Aumenta el riesgo de daño orgánico y eventos coronarios agudos.")
    elif rbp >= 130: sections["hemodinamica"].append(f"⚠️ **Hipertensión Estadio 1 ({rbp} mmHg):** Presión limítrofe que requiere intervención en el estilo de vida.")
    
    if chol >= 240: sections["hemodinamica"].append(f"🚩 **Hipercolesterolemia ({chol} mg/dl):** Nivel de colesterol alto. Favorece la aterosclerosis y obstrucción de arterias coronarias.")
    elif chol >= 200: sections["hemodinamica"].append(f"⚠️ **Colesterol Elevado ({chol} mg/dl):** Nivel por encima de lo deseable. Se sugiere revisión de dieta.")

    # 2. Sintomatología
    if cp == 'ASY': sections["sintomatologia"].append("🚩 **Isquemia Silenciosa:** El dolor de pecho tipo asintomático es común en pacientes con diabetes o enfermedad coronaria avanzada.")
    if exang == 'Sí': sections["sintomatologia"].append("🚩 **Angina Positiva:** La presencia de dolor durante el esfuerzo es un indicador directo de insuficiencia de flujo sanguíneo al miocardio.")
    
    # 3. Electrocardiografía (ECG)
    if oldpeak >= 2.0: sections["electrocardiografia"].append(f"🚩 **Depresión Severa del ST ({oldpeak}):** Sugiere una isquemia subendocárdica significativa durante el estrés.")
    elif oldpeak > 0.5: sections["electrocardiografia"].append(f"⚠️ **Alteración del ST ({oldpeak}):** Se observa una desviación leve/moderada que amerita seguimiento clínico.")
    
    if slope == 'Down': sections["electrocardiografia"].append("🚩 **Pendiente Descendente:** Este patrón electrocardiográfico post-esfuerzo tiene una alta correlación con enfermedad de múltiples vasos.")
    if recg != 'Normal': sections["electrocardiografia"].append(f"⚠️ **Anomalía en Reposo ({recg}):** El ECG basal muestra signos de {'hipertrofia' if recg == 'LVH' else 'anomalías de onda ST-T'}.")

    # 4. Metabolismo
    if fbs == 'Sí': sections["metabolismo"].append("⚠️ **Desequilibrio Glucémico:** Glucosa en ayunas > 120 mg/dl. La diabetes es un multiplicador de riesgo cardiovascular.")

    # Construcción del informe altamente organizado
    html_report = f"""
    <div class="card" style="border-left: 8px solid {color}; background: #ffffff; border: 1px solid #e2e8f0;">
        <h2 style="color:{color} !important; margin-top:0;">📊 INFORME CLÍNICO INTELIGENTE</h2>
        <p style="font-size:1.2rem; margin-bottom:5px;"><b>ESTADO:</b> {label}</p>
        <p style="color:#475569; font-size:0.9rem;">Analizado para: {sex}, {age} años | Confianza: {max(probabilities)*100:.2f}%</p>
        
        <div style="background: rgba(0, 173, 181, 0.08); padding: 15px; border-radius: 10px; margin: 15px 0; border: 1px solid rgba(0, 173, 181, 0.2);">
            <h4 style="color:#00adb5; margin-top:0; font-size:1rem; margin-bottom:10px;">📉 Datos del Modelo</h4>
            <div style="display: flex; gap: 20px;">
                <div style="font-size: 0.9rem; color: #1e293b;"><b>• Modelo:</b> Random Forest</div>
                <div style="font-size: 0.9rem; color: #1e293b;"><b>• Exactitud:</b> 88.04%</div>
            </div>
        </div>
    """

    for title, items in [("🩸 PERFIL HEMODINÁMICO", "hemodinamica"), 
                        ("🫀 SINTOMATOLOGÍA Y ESFUERZO", "sintomatologia"),
                        ("📉 HALLAZGOS ECG", "electrocardiografia"),
                        ("🧪 FACTORES METABÓLICOS", "metabolismo")]:
        if sections[items]:
            html_report += f"<h4 style='color:#00adb5; font-size:0.95rem; margin-bottom:10px;'>{title}</h4>"
            for item in sections[items]:
                html_report += f"<div style='background:#f8fafc; border: 1px solid #e2e8f0; color:#1e293b; padding:10px; border-radius:5px; margin-bottom:8px; font-size:0.9rem;'>{item}</div>"

    if not any(sections.values()):
        html_report += "<p style='color:#10b981; text-align:center; padding:20px;'>✨ No se detectaron marcadores de riesgo críticos en las variables analizadas.</p>"

    html_report += f"""
        <div style="background:rgba(0, 173, 181, 0.08); border: 1px solid rgba(0, 173, 181, 0.2); padding:15px; border-radius:10px; margin-top: 20px;">
            <h4 style="color:#00adb5; margin-top:0; font-size:1rem;">💡 RECOMENDACIÓN VITALTALK</h4>
            <p style="font-size:0.9rem; line-height:1.5;">
                {'<b>ATENCIÓN PRIORITARIA:</b> Se recomienda encarecidamente una evaluación presencial con cardiología para realizar un ecocardiograma Doppler y prueba de esfuerzo nuclear.' if prediction == 1 else '<b>MANTENIMIENTO:</b> Continúe con su régimen actual. Se sugiere una re-evaluación en 12 meses o ante la aparición de nuevos síntomas.'}
            </p>
        </div>
        <p style="font-size:0.7rem; color:#4b5563; margin-top:15px; text-align:center;">
            Este informe es una interpretación estadística generada por el motor de VitalTalk v2.5.<br>
            <b>NO REEMPLAZA EL CRITERIO DE UN MÉDICO COLEGIADO.</b>
        </p>
    </div>
    """
    return html_report

def ask_llm(prediction, probabilities, features):
    client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")
    label = "Riesgo Cardíaco" if prediction == 1 else "Normal"
    role = "Experto en Cardiología"
    
    prompt = f"""
    Actúa como un {role}.
    Diagnóstico Sugerido: {label}
    Probabilidades: {probabilities}
    Datos: {features}
    Proporciona un análisis breve, profesional y técnico en español.
    """
    try:
        response = client.chat.completions.create(
            model="phi-3-mini-4k-instruct",
            messages=[{"role": "system", "content": f"{role}. Responde en español."},
                      {"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except:
        return None

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 🛠️ Configuración")
    show_diagnostic = st.toggle("Mostrar Módulo de Diagnóstico", value=True)
    st.markdown("---")
    st.info("VitalTalk v2.0 - Sistema de Apoyo Clínico Cardiovascular")

# 1. HEADER
st.markdown("""
    <div class="header-container">
        <div style="display:flex; align-items:center; gap:10px;">
            <span style="font-size:24px;">🔬</span>
            <span style="font-size:22px; font-weight:bold; letter-spacing:1px; color:#1e293b;">Vital<span style="color:#00adb5;">Talk</span></span>
        </div>
        <div style="display:flex; gap:10px;">
            <div class="member-capsule" style="border-color:#00adb5; font-size:0.7rem;">Juan Fernando Agudelo</div>
            <div class="member-capsule" style="border-color:#00adb5; font-size:0.7rem;">Diego Santos</div>
            <div class="member-capsule" style="border-color:#00adb5; font-size:0.7rem;">Jose Fernando Gomez</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# --- CUERPO PRINCIPAL ---
if show_diagnostic:
    col_left, col_right = st.columns([1.2, 2], gap="large")

    with col_left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 📥 Entrada de Datos Cardiovasculares")
        
        predict_clicked = False
        
        # Organizar en columnas para mayor orden
        c1, c2 = st.columns(2)
        
        with c1:
            st.markdown("**Datos Básicos**")
            age = st.number_input("Edad", min_value=1, max_value=120, value=45, step=1)
            sex = st.selectbox("Sexo", options=['M', 'F'])
            cp = st.selectbox("Tipo de Dolor de Pecho", options=['ATA', 'NAP', 'ASY', 'TA'])
            recg = st.selectbox("Resultado ECG", options=['Normal', 'ST', 'LVH'])
            fbs_val = st.selectbox("Azúcar en Ayunas > 120", options=['Yes', 'No'])
            exang_val = st.selectbox("Angina por Ejercicio", options=['Y', 'N'])
            slope = st.selectbox("Pendiente del ST", options=['Up', 'Flat', 'Down'])

        with c2:
            st.markdown("**Signos Vitales y Otros**")
            rbp = st.number_input("Presión Arterial (mmHg)", min_value=80, max_value=200, value=120)
            chol = st.number_input("Colesterol (mg/dl)", min_value=100, max_value=600, value=200)
            mhr = st.number_input("FC Máxima", min_value=60, max_value=220, value=150)
            st.markdown("<br>", unsafe_allow_html=True) # Espaciado
            oldpeak = st.slider("Depresión del ST (Oldpeak)", min_value=0.00, max_value=6.00, value=1.00, step=0.01)
        
        st.markdown('<div class="heart-btn">', unsafe_allow_html=True)
        if st.button("Iniciar Análisis Cardiovascular"):
            predict_clicked = True
        st.markdown('</div>', unsafe_allow_html=True)
            
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Protocolo de Análisis
        st.markdown(f"""
            <div class="card">
                <h3 style="font-size:1rem; margin-bottom:10px;">📋 Protocolo de Análisis Cardiovascular</h3>
                <ul style="font-size:0.85rem; color:#9ca3af; padding-left:20px;">
                    <li>Evaluación de 11 factores de riesgo cardiovascular.</li>
                    <li>Procesamiento vía Random Forest (88.04%).</li>
                    <li>Contraste con base de datos especializada.</li>
                    <li>Generación de informe asistido por IA.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    with col_right:
        if predict_clicked:
            try:
                with st.spinner("Procesando datos en red neuronal..."):
                    input_data_json = {
                        "Age": age, "Sex": sex, "ChestPainType": cp, "RestingBP": rbp,
                        "Cholesterol": chol, "FastingBS": 1 if fbs_val == "Yes" else 0, "RestingECG": recg,
                        "MaxHR": mhr, "ExerciseAngina": exang_val, "Oldpeak": oldpeak, "ST_Slope": slope
                    }
                    res = requests.post("http://localhost:5000/predict_heart", json=input_data_json).json()
                    features = list(input_data_json.values())

                    # Mostrar Resultados
                    st.markdown("### 📊 Resultados del Análisis")

                    label = "RIESGO DETECTADO" if res["prediction"] == 1 else "SIN RIESGO"
                    color = "#ef4444" if res["prediction"] == 1 else "#10b981"

                    # --- FILA 1: Clasificación + Gráfico de probabilidad ---
                    c1, c2 = st.columns([1, 1.4], gap="medium")

                    with c1:
                        st.markdown(f"""
                            <div class="card" style="text-align:center; border-top: 4px solid {color}; height:100%;">
                                <p style="font-size:0.85rem; margin:0; color:#475569; text-transform:uppercase; letter-spacing:1px;">Clasificación</p>
                                <h1 style="color:{color} !important; margin:12px 0; font-size:1.8rem;">{label}</h1>
                                <hr style="border-color:#e2e8f0; margin:10px 0;">
                                <p style="font-size:0.9rem; color:#475569; margin:4px 0;">Confianza del modelo</p>
                                <p style="font-size:2rem; font-weight:700; color:#1e293b; margin:0;">{max(res["probabilities"])*100:.1f}%</p>
                                <p style="font-size:0.8rem; color:#94a3b8; margin-top:8px;">Modelo: Random Forest · Exactitud: 88.04%</p>
                            </div>
                            """, unsafe_allow_html=True)

                    with c2:
                        st.markdown("#### 📉 Distribución de Probabilidad")
                        prob_labels = ["Normal", "Enfermo"]
                        prob_df = pd.DataFrame({"Estado": prob_labels, "Probabilidad": res["probabilities"]})
                        st.bar_chart(prob_df.set_index("Estado"), use_container_width=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    # --- FILA 2: Informe IA (ancho completo) ---
                    ai_text = ask_llm(res["prediction"], res["probabilities"], features)
                    if ai_text:
                        st.markdown(f'<div class="card"><h3>🤖 Informe IA VitalTalk</h3><p style="font-size:0.9rem; line-height:1.6;">{ai_text}</p></div>', unsafe_allow_html=True)
                    else:
                        st.markdown(get_fallback_ai_response(res["prediction"], res["probabilities"], input_data_json), unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Error en el procesamiento: {str(e)}")
        else:
            st.markdown("""
                <div class="empty-results">
                    <div class="microscope-icon">🫀</div>
                    <div style="font-size:1.2rem;">Sin datos procesados</div>
                    <div style="font-size:0.9rem; opacity:0.5;">Ingrese los valores en el panel izquierdo para iniciar el análisis cardiovascular.</div>
                </div>
                """, unsafe_allow_html=True)
else:
    st.markdown("""
        <div style="text-align:center; margin-top:100px; opacity:0.5;">
            <span style="font-size:100px;">🏠</span>
            <h2>Módulo de Diagnóstico Oculto</h2>
            <p>Active el módulo desde la barra lateral para comenzar.</p>
        </div>
        """, unsafe_allow_html=True)

# 3. FOOTER
st.markdown("""
    <div class="footer-container">
        <div class="member-capsule">Juan Fernando Agudelo</div>
        <div class="member-capsule">Diego Santos</div>
        <div class="member-capsule">Jose Fernando Gomez</div>
    </div>
    <div style="text-align:center; font-size:0.7rem; color:#4b5563; margin-top:10px;">
        PROYECTO VITALTALK © 2026 - SISTEMA DE APOYO CLÍNICO CARDIOVASCULAR
    </div>
    """, unsafe_allow_html=True)
