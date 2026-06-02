import streamlit as st
import pandas as pd
import requests
import time

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Toxicity Predictor",
    page_icon="🧪",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict-batch"

MAX_MANUAL_SMILES = 100
MAX_CSV_SMILES = 10000

DISPLAY_ROWS = 100
REQUEST_TIMEOUT = 600

# ==================================================
# Session State
# ==================================================

if "results_df" not in st.session_state:
    st.session_state.results_df = None

if "prediction_runtime" not in st.session_state:
    st.session_state.prediction_runtime = None

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.main {
    background-color: #eef2ff;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* Metric Cards */

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 15px;
}

div[data-testid="stMetric"]:hover {
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
}

/* Buttons */

.stButton > button {
    width: 100%;
    background: linear-gradient(
    135deg,
    #dcfce7,
    #dbeafe
    );
    border: none;
    border-radius: 10px;
    padding: 0.7rem;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 0.4px;
    color: #052e16;        
}

.stDownloadButton > button {
    width: 100%;
    background: linear-gradient(
    135deg,
    #dcfce7,
    #dbeafe
    );
    border-radius: 10px;
    border: none;
    padding: 0.7rem;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 0.4px;
    color: #052e16;                
}

/* Text Area */                        
            
div[data-baseweb="textarea"] {
    border: 2px solid #334155 !important;
    border-radius: 12px !important;
    background-color: white;
}            

/* Upload box */

[data-testid="stFileUploader"] {
    border: 2px solid #334155 !important;
    border-radius: 12px;
    padding: 10px;
    background-color: white;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div style="
background:linear-gradient(
    135deg,
    #dcfce7,
    #dbeafe
);
padding:1rem 1.5rem;
border-radius:15px;
margin-bottom:20px;
">

<h1 style="
color:#14532d;
margin:0;
font-size:38px;
">
🧪 Toxicity Predictor
</h1>

<p style="
color:#166534;
margin-top:5px;
font-size:15px;
">
Predict molecular toxicity from SMILES strings
</p>

</div>
""", unsafe_allow_html=True)

# ==================================================
# DASHBOARD LAYOUT
# ==================================================

left_panel, right_panel = st.columns([2.5, 1])

smiles_list = []
uploaded_df = None

# ==================================================
# LEFT PANEL
# ==================================================

with left_panel:

    st.markdown("### Input Molecules")

    with st.container(border=True):

        input_mode = st.radio(
            "Choose Input Method",
            ["Manual Entry", "CSV Upload"],
            horizontal=True
        )

        if input_mode == "Manual Entry":

            user_input = st.text_area(
                "Enter SMILES strings (one per line)",
                height=220,
                placeholder="""
CCO
CCCCO
CCN(CC)CC
"""
            )

            if user_input:

                smiles_list = [
                    x.strip()
                    for x in user_input.split("\n")
                    if x.strip()
                ]

        else:

            uploaded_file = st.file_uploader(
                "Upload CSV file containing a smiles column",
                type=["csv"]
            )

            if uploaded_file:

                uploaded_df = pd.read_csv(uploaded_file)
                uploaded_df.columns = (
                    uploaded_df.columns
                    .str.strip()
                    .str.lower()
                )

                if "smiles" not in uploaded_df.columns:

                    st.error(
                        "CSV must contain a 'smiles' column"
                    )

                else:

                    smiles_list = (
                        uploaded_df["smiles"]
                        .fillna("")
                        .tolist()
                    )

                    st.success(
                        f"Loaded {len(smiles_list):,} molecules"
                    )

                    st.dataframe(
                        uploaded_df.head(),
                        use_container_width=True,
                    )

# ==================================================
# RIGHT PANEL
# ==================================================

with right_panel:

    st.markdown("### Summary")

    st.metric(
        "Loaded Molecules",
        len(smiles_list)
    )

    max_allowed = (
    MAX_MANUAL_SMILES
    if input_mode == "Manual Entry"
    else MAX_CSV_SMILES
    )

    st.metric(
        "Maximum Allowed",
        f"{max_allowed:,}"
    )

    if len(smiles_list) > 0:

        usage = min(
            len(smiles_list) / max_allowed,
            1.0
        )

        st.progress(usage)

        st.caption(
            f"{len(smiles_list)} / {max_allowed:,} molecules loaded"
        )

# ==================================================
# PREDICTION SECTION
# ==================================================

if smiles_list:

    if input_mode == "Manual Entry":

        max_allowed = MAX_MANUAL_SMILES

    else:

        max_allowed = MAX_CSV_SMILES

    if len(smiles_list) > max_allowed:

        st.error(
            f"Maximum allowed molecules = {max_allowed:,}"
        )

    else:

        st.markdown("<br>", unsafe_allow_html=True)

        if len(smiles_list) > 5000:

            st.warning(
                "Large batch detected. "
                "Prediction may take several minutes."
            )

        predict_clicked = st.button(
            "🚀 Predict Toxicity"
        )

        if predict_clicked:

            payload = {
                "smiles_list": smiles_list
            }

            try:
                start_time = time.time()
                with st.spinner(
                    "Running toxicity predictions..."
                ):

                    response = requests.post(
                        API_URL,
                        json=payload,
                        timeout=REQUEST_TIMEOUT
                    )

                    response.raise_for_status()

                    result_json = response.json()

                    elapsed_time = (
                        time.time() - start_time
                    )

                    st.session_state.prediction_runtime = (
                        elapsed_time
                    )

                    results = result_json["results"]

                    results_df = pd.DataFrame(
                        results
                    )

                    if uploaded_df is not None:

                        results_df = pd.concat(
                            [
                                uploaded_df.reset_index(drop=True),
                                results_df.drop(
                                    columns=["smiles"],
                                    errors="ignore"
                                )
                            ],
                            axis=1
                        )
                        st.session_state.results_df = results_df

                st.success(
                    "Prediction completed successfully!"
                )

                # ==================================
                # Prediction Summary
                # ==================================

                toxic_count = (
                    results_df["prediction"]
                    .astype(str)
                    .str.lower()
                    .eq("toxic")
                    .sum()
                )

                non_toxic_count = (
                    len(results_df)
                    - toxic_count
                )

                tox_pct = (
                    toxic_count
                    / len(results_df)
                )*100

                st.markdown("### Prediction Summary")

                c1, c2, c3, c4 = st.columns(4)

                with c1:
                    st.metric(
                        "Total",
                        len(results_df)
                    )

                with c2:
                    st.metric(
                        "Toxic",
                        toxic_count
                    )

                with c3:
                    st.metric(
                        "Non Toxic",
                        non_toxic_count
                    )

                with c4:   
                    st.metric(
                        "Toxicity %",
                        f"{tox_pct:.1f}%"
                    ) 

                st.info(
                        f"Prediction runtime: "
                        f"{st.session_state.prediction_runtime:.1f} sec"
                    )    
  
                # ==================================
                # Styled Results
                # ==================================

                st.markdown(
                    "### Prediction Results"
                )

                def highlight_prediction(value):

                    if str(value).lower() == "toxic":

                        return (
                            "background-color:#ffe5e5;"
                            "color:#b91c1c;"
                        )

                    return (
                        "background-color:#e8fff0;"
                        "color:#166534;"
                    )

                display_df = results_df.head(DISPLAY_ROWS)    

                styled_df = (
                    display_df.style.map(
                        highlight_prediction,
                        subset=["prediction"]
                    )
                )

                st.info(
                    f"Showing first "
                    f"{min(DISPLAY_ROWS, len(results_df))} rows "
                    f"of {len(results_df):,}"
                )

                st.dataframe(
                    styled_df,
                    use_container_width=True
                    
                )

                # ==================================
                # Download Results
                # ==================================

                csv = (
                    results_df
                    .to_csv(index=False)
                    .encode("utf-8")
                )

                st.download_button(
                    label="⬇ Download Predictions CSV",
                    data=csv,
                    file_name="toxicity_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            except requests.exceptions.RequestException as e:

                st.error(
                    f"API request failed: {e}"
                )