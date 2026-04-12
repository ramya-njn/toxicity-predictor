import streamlit as st
from app.config_loader import load_config
from app.inference import load_model, predict

config = load_config()
LABELS = config['prediction']['labels']

@st.cache_resource
def get_model():
    return load_model()

tokenizer, model = get_model()

st.title('Toxicity Predictor')

st.markdown(
    """
    <style>
    /* Style for the button */
    div.stButton > button {
        font-size: 20px !important; 
        color: white !important; 
        background-color: green !important; 
        border: none; 
        padding: 10px 20px; 
        border-radius: 10px; 
        cursor: pointer; 
    }

    /* Style for the text input label */
    .stTextArea>div>div>textarea {
    font-size: 20px;
    background-color: lightgray!important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)
user_input = st.text_area(r"$\textsf{\large Enter a SMILES string}$")
button = st.button(r"$\textsf{\normalsize Predict Toxicity}$")

d = LABELS

if user_input and button:
    logits, pred, probs = predict(user_input, tokenizer, model)
    st.markdown('##### ' + 'Logits:' + ' ' + str(logits))
    st.markdown('##### ' + 'Prediction:' + ' ' + d[pred] + ' with probability ' + str(probs))
    
