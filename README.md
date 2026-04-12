# Toxicity Predictor (ChemBERTa)
A Streamlit-based web application that predicts molecular toxicity from SMILES strings using a fine-tuned ChemBERTa model.

## Overview
This application allows users to input a SMILES string and get a toxicity prediction (Toxic / Not Toxic) along with prediction probabilities.
The model is based on a fine-tuned ChemBERTa transformer trained for binary toxicity classification.

## Tech Stack
- Python
- Streamlit
- Hugging Face Transformers
- PyTorch

## Model Details

- Model: ChemBERTa (fine-tuned)
- Task: Binary classification (Toxic / Not Toxic)
- Input: SMILES string
- Output: Class + probabilities

## Setup & Run

**1. **Clone the repo and navigate into it:****

    git clone https://github.com/ramya-njn/toxicity-predictor.git  
    cd toxicity-predictor  

**2. Create environment and install dependencies:**

    conda create -n toxicity python=3.10  
    conda activate toxicity  
    pip install -r requirements.txt  

**3. Run the application:**

    streamlit run app/main.py