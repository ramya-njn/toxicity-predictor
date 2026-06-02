# Toxicity Predictor (ChemBERTa)

A production-style molecular toxicity prediction platform built using Streamlit, FastAPI, and a fine-tuned ChemBERTa model.

The application supports both single-molecule and batch toxicity prediction from SMILES strings, including CSV upload and downloadable prediction reports.

---

## Features

* Predict toxicity from SMILES strings
* Batch prediction using CSV upload
* Download prediction results as CSV
* FastAPI backend for scalable inference
* Streamlit frontend for interactive use
* Support for up to 10,000 molecules per batch
* Swagger API documentation for testing endpoints

---

## Architecture

```text
Streamlit UI
      ↓
FastAPI Backend
      ↓
ChemBERTa Model
```

The Streamlit application acts as the user interface while all inference is handled through FastAPI endpoints.

---

## Tech Stack

* Python
* Streamlit
* FastAPI
* Hugging Face Transformers
* PyTorch
* Pandas
* Uvicorn

---

## Model Details

* Model: Fine-tuned ChemBERTa
* Task: Binary toxicity classification
* Input: SMILES string
* Output:

  * Toxic / Non Toxic prediction
  * Prediction probabilities

---

## Project Structure

```text
toxicity_predictor/
│
├── app/
│   ├── api.py
│   ├── inference.py
│   ├── main.py
│   └── config_loader.py
│
├── scripts/
│   └── batch_predict.py
│
├── config/
│   └── config.yaml
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/ramya-njn/toxicity-predictor.git
cd toxicity-predictor
```

### Create Environment

```bash
conda create -n toxicity python=3.10
conda activate toxicity
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

### Start FastAPI Backend

```bash
uvicorn app.api:app --reload
```

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

### Start Streamlit Frontend

Open a second terminal:

```bash
conda activate toxicity
streamlit run app/main.py
```

---

## API Endpoints

### Single Molecule Prediction

```text
POST /predict
```

Input:

```json
{
  "smiles": "CCO"
}
```

### Batch Prediction

```text
POST /predict-batch
```

Input:

```json
{
  "smiles_list": [
    "CCO",
    "CCN"
  ]
}
```

---

## Batch Workflow

1. Upload a CSV containing a `smiles` column
2. Run toxicity prediction
3. Review prediction summary
4. Download prediction results as CSV

---

## Current Version

### v2.0

Major enhancements include:

* FastAPI backend integration
* Batch prediction endpoint
* CSV upload support
* Downloadable prediction reports
* Improved Streamlit user interface
* Scalable architecture for large molecular datasets

```
```
