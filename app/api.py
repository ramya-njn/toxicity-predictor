from fastapi import FastAPI
from pydantic import BaseModel
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI()

# Load model once 
model_name = "DeepChem/ChemBERTa-77M-MTR"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained("ramyanjn/ChemBERTaFTTox")
model.eval()

class SmilesInput(BaseModel):
    smiles: str

@app.get("/")
def home():
    return {"message": "Toxicity Predictor API"}

@app.post("/predict")
def predict(input: SmilesInput):
    encoded = tokenizer([input.smiles], padding=True, truncation=True, max_length=300, return_tensors='pt')
    with torch.no_grad():
        output = model(**encoded)
        probs = torch.softmax(output.logits, dim=1).detach().numpy()
    pred = int(np.argmax(probs, axis=1)[0])

    return {
        "prediction": "Toxic" if pred == 1 else "Not Toxic",
        "probabilities": probs.tolist()
    }

class BatchSmilesInput(BaseModel):
    smiles_list : list[str]

@app.post("/predict-batch")
def predict_batch(input: BatchSmilesInput):

    smiles_list = input.smiles_list

    INFERENCE_BATCH_SIZE = 128

    all_results = []

    for start in range(0, len(smiles_list), INFERENCE_BATCH_SIZE):

        batch_smiles = smiles_list[start:start + INFERENCE_BATCH_SIZE]

        encoded = tokenizer(
            batch_smiles,
            padding=True,
            truncation=True,
            max_length=300,
            return_tensors='pt'
        )

        with torch.no_grad():

            output = model(**encoded)

            probs = torch.softmax(
                output.logits,
                dim=1
            ).cpu().numpy()

        preds = np.argmax(probs, axis=1)

        for i, smiles in enumerate(batch_smiles):

            prediction = (
                "Toxic"
                if preds[i] == 1
                else "Not Toxic"
            )

            result = {
                "smiles": smiles,
                "prediction": prediction,
                "probabilities": probs[i].tolist()
            }

            all_results.append(result)

    return {
        "count": len(all_results),
        "results": all_results
    }