import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from app.config_loader import load_config

config = load_config()
BASE_MODEL = config['model']['base_model']
FINETUNED_MODEL = config['model']['finetuned_model']
MAX_LENGTH = config['inference']['max_length']

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(FINETUNED_MODEL)
    model.eval()
    return tokenizer, model


def predict(smiles, tokenizer, model):
    inputs = tokenizer(smiles, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors='pt')
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    probs = torch.softmax(logits, dim=1)
    pred = np.argmax(probs.detach().numpy(), axis=1)[0] 
    return logits, pred, probs[0][pred].item()
   

