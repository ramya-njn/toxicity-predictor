from app.inference import load_model, predict
import torch

def test_prediction():
    tokenizer, model = load_model()
    test_smiles = 'CCO' # Example SMILES string for ethanol
    logits, pred, prob = predict(test_smiles, tokenizer, model)
    assert isinstance(logits, torch.Tensor), "Logits should be a torch.Tensor"
    assert isinstance(pred, int), "Prediction should be an integer"
    assert isinstance(prob, float), "Probability should be a float"    
    assert pred in [0, 1], "Prediction should be either 0 (non-toxic) or 1 (toxic)"
