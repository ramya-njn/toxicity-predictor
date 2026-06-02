import pandas as pd
import requests
import logging
from pathlib import Path
from datetime import datetime

# =========================
# Configuration
# =========================

API_URL = "http://127.0.0.1:8000/predict-batch"

INPUT_FILE = Path("data/molecules.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_FILE = OUTPUT_DIR / f"predictions_{TIMESTAMP}.csv"

BATCH_SIZE = 32
TIMEOUT = 60

# =========================
# Logging
# =========================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# =========================
# Load data
# =========================

logger.info(f"Loading input file: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

if "smiles" not in df.columns:
    raise ValueError("Input CSV must contain 'smiles' column")

smiles_list = df["smiles"].dropna().tolist()

logger.info(f"Loaded {len(smiles_list)} molecules")

# =========================
# Batch prediction
# =========================

all_results = []

for i in range(0, len(smiles_list), BATCH_SIZE):

    batch = smiles_list[i:i+BATCH_SIZE]

    logger.info(f"Processing batch {i//BATCH_SIZE + 1}")

    payload = {
        "smiles_list": batch
    }

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=TIMEOUT
        )

        response.raise_for_status()
        result_json = response.json()
        batch_results = result_json["results"]
        all_results.extend(batch_results)

    except requests.exceptions.RequestException as e:

        logger.error(f"API request failed: {e}")

        # Save failed records
        for smiles in batch:
            all_results.append({
                "smiles": smiles,
                "prediction": "ERROR",
                "probabilities": None
            })

# =========================
# Save results
# =========================

results_df = pd.DataFrame(all_results)
results_df.to_csv(OUTPUT_FILE, index=False)
logger.info(f"Saved predictions to: {OUTPUT_FILE}")
print("\n✅ Batch prediction completed successfully")
print(f"📁 Output file: {OUTPUT_FILE}")