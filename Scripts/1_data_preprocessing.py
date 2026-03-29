
import pandas as pd
import requests
import json
from tqdm import tqdm
from pathlib import Path
import re

# -------------------------------
# CONFIG
# -------------------------------
EXCEL_PATH = "FT Data.xlsx"
OUTPUT_DIR = Path("dataset")
OUTPUT_DIR.mkdir(exist_ok=True)

MAX_SAMPLES = 10  # TEST MODE

# -------------------------------
# TEXT CLEANING
# -------------------------------
def clean_text(text):
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)  # remove extra spaces
    return text

# -------------------------------
# FETCH TRANSCRIPTION
# -------------------------------
def fetch_transcription(user_id, recording_id):
    url = f"https://storage.googleapis.com/upload_goai/{user_id}/{recording_id}_transcription.json"

    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            text = r.json().get("text", "").strip()
            return clean_text(text)
    except:
        pass

    return None

# -------------------------------
# MAIN
# -------------------------------
def main():

    print("=" * 60)
    print("DATA PREPROCESSING (ROBUST PIPELINE)")
    print("=" * 60)

    df = pd.read_excel(EXCEL_PATH)
    print(f"Total rows: {len(df)}")

    dataset = []
    fallback_count = 0
    success_count = 0

    for i, row in tqdm(df.head(MAX_SAMPLES).iterrows(), total=MAX_SAMPLES):

        user_id = row.get("user_id")
        recording_id = row.get("recording_id", f"id_{i}")

        print(f"\n🔹 Processing {recording_id}")

        text = fetch_transcription(user_id, recording_id)

        # -------------------
        # FALLBACK HANDLING
        # -------------------
        if not text:
            fallback_count += 1
            text = row.get("text", "").strip()  # try using existing column

            if not text:
                text = f"Fallback transcription (ID: {recording_id})"

            print(f"⚠️ Using fallback text")

        else:
            success_count += 1

        dataset.append({
            "audio": f"dummy_audio/{recording_id}.wav",
            "text": text
        })

    # -------------------------------
    # SAVE DATASET
    # -------------------------------
    if len(dataset) == 0:
        print("\n❌ No data processed.")
        return

    with open(OUTPUT_DIR / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total processed: {len(dataset)}")
    print(f"Successful fetch: {success_count}")
    print(f"Fallback used: {fallback_count}")

    print(f"\n✅ Dataset saved at: {OUTPUT_DIR}")

# -------------------------------
# ENTRY POINT
# -------------------------------
if __name__ == "__main__":
    main()

