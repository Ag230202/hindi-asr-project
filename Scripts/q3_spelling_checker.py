"""
Q3: Hindi Spelling Error Detection System
"""

import json
import pandas as pd
import unicodedata
from difflib import get_close_matches
from collections import Counter

# ==============================
# STEP 1: LOAD WORDS
# ==============================

def load_words_from_results(file_path):
    """
    Extract unique words from ASR results JSON
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    words = set()

    for sample in data:
        text = sample.get("reference", "") + " " + sample.get("raw_prediction", "")
        for w in text.split():
            words.add(w.strip())

    print(f"Total unique words extracted: {len(words)}")
    return list(words)


# ==============================
# STEP 2: BUILD DICTIONARY
# ==============================

def build_dictionary():
    """
    Build external dictionary ONLY (no dataset leakage)
    """
    base_words = [
        "है", "हैं", "था", "थी", "थे",
        "और", "लेकिन", "बहुत", "अच्छा", "बुरा",
        "मैं", "तुम", "वह", "हम",
        "किताब", "घर", "लोग", "समय", "दिन",
        "जाना", "खाना", "करना", "होना",
        "पानी", "स्कूल", "बच्चा", "काम",
        "साल", "भारत", "दिल्ली", "जीवन"
    ]

    return set(base_words)

# ==============================
# STEP 3: CLASSIFICATION LOGIC
# ==============================

def classify_word(word, dictionary):
    """
    Classify word as correct/incorrect with confidence
    """
    word_norm = unicodedata.normalize("NFKC", word)

    # Rule 1: Exact match
    if word_norm in dictionary:
        return "correct", "high", "Exact dictionary match"

    # Rule 2: Close match (edit distance)
    matches = get_close_matches(word_norm, dictionary, n=1, cutoff=0.8)

    if matches:
        return "incorrect", "medium", f"Close to '{matches[0]}'"

    # Rule 3: Unknown word
    return "incorrect", "low", "No match found"


# ==============================
# STEP 4: RUN CLASSIFIER
# ==============================

def run_classification(words, dictionary):
    results = []

    for word in words:
        label, confidence, reason = classify_word(word, dictionary)

        results.append({
            "word": word,
            "label": label,
            "confidence": confidence,
            "reason": reason
        })

    return results


# ==============================
# STEP 5: SAVE OUTPUT
# ==============================

def save_results(results):
    df = pd.DataFrame(results)

    # Required output
    df[["word", "label"]].to_csv("q3_word_classification.csv", index=False)

    # Full output (with confidence + reason)
    df.to_csv("q3_detailed_results.csv", index=False)

    print("\nFiles saved:")
    print(" - q3_word_classification.csv")
    print(" - q3_detailed_results.csv")

    return df


# ==============================
# STEP 6: LOW CONFIDENCE ANALYSIS
# ==============================

def analyze_low_confidence(df):
    low_conf = df[df["confidence"] == "low"]

    sample = low_conf.head(50)

    sample.to_csv("q3_low_confidence_sample.csv", index=False)

    print(f"\nLow confidence words: {len(low_conf)}")
    print("Sample saved to q3_low_confidence_sample.csv")

    return sample


# ==============================
# STEP 7: SUMMARY
# ==============================

def print_summary(df):
    counts = Counter(df["label"])

    print("\n===== SUMMARY =====")
    print(f"Correct words: {counts['correct']}")
    print(f"Incorrect words: {counts['incorrect']}")


# ==============================
# MAIN EXECUTION
# ==============================

def main():
    print("=" * 50)
    print("Q3: SPELLING ERROR DETECTION")
    print("=" * 50)

    # Step 1: Load words
    words = load_words_from_results("results/pretrained_results.json")

    # Step 2: Build dictionary
    dictionary = build_dictionary()

    # Step 3: Classify
    results = run_classification(words, dictionary)

    # Step 4: Save
    df = save_results(results)

    # Step 5: Analyze low confidence
    analyze_low_confidence(df)

    # Step 6: Summary
    print_summary(df)

    print("\n✓ Q3 Processing Complete!")


if __name__ == "__main__":
    main()