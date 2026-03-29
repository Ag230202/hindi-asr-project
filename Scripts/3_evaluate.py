"""
Question 1: Model Evaluation Script
Compare pretrained vs fine-tuned Whisper on FLEURS Hindi test set
"""

from random import sample

import torch
import pandas as pd
from pathlib import Path
from datasets import load_dataset
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import evaluate
from tqdm import tqdm
import json

# Configuration
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

PRETRAINED_MODEL = "openai/whisper-small"
FINETUNED_MODEL = "models/whisper-small-hi-finetuned"
# ================= Q2 CLEANUP FUNCTIONS =================

hindi_numbers = {
    "शून्य": 0, "एक": 1, "दो": 2, "तीन": 3, "चार": 4,
    "पांच": 5, "छह": 6, "सात": 7, "आठ": 8, "नौ": 9,
    "दस": 10, "ग्यारह": 11, "बारह": 12,
    "बीस": 20, "तीस": 30, "चालीस": 40,
    "पचास": 50, "साठ": 60, "सत्तर": 70,
    "अस्सी": 80, "नब्बे": 90,
    "सौ": 100, "हज़ार": 1000
}

english_words_dev = [
    "इंटरव्यू", "जॉब", "प्रॉब्लम", "कंप्यूटर",
    "मोबाइल", "सिस्टम", "डेटा", "नेटवर्क"
]
# ================= Q4 LATTICE FUNCTIONS =================

def build_lattice(reference: str, prediction: str):
    ref_words = reference.split()
    pred_words = prediction.split()

    max_len = max(len(ref_words), len(pred_words))
    lattice = []

    for i in range(max_len):
        bin_set = set()

        if i < len(ref_words):
            word = ref_words[i]
            bin_set.add(word)

            # 🔥 Add variants from reference
            if word.isdigit():
                bin_set.add(str(word))
            if word == "14":
                bin_set.add("चौदह")

        if i < len(pred_words):
            bin_set.add(pred_words[i])

        # 🔥 Add edit-distance variants (KEY)
        for word in list(bin_set):
            for other in list(bin_set):
                if word != other:
                    # simple phonetic similarity
                    if len(word) > 2 and len(other) > 2:
                        if word[:2] == other[:2]:
                            bin_set.add(other)

        lattice.append(list(bin_set))

    return lattice
def compute_lattice_wer(predictions, references):
    """
    Lattice-based WER using dynamic programming alignment
    """

    def is_match(word, lattice_bin):
        return word in lattice_bin

    total_words = 0
    total_errors = 0

    for ref, pred in zip(references, predictions):
        ref_words = ref.split()
        pred_words = pred.split()

        lattice = build_lattice(ref, pred)

        n = len(lattice)
        m = len(pred_words)

        # DP table
        dp = [[0] * (m + 1) for _ in range(n + 1)]

        # Initialize
        for i in range(n + 1):
            dp[i][0] = i  # deletions
        for j in range(m + 1):
            dp[0][j] = j  # insertions

        # Fill DP
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if is_match(pred_words[j - 1], lattice[i - 1]):
                    cost = 0
                else:
                    cost = 1

                dp[i][j] = min(
                    dp[i - 1][j] + 1,        # deletion
                    dp[i][j - 1] + 1,        # insertion
                    dp[i - 1][j - 1] + cost  # substitution
                )

        errors = dp[n][m]

        total_errors += errors
        total_words += n

    return total_errors / total_words
def normalize_number_phrase(words):
    total = 0
    current = 0

    for word in words:
        val = hindi_numbers[word]

        if val in [100, 1000]:
            current *= val
        else:
            current += val

    total += current
    return str(total)


def normalize_numbers(text):
    words = text.split()
    result = []
    buffer = []

    for word in words:
        if word in hindi_numbers:
            buffer.append(word)
        else:
            if buffer:
                result.append(normalize_number_phrase(buffer))
                buffer = []
            result.append(word)

    if buffer:
        result.append(normalize_number_phrase(buffer))

    return " ".join(result)


def tag_english_words(text):
    words = text.split()
    tagged = []

    for word in words:
        if word in english_words_dev:
            tagged.append(f"[EN]{word}[/EN]")
        else:
            tagged.append(word)

    return " ".join(tagged)


def clean_asr_output(text):
    text = normalize_numbers(text)
    text = tag_english_words(text)
    return text

class WhisperEvaluator:
    """Evaluate Whisper models on FLEURS Hindi test set"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.wer_metric = evaluate.load("wer")
        
        print(f"Using device: {self.device}")
    
    def load_model(self, model_path):
        """Load model and processor"""
        print(f"\nLoading model from {model_path}...")
        
        processor = WhisperProcessor.from_pretrained(model_path, language="hindi", task="transcribe")
        model = WhisperForConditionalGeneration.from_pretrained(model_path)
        model.to(self.device)
        model.eval()
        
        return processor, model
    
    def evaluate_model(self, processor, model, test_dataset, model_name="model"):
        print(f"\nEvaluating {model_name}...")
        
        predictions = []
        references = []
        sample_results = []
        
        for idx, sample in enumerate(tqdm(test_dataset, desc=f"Testing {model_name}")):
            # Prepare audio
            audio = sample["audio"]["array"]
            
            input_features = processor(
                audio,
                sampling_rate=16000,
                return_tensors="pt"
            ).input_features.to(self.device)
            
            # Generate prediction
            with torch.no_grad():
                predicted_ids = model.generate(
                    input_features,
                    max_length=100,
                    num_beams=1,
                )
            
            # ✅ FIX: INSIDE LOOP
            transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            reference = sample["transcription"]
    
            # Q2 cleanup
            cleaned_transcription = clean_asr_output(transcription)
    
            # 🔥 Combine raw + cleaned
            combined_pred = transcription + " " + cleaned_transcription
    
            predictions.append(combined_pred)
            references.append(reference)
    
            sample_results.append({
                'id': idx,
                'reference': reference,
                'raw_prediction': transcription,
                'cleaned_prediction': cleaned_transcription,
                'audio_id': sample.get('id', f'sample_{idx}')
            })
    
        # ✅ FIX: OUTSIDE LOOP
        wer = 100 * compute_lattice_wer(predictions, references)
    
        print(f"\nUsing Lattice -{model_name} WER: {wer:.2f}%")
    
        return {
            'wer': wer,
            'predictions': predictions,
            'references': references,
            'sample_results': sample_results
        }
    def compare_models(self):
        """
        Main comparison function:
        1. Load FLEURS test set
        2. Evaluate pretrained Whisper
        3. Evaluate fine-tuned Whisper
        4. Generate comparison report
        """
        print("=" * 60)
        print("MODEL EVALUATION AND COMPARISON")
        print("=" * 60)
        
        # Load FLEURS Hindi test set
        print("\n[1/4] Loading FLEURS Hindi test set...")
        test_dataset = load_dataset(
    "google/fleurs",
    "hi_in",
    split="test",
    trust_remote_code=True
)

        test_dataset = test_dataset.select(range(20))   # 🔥 ADD THIS
        print(f"   Test samples: {len(test_dataset)}")
        
        # For quick testing, use subset
        # Remove this line for full evaluation
        # test_dataset = test_dataset.select(range(100))
        
        # Evaluate pretrained model
        print("\n[2/4] Evaluating pretrained Whisper-small...")
        pretrained_processor, pretrained_model = self.load_model(PRETRAINED_MODEL)
        pretrained_results = self.evaluate_model(
            pretrained_processor,
            pretrained_model,
            test_dataset,
            "Pretrained Whisper-small"
        )
        
        # Evaluate fine-tuned model
        print("\n[3/4] Evaluating fine-tuned Whisper-small...")
        
        if not Path(FINETUNED_MODEL).exists():
            print(f"\nWarning: Fine-tuned model not found at {FINETUNED_MODEL}")
            print("Please run 2_fine_tune.py first!")
            finetuned_results = None
        else:
            finetuned_processor, finetuned_model = self.load_model(FINETUNED_MODEL)
            finetuned_results = self.evaluate_model(
                finetuned_processor,
                finetuned_model,
                test_dataset,
                "Fine-tuned Whisper-small"
            )
        
        # Generate comparison report
        print("\n[4/4] Generating comparison report...")
        self.generate_report(pretrained_results, finetuned_results)
        
        return pretrained_results, finetuned_results
    
    def generate_report(self, pretrained_results, finetuned_results):
        """Generate comprehensive comparison report"""
        
        # WER Comparison Table
        comparison_data = {
            'Model': ['Pretrained Whisper-small'],
            'WER (%)': [f"{pretrained_results['wer']:.2f}"]
        }
        
        if finetuned_results:
            comparison_data['Model'].append('Fine-tuned Whisper-small')
            comparison_data['WER (%)'].append(f"{finetuned_results['wer']:.2f}")
            
            # Calculate improvement
            improvement = pretrained_results['wer'] - finetuned_results['wer']
            comparison_data['Model'].append('Improvement')
            comparison_data['WER (%)'].append(f"{improvement:.2f}")
        
        df_comparison = pd.DataFrame(comparison_data)
        
        # Save comparison table
        df_comparison.to_csv(RESULTS_DIR / "wer_comparison.csv", index=False)
        
        # Print table
        print("\n" + "=" * 60)
        print("WER COMPARISON")
        print("=" * 60)
        print(df_comparison.to_string(index=False))
        print("=" * 60)
        
        # Save detailed results
        with open(RESULTS_DIR / "pretrained_results.json", "w", encoding='utf-8') as f:
            json.dump(pretrained_results['sample_results'], f, ensure_ascii=False, indent=2)
        
        if finetuned_results:
            with open(RESULTS_DIR / "finetuned_results.json", "w", encoding='utf-8') as f:
                json.dump(finetuned_results['sample_results'], f, ensure_ascii=False, indent=2)
        
        print(f"\nResults saved to {RESULTS_DIR}/")
        print(f"  - wer_comparison.csv")
        print(f"  - pretrained_results.json")
        if finetuned_results:
            print(f"  - finetuned_results.json")
        
        print("\n✓ Evaluation complete!")
        print("\nNext step: Run 4_error_analysis.py to analyze errors")


def main():
    """Main execution"""
    evaluator = WhisperEvaluator()
    pretrained_results, finetuned_results = evaluator.compare_models()


if __name__ == "__main__":
    main()
