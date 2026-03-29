"""
Question 1: Propose and Implement Fixes
Identify top 3 error types and implement practical solutions
"""

import json
import pandas as pd
from pathlib import Path
import re
from typing import List, Dict
from datasets import Dataset
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# Configuration
ERROR_ANALYSIS_DIR = Path("results/error_analysis")
FIXES_DIR = Path("results/fixes")
FIXES_DIR.mkdir(parents=True, exist_ok=True)


class ErrorFixProposer:
    """Propose and implement fixes for common error types"""
    
    def __init__(self, taxonomy_file):
        self.taxonomy_file = taxonomy_file
        self.load_taxonomy()
    
    def load_taxonomy(self):
        """Load error taxonomy"""
        with open(self.taxonomy_file, 'r', encoding='utf-8') as f:
            self.taxonomy = json.load(f)
        
        # Sort by frequency
        self.taxonomy = sorted(self.taxonomy, key=lambda x: x['count'], reverse=True)
    
    def propose_fixes(self):
        """
        Propose fixes for top 3 error categories
        """
        print("=" * 60)
        print("PROPOSED FIXES FOR TOP 3 ERROR CATEGORIES")
        print("=" * 60)
        
        proposals = []
        
        # Get top 3 categories
        top_3_categories = self.taxonomy[:3]
        
        for i, category_data in enumerate(top_3_categories, 1):
            category = category_data['category']
            count = category_data['count']
            
            print(f"\n{i}. {category.replace('_', ' ').title()}")
            print(f"   Frequency: {count} cases ({category_data['percentage']})")
            
            # Propose specific fixes based on category
            fix_proposal = self.get_fix_proposal(category)
            
            print(f"\n   Proposed Fix:")
            print(f"   {fix_proposal['title']}")
            print(f"\n   Description:")
            print(f"   {fix_proposal['description']}")
            print(f"\n   Implementation:")
            print(f"   {fix_proposal['implementation']}")
            print(f"\n   Expected Impact:")
            print(f"   {fix_proposal['impact']}")
            
            proposals.append({
                'rank': i,
                'category': category,
                'count': count,
                'percentage': category_data['percentage'],
                **fix_proposal
            })
        
        # Save proposals
        with open(FIXES_DIR / "proposed_fixes.json", 'w', encoding='utf-8') as f:
            json.dump(proposals, f, ensure_ascii=False, indent=2)
        
        self.save_proposals_markdown(proposals)
        
        return proposals
    
    def get_fix_proposal(self, category: str) -> Dict:
        """
        Get specific fix proposal for each error category
        """
        fix_proposals = {
            'number_error': {
                'title': 'Number Normalization Post-Processing',
                'description': 'Add a post-processing step that converts Hindi number words to digits. Create a rule-based system to handle simple and compound numbers.',
                'implementation': 'Build a dictionary-based converter (एक→1, दो→2, etc.) with support for compound numbers (तीन सौ चौवन→354). Apply after ASR inference.',
                'impact': 'Should reduce number-related WER by 30-50%. Easy to implement and maintain.',
                'difficulty': 'Low',
                'time_estimate': '2-3 hours'
            },
            'codemixing_error': {
                'title': 'Bilingual Tokenization Enhancement',
                'description': 'Fine-tune with augmented data that explicitly handles English-Hindi code-mixing. Add English words in Devanagari script to training data.',
                'implementation': 'Create synthetic examples with common English words (computer→कंप्यूटर). Use transliteration library to expand vocabulary. Retrain model.',
                'impact': 'Should improve code-mixing accuracy by 20-40%. Requires retraining.',
                'difficulty': 'Medium',
                'time_estimate': '4-6 hours'
            },
            'deletion_error': {
                'title': 'Audio Quality Filtering and Augmentation',
                'description': 'Filter low-quality audio samples and apply data augmentation to improve robustness. Add noise augmentation during training.',
                'implementation': 'Use librosa to detect audio quality metrics (SNR, energy). Filter or augment low-quality samples. Add background noise during training.',
                'impact': 'Should reduce deletion errors by 15-25%. Improves model robustness.',
                'difficulty': 'Medium',
                'time_estimate': '3-5 hours'
            },
            'insertion_error': {
                'title': 'Voice Activity Detection (VAD) Pre-processing',
                'description': 'Add VAD to remove silence and non-speech segments before inference. This reduces hallucination of words in silent portions.',
                'implementation': 'Use webrtcvad or silero-vad to detect speech segments. Trim audio before ASR. Only transcribe speech portions.',
                'impact': 'Should reduce insertion errors by 20-30%. Prevents hallucination.',
                'difficulty': 'Low',
                'time_estimate': '2-3 hours'
            },
            'substitution_error': {
                'title': 'Phonetic Confusion Pair Handling',
                'description': 'Identify common phonetically similar word pairs that get confused. Add targeted training data with these pairs.',
                'implementation': 'Analyze substitution patterns to find confusion pairs (e.g., "क" vs "ख"). Create augmented samples emphasizing these distinctions.',
                'impact': 'Should reduce specific substitution errors by 10-20%. Targeted improvement.',
                'difficulty': 'High',
                'time_estimate': '6-8 hours'
            },
            'diacritic_error': {
                'title': 'Unicode Normalization Post-Processing',
                'description': 'Apply consistent Unicode normalization (NFKC) to all outputs. This handles combining vs precomposed character issues.',
                'implementation': 'Add unicodedata.normalize("NFKC", text) as final post-processing step after all ASR outputs.',
                'impact': 'Should eliminate diacritic errors completely (100% for this category).',
                'difficulty': 'Very Low',
                'time_estimate': '15-30 minutes'
            },
            'other_error': {
                'title': 'Manual Review and Pattern Analysis',
                'description': 'Manually review "other" category errors to identify new patterns. May reveal categories not caught by automated analysis.',
                'implementation': 'Review error examples manually. Look for common patterns. Create new categories or fixes as needed.',
                'impact': 'Variable. May uncover significant new error types.',
                'difficulty': 'Low',
                'time_estimate': '2-3 hours'
            }
        }
        
        return fix_proposals.get(category, {
            'title': 'Generic Error Mitigation',
            'description': 'Collect more diverse training data for this error type.',
            'implementation': 'Analyze error patterns and collect targeted training examples.',
            'impact': 'Variable, depends on data quality and quantity.',
            'difficulty': 'Medium',
            'time_estimate': '4-6 hours'
        })
    
    def save_proposals_markdown(self, proposals):
        """Save proposals as markdown"""
        
        md_content = "# Proposed Fixes for Top 3 Error Categories\n\n"
        
        for proposal in proposals:
            md_content += f"## {proposal['rank']}. {proposal['category'].replace('_', ' ').title()}\n\n"
            md_content += f"**Frequency:** {proposal['count']} cases ({proposal['percentage']})\n\n"
            md_content += f"### {proposal['title']}\n\n"
            md_content += f"**Description:**\n{proposal['description']}\n\n"
            md_content += f"**Implementation:**\n{proposal['implementation']}\n\n"
            md_content += f"**Expected Impact:**\n{proposal['impact']}\n\n"
            md_content += f"**Difficulty:** {proposal['difficulty']}\n"
            md_content += f"**Time Estimate:** {proposal['time_estimate']}\n\n"
            md_content += "---\n\n"
        
        with open(FIXES_DIR / "proposed_fixes.md", 'w', encoding='utf-8') as f:
            f.write(md_content)


class NumberNormalizationFix:
    """
    Implementation of Fix #1: Number Normalization Post-Processing
    This is the easiest fix to implement and show results
    """
    
    def __init__(self):
        # Hindi number mappings
        self.units = {
            'शून्य': 0, 'एक': 1, 'दो': 2, 'तीन': 3, 'चार': 4,
            'पांच': 5, 'पाँच': 5, 'छह': 6, 'छः': 6, 'सात': 7,
            'आठ': 8, 'नौ': 9, 'दस': 10
        }
        
        self.teens = {
            'ग्यारह': 11, 'बारह': 12, 'तेरह': 13, 'चौदह': 14,
            'पंद्रह': 15, 'सोलह': 16, 'सत्रह': 17, 'अठारह': 18,
            'उन्नीस': 19, 'बीस': 20
        }
        
        self.tens = {
            'बीस': 20, 'तीस': 30, 'चालीस': 40, 'पचास': 50,
            'साठ': 60, 'सत्तर': 70, 'अस्सी': 80, 'नब्बे': 90
        }
        
        self.multipliers = {
            'सौ': 100, 'हज़ार': 1000, 'हजार': 1000,
            'लाख': 100000, 'करोड़': 10000000
        }
        
        # Compound mappings for common numbers
        self.compounds = {
            'इक्कीस': 21, 'बाईस': 22, 'तेईस': 23, 'चौबीस': 24,
            'पच्चीस': 25, 'छब्बीस': 26, 'सत्ताईस': 27, 'अट्ठाईस': 28,
            'उनतीस': 29, 'इकतीस': 31, 'बत्तीस': 32, 'पैंतीस': 35,
            'छत्तीस': 36, 'अड़तीस': 38, 'उनचास': 49, 'इक्यावन': 51,
            'बावन': 52, 'तिरपन': 53, 'चौवन': 54, 'पचपन': 55,
            'छप्पन': 56, 'सत्तावन': 57, 'अट्ठावन': 58, 'उनसठ': 59,
            'इकसठ': 61, 'बासठ': 62, 'तिरसठ': 63, 'चौंसठ': 64,
            'पैंसठ': 65, 'छियासठ': 66, 'सड़सठ': 67, 'अड़सठ': 68,
            'उनहत्तर': 69, 'इकहत्तर': 71, 'बहत्तर': 72
        }
    
    def convert_to_number(self, text: str) -> str:
        """
        Convert Hindi number words to digits in text
        """
        words = text.split()
        result = []
        i = 0
        
        while i < len(words):
            word = words[i]
            
            # Check direct mappings first
            if word in self.compounds:
                result.append(str(self.compounds[word]))
                i += 1
            elif word in self.units:
                result.append(str(self.units[word]))
                i += 1
            elif word in self.teens:
                result.append(str(self.teens[word]))
                i += 1
            elif word in self.tens:
                result.append(str(self.tens[word]))
                i += 1
            elif word in self.multipliers:
                # Handle multipliers (सौ, हज़ार, etc.)
                if result and result[-1].isdigit():
                    last_num = int(result.pop())
                    result.append(str(last_num * self.multipliers[word]))
                else:
                    result.append(str(self.multipliers[word]))
                i += 1
            else:
                result.append(word)
                i += 1
        
        return ' '.join(result)
    
    def apply_fix(self, text: str) -> str:
        """
        Apply number normalization fix to text
        """
        return self.convert_to_number(text)
    
    def evaluate_fix(self, test_cases: List[Dict]):
        """
        Evaluate fix on test cases
        Returns before/after WER comparison
        """
        print("\n" + "=" * 60)
        print("IMPLEMENTING FIX: Number Normalization")
        print("=" * 60)
        
        results = []
        
        for case in test_cases:
            reference = case['reference']
            prediction_before = case['prediction']
            
            # Apply fix
            prediction_after = self.apply_fix(prediction_before)
            
            # Compute WER before and after
            import jiwer
            wer_before = jiwer.wer(reference, prediction_before) * 100
            wer_after = jiwer.wer(reference, prediction_after) * 100
            
            improvement = wer_before - wer_after
            
            results.append({
                'id': case.get('id', ''),
                'reference': reference,
                'prediction_before': prediction_before,
                'prediction_after': prediction_after,
                'wer_before': wer_before,
                'wer_after': wer_after,
                'improvement': improvement
            })
        
        # Save results
        df_results = pd.DataFrame(results)
        df_results.to_csv(FIXES_DIR / "number_normalization_results.csv", index=False)
        
        # Print summary
        avg_wer_before = df_results['wer_before'].mean()
        avg_wer_after = df_results['wer_after'].mean()
        avg_improvement = avg_wer_before - avg_wer_after
        
        print(f"\nResults on {len(test_cases)} test cases:")
        print(f"  Average WER before fix: {avg_wer_before:.2f}%")
        print(f"  Average WER after fix:  {avg_wer_after:.2f}%")
        print(f"  Average improvement:    {avg_improvement:.2f}%")
        
        # Show examples
        print("\nExample improvements:")
        for i, row in df_results.head(5).iterrows():
            print(f"\nCase {i+1}:")
            print(f"  Reference:  {row['reference']}")
            print(f"  Before fix: {row['prediction_before']}")
            print(f"  After fix:  {row['prediction_after']}")
            print(f"  WER improvement: {row['wer_before']:.1f}% → {row['wer_after']:.1f}%")
        
        print(f"\n✓ Fix evaluation complete!")
        print(f"Results saved to {FIXES_DIR}/number_normalization_results.csv")


def main():
    """Main execution"""
    
    # Load taxonomy and propose fixes
    taxonomy_file = ERROR_ANALYSIS_DIR / "error_taxonomy.json"
    
    if not taxonomy_file.exists():
        print("Error: Taxonomy file not found!")
        print("Please run 4_error_analysis.py first.")
        return
    
    # Propose fixes
    proposer = ErrorFixProposer(taxonomy_file)
    proposals = proposer.propose_fixes()
    
    print(f"\n✓ Proposals saved to {FIXES_DIR}/proposed_fixes.md")
    
    # Implement number normalization fix (easiest to implement)
    print("\n" + "=" * 60)
    print("IMPLEMENTING FIX #1: Number Normalization")
    print("=" * 60)
    
    # Load some error cases with numbers
    with open(taxonomy_file, 'r', encoding='utf-8') as f:
        taxonomy = json.load(f)
    
    # Find number error examples
    number_errors = None
    for category in taxonomy:
        if category['category'] == 'number_error':
            number_errors = category['examples']
            break
    
    if number_errors:
        # Implement and evaluate fix
        fix = NumberNormalizationFix()
        fix.evaluate_fix(number_errors)
    else:
        print("\nNo number errors found in taxonomy.")
        print("Creating synthetic examples for demonstration...")
        
        # Synthetic examples
        test_cases = [
            {
                'id': 'test_1',
                'reference': 'मैंने 100 किताबें खरीदीं',
                'prediction': 'मैंने सौ किताबें खरीदीं'
            },
            {
                'id': 'test_2',
                'reference': 'उसकी उम्र 25 साल है',
                'prediction': 'उसकी उम्र पच्चीस साल है'
            },
            {
                'id': 'test_3',
                'reference': 'यह 354 रुपये का है',
                'prediction': 'यह तीन सौ चौवन रुपये का है'
            }
        ]
        
        fix = NumberNormalizationFix()
        fix.evaluate_fix(test_cases)


if __name__ == "__main__":
    main()
