"""
Question 1: Automated Error Analysis
Systematic error sampling, categorization, and taxonomy building
"""

import json
import pandas as pd
import re
from pathlib import Path
from collections import defaultdict, Counter
import jiwer
from typing import List, Dict, Tuple
import unicodedata

# Configuration
RESULTS_DIR = Path("results")
ERROR_ANALYSIS_DIR = RESULTS_DIR / "error_analysis"
ERROR_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)


class ErrorAnalyzer:
    """Automated error analysis for ASR outputs"""
    
    def __init__(self, results_file):
        self.results_file = results_file
        self.errors = []
        self.error_taxonomy = defaultdict(list)
        
    def load_results(self):
        """Load evaluation results"""
        print(f"Loading results from {self.results_file}...")
        
        with open(self.results_file, 'r', encoding='utf-8') as f:
            self.results = json.load(f)
        
        print(f"Loaded {len(self.results)} samples")
    
    def find_errors(self):
        """
        Find all samples with errors
        An error occurs when prediction != reference
        """
        print("\nFinding error cases...")
        
        for sample in self.results:
            ref = sample['reference'].strip()
            pred = sample['prediction'].strip()
            
            if ref != pred:
                # Compute word-level differences
                ref_words = ref.split()
                pred_words = pred.split()
                
                # Use jiwer for detailed alignment
                measures = jiwer.compute_measures(ref, pred)
                
                error_info = {
                    'id': sample['id'],
                    'audio_id': sample.get('audio_id', ''),
                    'reference': ref,
                    'prediction': pred,
                    'wer': measures['wer'] * 100,
                    'substitutions': measures['substitutions'],
                    'deletions': measures['deletions'],
                    'insertions': measures['insertions'],
                    'hits': measures['hits'],
                    'ref_length': len(ref_words),
                    'pred_length': len(pred_words)
                }
                
                self.errors.append(error_info)
        
        print(f"Found {len(self.errors)} error cases out of {len(self.results)} samples")
        print(f"Error rate: {len(self.errors)/len(self.results)*100:.1f}%")
    
    def systematic_sampling(self, n=25, method='every_nth'):
        """
        Systematically sample error cases
        
        Methods:
        - 'every_nth': Sample every Nth error
        - 'stratified': Sample by error severity
        - 'random': Random sampling with seed
        """
        print(f"\nSystematic sampling: {n} samples using '{method}' method")
        
        if len(self.errors) < n:
            print(f"Warning: Only {len(self.errors)} errors available")
            sampled = self.errors
        else:
            if method == 'every_nth':
                # Sample every Nth error
                step = len(self.errors) // n
                sampled = [self.errors[i * step] for i in range(n)]
            
            elif method == 'stratified':
                # Stratify by WER (low, medium, high)
                sorted_errors = sorted(self.errors, key=lambda x: x['wer'])
                low = sorted_errors[:len(sorted_errors)//3]
                mid = sorted_errors[len(sorted_errors)//3:2*len(sorted_errors)//3]
                high = sorted_errors[2*len(sorted_errors)//3:]
                
                # Sample proportionally
                n_per_strata = n // 3
                sampled = (
                    low[::len(low)//n_per_strata][:n_per_strata] +
                    mid[::len(mid)//n_per_strata][:n_per_strata] +
                    high[::len(high)//n_per_strata][:n_per_strata]
                )
            
            elif method == 'random':
                # Random sampling with seed for reproducibility
                import random
                random.seed(42)
                sampled = random.sample(self.errors, n)
            
            else:
                raise ValueError(f"Unknown sampling method: {method}")
        
        print(f"Sampled {len(sampled)} error cases")
        
        # Save sampled errors
        df_sampled = pd.DataFrame(sampled)
        df_sampled.to_csv(ERROR_ANALYSIS_DIR / f"sampled_errors_{method}.csv", index=False)
        
        return sampled
    
    def categorize_error(self, error: Dict) -> List[str]:
        """
        Automatically categorize an error into one or more categories
        
        Categories:
        1. Number errors (digits vs words)
        2. English-Hindi code-mixing
        3. Spelling/phonetic errors
        4. Deletion errors (missing words)
        5. Insertion errors (extra words)
        6. Word order errors
        7. Punctuation errors
        8. Case/diacritics errors
        """
        categories = []
        
        ref = error['reference']
        pred = error['prediction']
        
        # 1. Number errors
        if self.has_number_error(ref, pred):
            categories.append('number_error')
        
        # 2. English-Hindi mixing
        if self.has_codemixing_error(ref, pred):
            categories.append('codemixing_error')
        
        # 3. Deletion errors
        if error['deletions'] > 0:
            categories.append('deletion_error')
        
        # 4. Insertion errors
        if error['insertions'] > 0:
            categories.append('insertion_error')
        
        # 5. Substitution (spelling/phonetic)
        if error['substitutions'] > 0:
            categories.append('substitution_error')
        
        # 6. Diacritics/Unicode normalization
        if self.has_diacritic_error(ref, pred):
            categories.append('diacritic_error')
        
        # Default if no specific category
        if not categories:
            categories.append('other_error')
        
        return categories
    
    def has_number_error(self, ref: str, pred: str) -> bool:
        """Check if error involves numbers"""
        # Numbers in Hindi: ०-९ or Western: 0-9
        digit_pattern = r'[\d०-९]+'
        
        ref_has_digits = bool(re.search(digit_pattern, ref))
        pred_has_digits = bool(re.search(digit_pattern, pred))
        
        # Number words in Hindi
        number_words = ['एक', 'दो', 'तीन', 'चार', 'पांच', 'सौ', 'हज़ार', 'लाख']
        
        ref_has_number_words = any(word in ref for word in number_words)
        pred_has_number_words = any(word in pred for word in number_words)
        
        # Error if mismatch between digits and words
        return (ref_has_digits != pred_has_digits) or (ref_has_number_words != pred_has_number_words)
    
    def has_codemixing_error(self, ref: str, pred: str) -> bool:
        """Check if error involves English-Hindi mixing"""
        # Detect English words (Latin script)
        latin_pattern = r'[a-zA-Z]+'
        
        ref_has_english = bool(re.search(latin_pattern, ref))
        pred_has_english = bool(re.search(latin_pattern, pred))
        
        return ref_has_english != pred_has_english
    
    def has_diacritic_error(self, ref: str, pred: str) -> bool:
        """Check for Unicode normalization / diacritic issues"""
        # Normalize and compare
        ref_normalized = unicodedata.normalize('NFKC', ref)
        pred_normalized = unicodedata.normalize('NFKC', pred)
        
        # If they match after normalization, it's a diacritic issue
        return ref_normalized == pred_normalized and ref != pred
    
    def build_taxonomy(self, sampled_errors):
        """
        Build error taxonomy from sampled errors
        Group errors by category with examples
        """
        print("\nBuilding error taxonomy...")
        
        for error in sampled_errors:
            categories = self.categorize_error(error)
            
            for category in categories:
                self.error_taxonomy[category].append(error)
        
        # Print summary
        print("\nError Taxonomy Summary:")
        print("=" * 60)
        
        for category, errors in sorted(self.error_taxonomy.items(), key=lambda x: len(x[1]), reverse=True):
            print(f"{category}: {len(errors)} cases ({len(errors)/len(sampled_errors)*100:.1f}%)")
        
        # Save detailed taxonomy with examples
        self.save_taxonomy()
    
    def save_taxonomy(self):
        """Save error taxonomy with examples"""
        
        taxonomy_report = []
        
        for category, errors in sorted(self.error_taxonomy.items(), key=lambda x: len(x[1]), reverse=True):
            # Take top 5 examples per category
            examples = errors[:5]
            
            category_report = {
                'category': category,
                'count': len(errors),
                'percentage': f"{len(errors)/sum(len(e) for e in self.error_taxonomy.values())*100:.1f}%",
                'examples': []
            }
            
            for i, error in enumerate(examples, 1):
                category_report['examples'].append({
                    'example_id': i,
                    'audio_id': error['audio_id'],
                    'reference': error['reference'],
                    'prediction': error['prediction'],
                    'wer': f"{error['wer']:.1f}%",
                    'analysis': self.analyze_error_cause(error, category)
                })
            
            taxonomy_report.append(category_report)
        
        # Save as JSON
        with open(ERROR_ANALYSIS_DIR / "error_taxonomy.json", 'w', encoding='utf-8') as f:
            json.dump(taxonomy_report, f, ensure_ascii=False, indent=2)
        
        # Save as readable markdown
        self.save_taxonomy_markdown(taxonomy_report)
        
        print(f"\nTaxonomy saved to:")
        print(f"  - {ERROR_ANALYSIS_DIR / 'error_taxonomy.json'}")
        print(f"  - {ERROR_ANALYSIS_DIR / 'error_taxonomy.md'}")
    
    def analyze_error_cause(self, error: Dict, category: str) -> str:
        """
        Provide reasoning for why this error occurred
        """
        ref = error['reference']
        pred = error['prediction']
        
        analyses = {
            'number_error': 'Model confused between digit representation and word form. Hindi ASR often struggles with number normalization.',
            'codemixing_error': 'English-Hindi code-mixing. Model may not correctly identify language switches in conversational Hindi.',
            'deletion_error': 'Words missing in prediction. Possibly due to unclear audio, overlapping speech, or model under-generating.',
            'insertion_error': 'Extra words in prediction. Model may be hallucinating or picking up background noise as speech.',
            'substitution_error': 'Phonetically similar words confused. Hindi has many similar-sounding phonemes that are acoustically close.',
            'diacritic_error': 'Unicode normalization issue. Different representations of same character (combining vs precomposed).',
            'other_error': 'Error does not fit standard categories. May need manual inspection.'
        }
        
        return analyses.get(category, 'Unknown error type')
    
    def save_taxonomy_markdown(self, taxonomy_report):
        """Save taxonomy as readable markdown"""
        
        md_content = "# Error Taxonomy Report\n\n"
        md_content += "## Overview\n\n"
        md_content += "This report categorizes errors found in the fine-tuned Whisper model outputs.\n\n"
        
        for category_data in taxonomy_report:
            category = category_data['category']
            count = category_data['count']
            percentage = category_data['percentage']
            
            md_content += f"## {category.replace('_', ' ').title()}\n\n"
            md_content += f"**Frequency:** {count} cases ({percentage})\n\n"
            
            md_content += "### Examples\n\n"
            
            for example in category_data['examples']:
                md_content += f"#### Example {example['example_id']}\n\n"
                md_content += f"- **Audio ID:** {example['audio_id']}\n"
                md_content += f"- **Reference:** {example['reference']}\n"
                md_content += f"- **Prediction:** {example['prediction']}\n"
                md_content += f"- **WER:** {example['wer']}\n"
                md_content += f"- **Analysis:** {example['analysis']}\n\n"
            
            md_content += "---\n\n"
        
        with open(ERROR_ANALYSIS_DIR / "error_taxonomy.md", 'w', encoding='utf-8') as f:
            f.write(md_content)
    
    def run_full_analysis(self, n_samples=25, sampling_method='every_nth'):
        """
        Run complete error analysis pipeline
        """
        print("=" * 60)
        print("AUTOMATED ERROR ANALYSIS")
        print("=" * 60)
        
        # Load results
        self.load_results()
        
        # Find all errors
        self.find_errors()
        
        # Systematic sampling
        sampled_errors = self.systematic_sampling(n=n_samples, method=sampling_method)
        
        # Build taxonomy
        self.build_taxonomy(sampled_errors)
        
        print("\n" + "=" * 60)
        print("ERROR ANALYSIS COMPLETE")
        print("=" * 60)
        print(f"\nResults saved to {ERROR_ANALYSIS_DIR}/")
        print("\nNext step: Review error_taxonomy.md and propose fixes")


def main():
    """Main execution"""
    
    # Analyze fine-tuned model errors
    # If fine-tuned results don't exist, analyze pretrained
    finetuned_results = RESULTS_DIR / "finetuned_results.json"
    pretrained_results = RESULTS_DIR / "pretrained_results.json"
    
    if finetuned_results.exists():
        print("Analyzing fine-tuned model errors...")
        analyzer = ErrorAnalyzer(finetuned_results)
    elif pretrained_results.exists():
        print("Fine-tuned results not found. Analyzing pretrained model...")
        analyzer = ErrorAnalyzer(pretrained_results)
    else:
        print("Error: No evaluation results found!")
        print("Please run 3_evaluate.py first.")
        return
    
    # Run analysis
    analyzer.run_full_analysis(n_samples=25, sampling_method='every_nth')
    
    print("\n✓ Error analysis complete!")


if __name__ == "__main__":
    main()
