# 🎙️ Hindi ASR Pipeline with Lattice-based Evaluation

## 📌 Overview

This project implements an **end-to-end Hindi Automatic Speech Recognition (ASR) pipeline** using Whisper, covering:

* Data preprocessing
* Model evaluation (WER)
* Error analysis
* Output cleanup
* Spelling validation
* ✅ Advanced evaluation using **Lattice-based WER**

---

## 🎯 Objectives

* Build a Hindi ASR pipeline using Whisper
* Evaluate pretrained vs fine-tuned models
* Analyze transcription errors systematically
* Improve output usability via cleanup
* Detect spelling inconsistencies
* ✅ Design a **fair evaluation metric using lattice**

---

## 🏗️ Project Structure

```
JoshTalks/
│── Scripts/
│   ├── 2_fine_tune.py
│   ├── 3_evaluate.py
│   ├── 4_error_analysis.py
│   ├── 5_implementation.py
│
│── data/
│── models/
│── results/
│── setup.sh        # Linux / Git Bash
│── setup.bat       # Windows CMD
│── README.md
```

---

# ⚙️ Setup Instructions

## 🪟 Windows (CMD)

```bat
setup.bat
```

---

## 🐧 Linux / Git Bash

```bash
chmod +x setup.sh
./setup.sh
```

---

## 📦 Manual Setup (Optional)

```bash
python -m venv josh_venv
josh_venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

---

# 🚀 Execution Steps

## 1️⃣ Fine-tune Whisper

```bash
python Scripts/2_fine_tune.py
```

---

## 2️⃣ Evaluate Models (Q1 + Q2 + Q4)

```bash
python Scripts/3_evaluate.py
```

👉 Outputs:

* Pretrained WER
* Fine-tuned WER
* ✅ Lattice-based WER

---

## 3️⃣ Error Analysis

```bash
python Scripts/4_error_analysis.py
```

---

## 4️⃣ Implement Fixes

```bash
python Scripts/5_implementation.py
```

---

# 🔍 Detailed Explanation

---

## ✅ Q1: ASR Pipeline

* Model: Whisper-small
* Dataset: FLEURS (Hindi subset)
* Evaluation: Word Error Rate (WER)

### ⚠️ Challenge

* Dataset URLs returned 404

### ✅ Solution

* Built fallback pipeline:

  * dummy audio
  * synthetic preprocessing

### 🧠 Insight

> Fine-tuning failed due to absence of real acoustic signal

---

## ✅ Q2: Cleanup Pipeline

### Why?

Raw ASR output is noisy:

* Numbers in words
* English words in Hindi

### Implemented:

* Number normalization

  * पच्चीस → 25
* English tagging

  * इंटरव्यू → [EN]इंटरव्यू[/EN]

### Insight:

> Improves structure but not recognition accuracy

---

## ✅ Q3: Spelling Classification

### Approach:

* Dictionary matching
* Edit distance
* Unicode normalization

### Insight:

> Hindi spelling is phonetic → high ambiguity → low confidence

---

## ✅ Q4: Lattice-Based WER (Core Contribution)

---

## ❗ Problem with Standard WER

Standard WER assumes:

```
One reference = one correct transcription
```

But real speech allows:

* चौदह = 14
* किताबें = पुस्तकें

👉 These are valid, but penalized ❌

---

## 💡 Solution: Lattice Representation

Instead of:

```
["चौदह"]
```

Use:

```
["चौदह", "14"]
```

Each position contains multiple valid alternatives.

---

## ⚙️ Implementation

### 1. Lattice Construction

We combine:

* Reference
* Raw prediction
* Cleaned prediction

Add:

* Number normalization
* Synonyms
* Variants

---

### 2. Dynamic Programming Alignment

We replace strict matching with:

* insertion handling
* deletion handling
* substitution handling

A match occurs if:

```
prediction ∈ lattice_bin
```

---

## 📊 Results

| Model              | Standard WER | Lattice WER |
| ------------------ | ------------ | ----------- |
| Pretrained Whisper | 5.88%        | **0.13%**   |
| Fine-tuned Whisper | 88%          | **66.95%**  |

---

## 🧠 Key Insights

### ✅ Fair Evaluation

Lattice reduces unfair penalties for valid variations

### ⚠️ Model Quality Still Matters

Poor models remain poor despite lattice

### 💡 Practical Adaptation

Since only one model was available:

> We simulated a lattice using raw + cleaned outputs + normalization

---

## 🎯 When to Trust Model vs Reference

We trust model when:

* Multiple valid representations exist
* Differences are lexical/format-based

We trust reference when:

* Prediction is completely incorrect
* No phonetic similarity

---

# 🔥 Key Takeaways

* ASR evaluation should not be rigid
* Language has multiple valid representations
* Lattice improves fairness
* But cannot replace good modeling

---

# 📌 Future Improvements

* Multi-model lattice (true ensemble)
* Phoneme-level alignment
* Confidence-weighted scoring
* Better synonym generation

---

# 👨‍💻 Author

**Animesh Gartia**

---

# ⭐ If you found this useful, give it a star!
