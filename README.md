# 🧩 Inappropriate Comments — Toxic Text Classification

## 🧠 Project Overview

This project focuses on building a **multi-label text classification model** to detect **toxic or harmful language** in user-generated comments.  
It was inspired by a real-world challenge where the goal is to automatically flag comments containing hate speech, obscenity, insults, threats, or identity-based discrimination.

The implementation includes **text preprocessing, TF-IDF vectorization**, and **logistic regression classifiers** trained for each toxicity category, achieving solid ROC-AUC performance across multiple classes.

---

## 🎯 Objective

Develop and evaluate a **multi-label classification system** capable of identifying the presence of various toxic behaviors within text comments, including:

- `toxic`
- `severe_toxic`
- `obscene`
- `threat`
- `insult`
- `identity_hate`

---

## 🗂️ Dataset

The dataset contains thousands of user comments labeled with one or more toxicity categories.  
Each comment can belong to multiple classes simultaneously (e.g., both _toxic_ and _insult_).

| Column Name     | Description                                   |
| :-------------- | :-------------------------------------------- |
| `id`            | Unique identifier for each comment            |
| `comment_text`  | User-submitted text                           |
| `toxic`         | 1 if the comment contains general toxicity    |
| `severe_toxic`  | 1 if the toxicity is severe                   |
| `obscene`       | 1 if the comment contains obscene language    |
| `threat`        | 1 if the comment includes threats             |
| `insult`        | 1 if the comment contains insults             |
| `identity_hate` | 1 if the comment contains identity-based hate |

---

## 🪜 Project Workflow

### 1️⃣ Data Preprocessing

- Removed unnecessary characters, punctuation, and excessive whitespace.
- Normalized text (lowercasing, token cleaning).
- Split the dataset into **training**, **validation**, and **test** subsets.
- Handled missing text entries.

### 2️⃣ Text Vectorization

- Used **TF-IDF (Term Frequency–Inverse Document Frequency)** to represent comments numerically.
- Created separate matrices for **training** (`trn_term_doc`) and **validation** (`val_term_doc`).
- Applied a small `epsilon = 1e-9` constant to stabilize computations.

### 3️⃣ Model Training

- Trained one **Logistic Regression classifier** per toxicity label.
- Each classifier independently predicts the probability that a comment belongs to its category.
- Probabilities are combined to form the multi-label output.

## 📊 Model Evaluation

The model’s performance was measured using ROC-AUC for each toxicity class:

| Toxicity Category | ROC-AUC Score |
| :---------------- | :-----------: |
| `toxic`           |     0.879     |
| `severe_toxic`    |     0.875     |
| `obscene`         |     0.919     |
| `threat`          |     0.970     |
| `insult`          |     0.882     |
| `identity_hate`   |     0.886     |

## 🔎 Interpretation

- The model performs exceptionally well in identifying threats and obscene content.
- Overall ROC-AUC values around 0.88–0.97 indicate strong predictive power.
- Some overlap between categories suggests potential for future improvement using deep learning architectures such as LSTMs or BERT.

## 🧩 Tech Stack

| Category           | Tools / Libraries                |
| :----------------- | :------------------------------- |
| Language           | Python 3.x                       |
| Data Manipulation  | Pandas, NumPy                    |
| Text Processing    | Scikit-learn (TF-IDF Vectorizer) |
| Modeling           | Logistic Regression (per label)  |
| Evaluation Metrics | ROC-AUC, Accuracy, F1-score      |

## 🚀 Results Summary

- Achieved consistent ROC-AUC scores above 0.87 across all labels.
- The model effectively distinguishes between various forms of textual toxicity.
- The pipeline is modular, allowing easy replacement of the classifier (e.g., SVM, RandomForest, or Neural Nets).
- The preprocessing and TF-IDF stages ensure strong baseline performance with interpretable results.

## 🧾 Conclusion

This project successfully demonstrates a multi-label toxic comment classification system using classical machine learning.
Despite its simplicity, the pipeline achieves high ROC-AUC scores and provides a reliable foundation for real-time moderation systems or content filtering applications.
