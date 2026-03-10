# BERT Question Answering Model

A Question Answering (QA) system built using **DistilBERT** and the **SQuAD dataset**.
The model learns to extract answers from a given context paragraph based on a question.

This project demonstrates how transformer-based models can perform **extractive question answering**.

---

## Project Overview

The system takes:

**Context:** A paragraph of text
**Question:** A query about the paragraph

The model predicts the **answer span** within the context.

Example:

Context:

> The Taj Mahal is located in Agra, India and was built by Shah Jahan.

Question:

> Where is the Taj Mahal located?

Answer:

> Agra

---

## Model

This project uses **DistilBERT**, a lightweight version of BERT that is faster and smaller while maintaining good performance.

Model type:
Extractive Question Answering

Dataset:
SQuAD (Stanford Question Answering Dataset)

Training setup:

* Dataset subset used for faster CPU training
* Fine-tuned DistilBERT model
* HuggingFace Transformers library

---

## Project Structure

```
BERT-QA-System
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── exploration.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── inference.py
│   └── evaluate.py
│
├── configs/
│   └── config.py
│
├── outputs/
│   ├── models/
│   └── logs/
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Clone the repository:

```
git clone https://github.com/siddesh-thotam/BERT-Q-A-Model.git
cd BERT-Q-A-Model
```

Create virtual environment:

```
python -m venv venv
```

Activate environment:

Windows

```
venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

## Training the Model

Run:

```
python -m src.train
```

This will:

* Load the SQuAD dataset
* Preprocess question-context pairs
* Fine-tune DistilBERT
* Save the trained model to:

```
outputs/models/bert_qa_model
```

---

## Running Inference

Run:

```
python -m src.inference
```

Example output:

```
Question: Where is the Taj Mahal located?
Answer: Agra
```

---

## Technologies Used

Python
PyTorch
HuggingFace Transformers
HuggingFace Datasets
NumPy
Scikit-learn

---

## Future Improvements

* Train on the full SQuAD dataset
* Add evaluation metrics (F1 score and Exact Match)
* Build a Streamlit web interface
* Deploy the model as an API

---

