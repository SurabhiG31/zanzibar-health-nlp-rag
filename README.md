# Health Awareness NLP System for Zanzibar

Surabhi Gudla · ZDA25M001 · M.Tech Data Science and AI, IIT Madras Zanzibar

An NLP system to support awareness of seven heat- and water-related diseases common
in Zanzibar Malaria, Dengue, Typhoid, Hepatitis A, Hepatitis E, Gastroenteritis
and Jaundice. It has two modules

1. Symptom classifier predicts the likely disease from symptoms described in
   plain text, and asks a follow-up question when it is unsure.
2. RAG health chatbot answers health questions using live WHO fact sheets,
   so answers stay grounded in official sources.

 ⚕️ For awareness only. Not a substitute for professional medical advice.

## Notebooks

 File  What it does 
------
 `01_week3_experiments.ipynb`  TF-IDF + LR  NB  SVM  RF and DistilBERT baselines; pruning, quantization, coreset; ANOVA 
 `02_week4_coreset_alpha_mlp.ipynb`  Three-way hybrid coreset (k-Center + Uncertainty + Random) with a learnable α-MLP that predicts mixing weights 
 `03_module1_distilbert.ipynb`  DistilBERT training (3 seeds), pruning, INT8 quantization; saves `bert_s0.pt` 
 `04_module2_rag_gradio_demo.ipynb`  RAG pipeline, conversational symptom checker, evaluation, Gradio demo 

## Approach

Data `dux-tecblicsymptom-disease-dataset` (HuggingFace), filtered to 1,029
samples across 7 diseases; 701515 stratified split; 3 seeds.

Module 1 TF-IDF baselines and fine-tuned DistilBERT, plus compression
(magnitude pruning, quantization) and coreset selection for low-resource deployment.
The symptom checker asks a targeted follow-up question when confidence is below 0.60.

Module 2 (RAG)
- 7 WHO fact sheets scraped at runtime (requests + BeautifulSoup)
- Split into 60 chunks (250 words, 50-word overlap)
- Embedded with `all-MiniLM-L6-v2` (384-dim) and indexed in FAISS
- Top-4 chunks passed to Llama-3.1-8B (via Groq) with an instruction to answer only from context
- Evaluated with BLEU, ROUGE-L, context coverage and NLI faithfulness (`cross-encodernli-deberta-v3-small`)

## Results (test set)

### Module 1 Symptom classifier (mean ± std over 3 seeds)
 Model  Accuracy  F1 (macro) 
---------
 TF-IDF + Logistic Regression  98.06%  98.33% 
 TF-IDF + Naive Bayes  98.71%  98.88% 
 TF-IDF + SVM  98.06%  98.33% 
 TF-IDF + Random Forest  99.35%  99.44% 
 DistilBERT (fine-tuned)  98.49% ± 0.30  98.70% ± 0.26 

One-way ANOVA across models F = 31.0, p  0.05.

DistilBERT compression (best seed)
 Setting  Accuracy 
------
 Pruning 5–50%  98.71% (no loss) 
 Pruning 90%  16.77% 
 INT8 dynamic quantization  98.06% 
 Simulated 4-bit  31.61% 
 Simulated 2-bit  15.48% 

### α-MLP vs equal coreset weights
 Data fraction  α-MLP  Equal (13 each)  Δ 
------------
 5%  90.97%  87.10%  +3.87% 
 10%  96.77%  98.06%  −1.29% 
 25%  98.06%  98.71%  −0.65% 
 50%  98.06%  98.06%  0.00 

### Module 2 RAG chatbot (10 test questions)
 BLEU  ROUGE-L  Context coverage  Faithfulness (NLI) 
------------
 0.054  0.256  0.943  0.744 

BLEU and ROUGE-L are low because the model paraphrases rather than copying text.
Faithfulness is the more meaningful metric. It varied by question several scored
above 0.99, while four scored about 0.50 (only partly supported by the retrieved text).

## How to run

1. Open the notebooks in Google Colab (GPU runtime recommended for DistilBERT).
2. Groq API key notebook 04 asks for it at runtime. Get a free key at
   [console.groq.com](httpsconsole.groq.com). No key is stored in the code.
3. DistilBERT weights `bert_s0.pt` (~268 MB) is not included. Run notebook 03
   to train it, then place it in your Google Drive root. Without it, notebook 04
   falls back to a TF-IDF + Logistic Regression classifier.
4. Run notebook 04 top to bottom; the last cell launches the Gradio app.

## Tech stack

Python · PyTorch · HuggingFace Transformers · scikit-learn · sentence-transformers ·
FAISS · Groq (Llama-3.1-8B) · Gradio · BeautifulSoup

## Author

Surabhi Gudla  
M.Tech, Data Science and Artificial Intelligence  
Indian Institute of Technology Madras, Zanzibar Campus  
Roll No ZDA25M001  
