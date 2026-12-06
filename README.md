# AI Architecture: Deep Learning & Transformers — Hands-on Labs

**Author & trainer:** Nagarjuna Naidu
**Format:** 3-day instructor-led programme · Jupyter notebooks · Python

These are the hands-on labs for all three days. Each notebook has step-by-step comments, short theory notes,
"✋ Try it yourself" exercises and a recap. Every notebook runs on a normal laptop **CPU**. No GPU is needed.

---

## 📅 Lab map

| Day | Session | Notebook | What you build |
|---|---|---|---|
| Setup | — | `setup/00_environment_check.ipynb` | Checks libraries and pre-downloads all datasets and models |
| **1** | S1 DL & NN Fundamentals | `day1/S01_DL_NN_Fundamentals.ipynb` | Perceptron from scratch, activation functions, ML vs DL on raw pixels, representation learning |
| 1 | S2 ANN Training Mechanics | `day1/S02_ANN_From_Scratch_NumPy.ipynb` | 2-layer ANN in pure NumPy on **PIMA Diabetes**: forward pass, BCE loss, backprop, gradient check, GD variants |
| 1 | S3 Keras + Optimisers & Regularisation | `day1/S03_Keras_Optimisers_Regularisation.ipynb` | Keras ANN on PIMA, EarlyStopping, SGD/RMSProp/Adam, Dropout, BatchNorm, Keras Tuner |
| 1 | S4 Classical NLP (1) | `day1/S04_Classical_NLP_Pipeline_TFIDF.ipynb` | CSV/JSON, regex, tokenisation, POS, NER, lemmatisation, TF-IDF, keyword extraction |
| 1 | S5 Classical NLP (2) | `day1/S05_Text_Classification_Sentiment.ipynb` | TF-IDF + LogReg / SVM text classification, sentiment pipeline, VADER |
| **2** | S6 Embeddings | `day2/S06_Embeddings_Word2Vec_Sentence_FAISS.ipynb` | Word2Vec, GloVe, sentence embeddings, review sentiment classifier, FAQ semantic search with FAISS |
| 2 | S7 Sequence Models | `day2/S07_RNN_LSTM_GRU_IMDB.ipynb` | Vanishing gradient, **IMDB** RNN vs LSTM vs GRU vs Bi-LSTM, LSTM time-series anomaly detection |
| 2 | S8 Encoder-Decoder & Attention | `day2/S08_Encoder_Decoder_Attention.ipynb` | Seq2seq date translator with/without attention, self-attention from scratch, multi-head, positional encoding |
| 2 | S9 Transformers Applied | `day2/S09_HuggingFace_BERT_GPT_T5.ipynb` | Hugging Face pipelines: BERT (NER on a contract, QA), GPT generation, T5 summarisation, email classification |
| **3** | S10 Vector DB, Fine-tuning & RAG | `day3/S10_VectorDB_FineTuning_RAG.ipynb` | FAISS Flat vs IVF, **DistilBERT fine-tune with Trainer API**, LoRA, end-to-end **RAG** |
| 3 | S11 CNN & GANs | `day3/S11_CNN_GAN_Image_Modelling.ipynb` | Convolution by hand, ANN vs CNN on Fashion-MNIST, filters, transfer learning, a GAN |
| 3 | S12 Graph Neural Networks | `day3/S12_Graph_Neural_Networks_Cora.ipynb` | Message passing by hand, **Cora**: MLP vs GCN vs GAT vs GraphSAGE, fraud-risk propagation |
| 3 | S13–14 Mini-Capstone | `day3/S13_S14_Mini_Capstone.ipynb` | Pick a track (text / image / tabular / search), baseline then deep model, present |

The `data/` folder holds the small course datasets (product reviews, news JSON, FAQ, customer emails, policy handbook).
The larger public datasets (PIMA, IMDB, Fashion-MNIST, 20 Newsgroups, SST-2, Cora) download automatically the first time.

---

## 🚀 Quick start

### 1. Get the code

```bash
git clone https://github.com/arjunuvlad2/ai-architecture-dl-transformers.git
cd ai-architecture-dl-transformers
```

No git? On the GitHub page, click **Code ▸ Download ZIP** and unzip it.

### 2. Create a Python environment (one time, ~5 minutes)

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks the activate script, run this first: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Already on the lab VM? The libraries may already be installed. Skip to step 3 and let the environment-check notebook tell you.

### 3. Open in VS Code

1. Open VS Code ▸ **File ▸ Open Folder…** ▸ choose `ai-architecture-dl-transformers`.
2. Install the extensions **Python** and **Jupyter** (Microsoft) if VS Code asks.
3. Open `setup/00_environment_check.ipynb`.
4. Top-right: **Select Kernel ▸ Python Environments ▸ `.venv`** (or the VM's Python).
5. Click **Run All**. Every line should show ✅. It also pre-downloads all models (~2.5 GB, one time).

### 4. Run a lab

Open the session's notebook and either click **Run All**, or step through with **Shift + Enter**, reading the comments as you go.
Each notebook starts with a table of its parts and the time for each.

**Jupyter in the browser instead of VS Code?**
```bash
pip install notebook
jupyter notebook
```

---

## ⏱ Run times (laptop CPU, after the setup notebook has downloaded everything)

| Notebook | Approx. time |
|---|---|
| S01, S02, S04, S05, S06 | < 2 min each |
| S03 (optimiser comparison + tuner) | ~3 min |
| S07 (IMDB, `QUICK = True`) | ~4–6 min · set `QUICK = False` for full data (~12 min) |
| S08 (two seq2seq models) | ~4 min |
| S09 (7 Hugging Face models) | ~2 min |
| S10 (DistilBERT fine-tune) | ~4–6 min |
| S11 (CNN + transfer + GAN) | ~6 min |
| S12 (GNNs) | ~1 min |

---

## 🛠 Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'X'` | Select the right kernel (step 3.4), or `pip install X` in the activated environment |
| Kernel dies on TensorFlow import (Windows) | Install the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) and restart VS Code |
| `nltk` LookupError | Re-run the first code cell, which downloads the NLTK resources |
| Hugging Face download is slow or blocked | Run `setup/00_environment_check.ipynb` once on a good connection; models are then cached |
| `FileNotFoundError: data/...` | Open the **repository folder** in VS Code (not a single file), so the notebook can find `data/` |
| Out of memory | Close other notebooks (**Restart** their kernels), and keep `QUICK = True` in S07 |

---

## 📚 Pre-work (before Day 1)

* Python, NumPy and Pandas refresher
* Basic ML: regression, classification, train/validation/test split, cross-validation
* Linear algebra: vectors, matrices, dot product
* Calculus: derivatives and the chain rule

---

© Nagarjuna Naidu. Shared for programme participants' learning. Datasets are public datasets or synthetic data made for this course.
