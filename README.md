# Twitter Sentiment Analysis — From Scratch to BERT

A complete NLP pipeline built from scratch to classify tweet sentiment (positive/negative). Covers the full journey from manual tokenization and LSTM to fine-tuned BERT — built without copying tutorials, including real debugging and iteration.

---

## Final Results

| Model | Test Accuracy | Notes |
|---|---|---|
| LSTM + Random Embeddings | 79.50% | Baseline — built from scratch |
| LSTM + GloVe frozen | 77.96% | Overfit — too many epochs |
| LSTM + GloVe fine-tuned | 79.52% | Recovered with dropout + early stopping |
| BERT (50k sample) | **83.51%** | Best result — epoch 2 sweet spot |

---

## Dataset

- **Source**: [Sentiment140](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis) — 1.6 million tweets
- **Labels**: 0 = Negative, 1 = Positive (originally 0 and 4)
- **LSTM sample**: 200,000 tweets
- **BERT sample**: 50,000 tweets (BERT is compute-heavy)
- **Split**: 80% train / 20% test (stratified)

---

## Project Structure

```
twitter-sentiment-analysis/
│
├── README.md
├── requirements.txt
├── lstm/
│   └── sentiment_lstm.ipynb       ← LSTM + GloVe pipeline
├── bert/
│   └── sentiment_bert.ipynb       ← BERT fine-tuning (run on Colab)
└── assets/
    └── results.png                ← accuracy comparison chart
```

---

## Part 1 — LSTM Pipeline

### Architecture
```
Tweet text
    ↓ clean_text()
    ↓ vocabulary() — top 10,000 words
    ↓ encode() — fixed length sequences (max_len=50)
    ↓ GloVe embeddings (100d, frozen)
    ↓ LSTM (2 layers, hidden=128)
    ↓ Mean pooling over all timesteps
    ↓ Dropout (0.5)
    ↓ Linear(128 → 1)
    ↓ BCEWithLogitsLoss
```

### Key Design Decisions

**Mean pooling instead of last hidden state:**
```python
output, (hidden, _) = self.lstm(x)
out = output.mean(dim=1)  # not hidden[-1]
```
Taking only the last hidden state caused model collapse — all outputs were identical. Mean pooling fixed this.

**GloVe embeddings frozen:**
```python
self.embedding.weight.requires_grad = False
```
Fine-tuning GloVe on 160k tweets overwrote knowledge learned from 6 billion words, causing overfitting. Freezing preserved pretrained knowledge.

**Early stopping:**
```python
patience = 2
# saves best model, stops if accuracy doesn't improve for 2 epochs
```

### GloVe Setup
Download `glove.6B.zip` from [https://nlp.stanford.edu/projects/glove/](https://nlp.stanford.edu/projects/glove/) and extract `glove.6B.100d.txt` to the lstm folder.

---

## Part 2 — BERT Pipeline

### Architecture
```
Tweet text
    ↓ BertTokenizer (handles everything automatically)
    ↓ BertModel — pretrained on 3.3 billion words
    ↓ [CLS] token (last_hidden_state[:, 0, :])
    ↓ Dropout (0.3)
    ↓ Linear(768 → 1)
    ↓ BCEWithLogitsLoss
```

### Key Design Decisions

**AdamW with linear schedule + warmup:**
```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=total_steps // 10,
    num_training_steps=total_steps
)
```
Standard Adam caused loss to get stuck. AdamW with warmup scheduler enabled stable fine-tuning.

**[CLS] token for classification:**
```python
cls_token = output.last_hidden_state[:, 0, :]
```
BERT is trained so the [CLS] token accumulates a full sentence summary by the final layer — ideal for classification.

**Best epoch = epoch 2:**
```
Epoch 1 → 82.84%
Epoch 2 → 83.28%  ← peak
Epoch 3 → 82.97%  ← overfitting starts
Epoch 4 → 82.96%  ← overfitting confirmed
```
BERT converges fast on 50k samples — more epochs hurt generalization.

### Running BERT
BERT requires a GPU. Run `sentiment_bert.ipynb` on Google Colab:
1. Go to [colab.research.google.com](https://colab.research.google.com)
2. `Runtime → Change runtime type → T4 GPU → Save`
3. Mount Google Drive and upload your dataset
4. Run all cells in order

---

## Challenges & Solutions

### 1. LSTM Model Collapse
**Problem:** Every output was identical regardless of input.
```
Outputs: tensor([-0.0603, -0.0603, -0.0603, -0.0603, -0.0603])
```
**Cause:** Using `hidden[-1]` from a poorly initialized LSTM collapses to the same value for every input.

**Fix:** Switched to mean pooling over all timesteps:
```python
out = output.mean(dim=1)  # instead of hidden[-1]
```

---

### 2. GloVe Overfitting
**Problem:** Adding GloVe dropped accuracy from 79.5% → 77.96%.

**Cause:** Fine-tuning embeddings on limited Twitter data overwrote pretrained knowledge from 6 billion words.

**Fix:**
- Froze embedding weights (`requires_grad = False`)
- Increased dropout 0.3 → 0.5
- Added early stopping with patience=2

---

### 3. BERT Loss Stuck at Same Value Each Epoch
**Problem:** Loss showed identical value across all epochs (`0.0863`).

**Diagnosis:** Batch-level check revealed model WAS learning within epoch 1:
```
First 5 batches avg:  0.7314
Last 5 batches avg:   0.5462
```
Early stopping triggered before accuracy could improve across epochs.

**Fix:** Removed early stopping for initial run — let all epochs complete to find accuracy peak at epoch 2.

---

### 4. Colab GPU Not Detected
**Problem:** `torch.cuda.is_available()` returned `False` despite selecting T4 GPU.

**Cause:** Multiple active Colab sessions consuming free GPU quota.

**Fix:**
```
Runtime → Manage sessions → Terminate all other sessions
Runtime → Disconnect and delete runtime → Reconnect with T4 GPU
```

---

### 5. Stale Jupyter Kernel State
**Problem:** `NameError: name 'vocab' is not defined` and model running without GloVe despite correct code.

**Cause:** Cells run out of order — old class definitions loaded in memory.

**Fix:** Always use `Kernel → Restart & Run All` for clean execution.

---

## Setup & Usage

### LSTM (Local Machine)

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Download GloVe:**
```
https://nlp.stanford.edu/projects/glove/
→ glove.6B.zip → extract glove.6B.100d.txt → place in lstm/
```

**Download dataset:**
```
https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis
→ training.1600000.processed.noemoticon.csv → place in lstm/
```

**Run:**
```
Open lstm/sentiment_lstm.ipynb
Kernel → Restart & Run All
```

---

### BERT (Google Colab)

```python
# Step 1 — set GPU before anything else
# Runtime → Change runtime type → T4 GPU → Save

# Step 2 — mount drive
from google.colab import drive
drive.mount('/content/drive')

# Step 3 — install transformers
!pip install transformers -q

# Step 4 — run all remaining cells in order
```

---

## Requirements

```
pandas
numpy
torch
scikit-learn
transformers
```

---

## Try It Yourself

### LSTM Prediction
```python
def predict_lstm(text, model, vocab):
    cleaned = clean_text(text)
    encoded = encode(cleaned, vocab)
    x = torch.tensor([encoded], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        output = torch.sigmoid(model(x))
    score = output.item()
    sentiment = "Positive" if score > 0.5 else "Negative"
    confidence = score if score > 0.5 else 1 - score
    return f"{sentiment} ({confidence:.0%} confidence)"

print(predict_lstm("I love this so much!", model, vocab))
# → Positive (82% confidence)

print(predict_lstm("This is absolutely terrible", model, vocab))
# → Negative (79% confidence)
```

### BERT Prediction
```python
def predict_bert(text, model, tokenizer, device):
    model.eval()
    cleaned = clean_text(text)
    encoded = tokenizer(
        cleaned,
        max_length=64,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)
    with torch.no_grad():
        output = torch.sigmoid(model(input_ids, attention_mask))
    score = output.item()
    sentiment = "Positive" if score > 0.5 else "Negative"
    confidence = score if score > 0.5 else 1 - score
    return f"{sentiment} ({confidence:.0%} confidence)"

print(predict_bert("I love this so much!", model, tokenizer, device))
# → Positive (89% confidence)

print(predict_bert("The fabric quality is amazing", model, tokenizer, device))
# → Positive (91% confidence)
```

---

## LSTM vs BERT Comparison

| | LSTM | BERT |
|---|---|---|
| Tokenization | Manual (`split()` + vocab) | `BertTokenizer` (automatic) |
| Embeddings | GloVe 100d (static) | Built-in 768d (contextual) |
| Reads text | Left to right | Both directions simultaneously |
| Pretrained on | Nothing / GloVe | 3.3 billion words |
| Training sample | 200,000 tweets | 50,000 tweets |
| Epochs to converge | 5+ | 2 |
| Hardware needed | CPU fine | GPU required |
| Model size | ~5 MB | ~440 MB |
| Best accuracy | 79.52% | 83.51% |

---

## What I Learned

- **Debugging model collapse** — detecting collapsed LSTM outputs using batch-level diagnostics and fixing with mean pooling
- **Transfer learning** — GloVe and BERT both use pretrained knowledge; understanding when to freeze vs fine-tune weights
- **Overfitting detection** — identifying the gap between training loss and test accuracy across epochs
- **BERT fine-tuning** — AdamW optimizer, warmup scheduler, [CLS] token classification, GPU requirements
- **Practical debugging** — stale kernel state, GPU session conflicts, learning rate sensitivity
- **Full NLP pipeline** — every step from raw noisy Twitter data to a working classifier, built without high-level abstractions

---

## Next Steps

- [ ] Train BERT on 100k tweets for higher accuracy
- [ ] Build a web demo with Gradio or Streamlit
- [ ] Apply to fashion/garment domain tweet sentiment
- [ ] Try DistilBERT for faster inference with similar accuracy

---

## Author

**S. Nataraj** — AI Engineer | Deep Learning & Gen AI
Tirupur, Tamil Nadu, India
📧 connectnataraj@outlook.com
🔗 [GitHub](https://github.com/connectnataraj-boop) · [LinkedIn](https://www.linkedin.com/in/nataraj-sb-b5a84a3b7/)

Built as part of a self-directed ML learning journey — career transition from 10 years in the garment industry to ML engineering.

Every problem encountered in this project (model collapse, overfitting, GPU setup, stale kernels, BERT training instability) was diagnosed and fixed through systematic testing — not copied from tutorials.
