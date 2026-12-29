# T5 Summarizer

Fine-tuned `t5-base` on 10k `abisee/cnn_dailymail` (3.0.0) articles with full-article input (`max_length=2048`).

Model weights: `Marwan602/t5-base-cnndm` on Hugging Face Hub.

## Usage

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model_id = "Marwan602/t5-base-cnndm"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(device).eval()

inputs = tokenizer("summarize: " + article_text, truncation=True, max_length=2048, return_tensors="pt").to(device)
with torch.no_grad():
    out = model.generate(
        **inputs,
        num_beams=4,
        length_penalty=1.5,
        no_repeat_ngram_size=3,
        min_new_tokens=40,
        max_new_tokens=150,
        early_stopping=True,
    )

summary = tokenizer.decode(out[0], skip_special_tokens=True)
```

Keep the `"summarize: "` prefix — the model was trained with it.

## Test Results (500 CNN/DailyMail test articles)

- ROUGE-1: `43.25` | ROUGE-2: `19.94` | ROUGE-L: `30.38` | ROUGE-Lsum: `40.24`
- Avg latency: `726.9 ms/article` (L4 GPU, batch size 8)

## Files

- `t5_summarizer.ipynb` — data cleaning, baselines, LR screen, 10k training, decoding grid, test eval
- `mlflow.db` — local runs (baselines + LR screen)
- `mlflow_t5.db` — Colab L4 runs (10k training, decoding grid, test eval)
