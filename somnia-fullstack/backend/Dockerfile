FROM python:3.11-slim

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends build-essential git && rm -rf /var/lib/apt/lists/*

COPY somnia-fullstack/backend/requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir -r /workspace/requirements.txt
RUN python -c "import nltk; nltk.download('punkt_tab', quiet=True)"

COPY agents /workspace/agents
COPY BERT_Classifier /workspace/BERT_Classifier
COPY T5_Summarizer /workspace/T5_Summarizer
COPY Gemma_Propaganda_Detector /workspace/Gemma_Propaganda_Detector
COPY somnia-fullstack/backend /workspace/somnia-fullstack/backend

WORKDIR /workspace/somnia-fullstack/backend
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
