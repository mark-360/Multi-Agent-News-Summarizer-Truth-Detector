# SOMNIA — Fast News & Truth Check

Full-stack web application (`backend/` + `frontend/`) designed to drop cleanly alongside `agents/`, `BERT_Classifier/`, `Gemma_Propaganda_Detector/`, and `Gemma_Propaganda_Judge/` without modifying any existing directories.

## Quick Start (Local Mode with `USE_FAKE_MODELS=true`)

### 1. Start MongoDB
```bash
docker compose up -d
```

### 2. Run the FastAPI Backend
```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```
The API runs on `http://localhost:8000` (health check: `GET /api/health`).
- Optional: set `NEWSFLASH_API_KEY` in `backend/.env` for the 1,000 req/day free tier (`npx newsflash login`). Without a key, `/api/highlights` and `/api/sources` still work without rate limits, and `/api/feed?q=fed` caches results in MongoDB with automatic fallback to `seed_data.py` if offline or rate-limited.

### 3. Add Remaining Visual Assets (if not already placed)
Place all 10 image assets in `frontend/public/assets/`:
- `hero-globe-banner.jpg` (included)
- `about-globe-book.png` (included)
- `fishing-map.jpg` (included)
- `fishing-player-sprites.png`
- `fishing-props-sprites.png`
- `cat-world-politics.jpg`
- `cat-tradfi-business.jpg`
- `cat-energy-science.jpg`
- `cat-press-briefing.jpg`
- `sources-newsroom.jpg`

### 4. Run the React Frontend (Node 20.19+ / 22.12+)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies all `/api/*` requests to `http://localhost:8000`.

## Swapping in the Real Trained Models Later

1. Set `USE_FAKE_MODELS=false` in `backend/.env`.
2. Implement `_run_real_models(...)` in `backend/app/services/analyzer.py` returning the exact same dictionary shape as `fake_models.py`:
   - `nutshell: str`, `essential_points: list[str]`
   - `truth_score: int` (0–100), `is_propaganda: bool`, `flagged_excerpts: list[{quote, phrase, technique}]`
   - `claims: list[{claim, status, evidence_label, evidence_url}]`
3. No routes, MongoDB collections, or React components need to change.
