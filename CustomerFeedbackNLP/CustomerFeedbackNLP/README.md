# Customer Feedback NLP

A lightweight web app that analyzes customer feedback text and returns:

- Preprocessed / cleaned text
- Sentiment analysis (VADER)
- Keyword extraction (term frequency)
- Topic modeling (LDA)
- Aspect-based opinion mining (Quality, Delivery, Price, Service)
- Business insight summary + recommended actions
- A sentiment visualization (PNG returned as base64)

The app uses a **Flask backend API** and a **plain HTML/CSS/JavaScript** frontend.

## Tech Stack

- Python
- Flask (API)
- NLTK (tokenization, lemmatization, stopwords, VADER)
- scikit-learn (CountVectorizer, LDA)
- Pandas
- Matplotlib

## Project Structure

- `app.py` - Flask backend API and NLP pipeline
- `requirements.txt` - Python dependencies
- `static/`
  - `index.html` - frontend UI
  - `style.css` - styling
  - `script.js` - calls the backend API using `fetch()`
- `templates/` - legacy (not used by the current frontend)

## Setup

### 1) Create and activate a virtual environment

macOS / zsh:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
python -m pip install -r requirements.txt
```

Notes:
- On first run, NLTK resources are downloaded automatically by `app.py`.

## Run the Project

### Start the backend server

Default port is **5001**.

```bash
python app.py
```

Open the website:

- http://127.0.0.1:5001/

### Change the port (optional)

```bash
PORT=8000 python app.py
```

Then open:

- http://127.0.0.1:8000/

## API

### `POST /api/analyze`

Request body:

```json
{
  "feedback": "Delivery was late, but product quality is excellent. Support was polite."
}
```

Response (high level):

```json
{
  "input": "...",
  "cleaned_text": "...",
  "sentiment": {
    "label": "Positive | Neutral | Negative",
    "scores": {"neg": 0.0, "neu": 0.0, "pos": 0.0, "compound": 0.0}
  },
  "keywords": [{"keyword": "quality", "count": 1}],
  "topics": [{"topic": 1, "top_words": ["..."]}],
  "aspects": {"Quality": {"mentioned": true, "sentiment": "Positive", "evidence": ["..."]}},
  "business_insights": {
    "summary": "...",
    "strengths": ["..."],
    "issues": ["..."],
    "recommended_actions": ["..."]
  },
  "sentiment_plot_base64": "..."
}
```

Example `curl`:

```bash
curl -X POST http://127.0.0.1:5001/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{"feedback":"Delivery was late, but product quality is excellent"}'
```

## Notes

- This is a **development server** (Flask debug mode). For deployment, run behind a production WSGI server (e.g. gunicorn) and disable debug.
- Topic modeling works best with longer text; very short inputs may produce no topics.
