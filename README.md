# SocialPulse — Full-Stack Sentiment Analysis Dashboard

A three-class sentiment classifier and interactive dashboard built with Python, scikit-learn, FastAPI and vanilla HTML/CSS/JavaScript. No external frontend libraries or paid APIs are required.  Full-stack machine learning application that classifies social media text as positive, negative, or neutral and presents predictions through an interactive web dashboard.

## Quick start (Windows PowerShell)

Open a terminal in the repository root (the folder containing this README). Python 3.11 or 3.12 recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ml.train
python -m uvicorn app.main:app --reload
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` for each command, without activating. On macOS/Linux create the environment using `python3 -m venv .venv` and activate using `source .venv/bin/activate`.

Open http://127.0.0.1:8000 in a browser. Click Load example, then Analyse posts. Keyword search (try `update`) searches a local CSV. The initial dataset is **60 synthetic demonstration posts**, not real tweets; its metrics are not evidence of real-world performance.

## Train on real social media data

Stop the server with Ctrl+C, then run:

```bash
python -m ml.download_dataset
python -m ml.train --data data/tweeteval.csv
python -m uvicorn app.main:app --reload
```

The downloader requires internet access and retrieves TweetEval's sentiment train/validation/test text and label files from https://github.com/cardiffnlp/tweeteval. Training uses the official train + validation sets and evaluates on the official test set after removing exact cleaned duplicates and conflicting labels. The validation set is not used for hyperparameter selection in this implementation. The dataset search automatically uses the downloaded CSV when present; restart the API after training. Review the upstream data terms before redistributing tweets. Do not commit downloaded data or trained models (ignored by default).

Alternatively, provide a UTF-8 CSV with columns `text,sentiment` where sentiment is positive, neutral or negative. Run `python -m ml.train --data path/to/file.csv`. Without a split column, a stratified 75/25 train/test split is used. Set the `SEARCH_DATA` environment variable to the CSV path if you want to search it. Optional split column values: train, val, test. At least five unique examples per label are required; use a much larger dataset for useful results.

## Architecture

Browser → FastAPI endpoints → text preprocessing → word and character TF-IDF → multinomial logistic regression → labels and estimated probabilities → dashboard.

Text preprocessing replaces URLs and usernames, preserves hashtag words and negation, and normalizes whitespace. Feature extraction is fitted on training data only. Evaluation includes accuracy, macro/per-class precision, recall, F1, confusion matrix and majority-class baseline, written to `models/metrics.json`. The model artifact is saved in `models/sentiment.joblib` (load only trusted artifacts).

## API

Interactive API docs: http://127.0.0.1:8000/docs

| Method | Path | Input |
|---|---|---|
| GET | /api/health | Model availability |
| POST | /api/predict | `{"text":"I love this"}` |
| POST | /api/batch | `{"texts":["Great!","Terrible!"]}` |
| GET | /api/search?q=update | Keyword in saved dataset |
| GET | /api/metrics | Held-out evaluation |

Batch size up to 200; each post up to 5000 characters. Predictions are model estimates, not calibrated guarantees. Sarcasm, slang, ambiguous context, demographic bias and distribution shift can reduce reliability. No live social media API, authentication, or production rate limiting is included. This is a local portfolio demo, not a production service.

## Tests and GitHub

```bash
python -m pytest -q
```

GitHub Actions runs tests on pushes and pull requests. Create an empty GitHub repository, then from this folder:

```bash
git init
git add .
git commit -m "Build full-stack sentiment analysis dashboard"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/socialpulse.git
git push -u origin main
```

## Repository layout

- `app/main.py`: FastAPI routes, validation and inference
- `app/static/`: responsive dashboard (HTML, CSS, JavaScript)
- `ml/text.py`: preprocessing
- `ml/train.py`: training and evaluation
- `ml/download_dataset.py`: TweetEval downloader
- `data/demo.csv`: synthetic offline demo
- `models/`: generated model and evaluation metrics
- `tests/`: automated backend and training smoke tests
- `.github/workflows/ci.yml`: CI workflow

## Dataset attribution

Barbieri, Camacho-Collados, Espinosa-Anke, and Neves (2020), *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification*. See the upstream repository for citation and data terms. The included demonstration posts are synthetic and are not part of TweetEval.
