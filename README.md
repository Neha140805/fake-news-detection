# Verity — News Credibility Research Preview

A Flask research prototype that combines a saved text classifier with source, engagement, and user-reported image-context signals. Its scores are screening cues, not fact checks or probabilities.

## Run locally on Windows

Open PowerShell in this folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. The app uses `model.pkl` and `vectorizer.pkl`; `Train_model.py` is only needed when you want to retrain them from local CSV files in `datasets/`.

Set a persistent session secret before using the app beyond a local demo:

```powershell
$env:FLASK_SECRET_KEY = "replace-with-a-long-random-secret"
$env:FLASK_COOKIE_SECURE = "true"
python app.py
```

Use `FLASK_COOKIE_SECURE=true` only when the app is served over HTTPS. For local HTTP, leave it unset.

## Deploying

The app exports a Flask application as `app:app`. A production host should install `requirements.txt` and run `gunicorn app:app` where Gunicorn is supported. Configure `FLASK_SECRET_KEY` in the host's secret settings.

The current account and analysis store is SQLite (`users.db`). Use persistent storage for SQLite or migrate to a managed database before deploying to a serverless host. Never publish a local `users.db`, `.env`, or raw training data.

## Project files

- `app.py` — Flask routes, authentication, scoring, and SQLite access
- `templates/` and `static/` — web interface
- `model.pkl` and `vectorizer.pkl` — trained model artifacts
- `Train_model.py` — optional model-training script
