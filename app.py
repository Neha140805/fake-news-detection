import json
import os
import pickle
import secrets
import sqlite3
from datetime import datetime
from urllib.parse import urlparse

from flask import Flask, abort, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "users.db")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

SUSPICIOUS_TERMS = [
    "shocking",
    "you won't believe",
    "secret",
    "breaking",
    "miracle",
    "100% true",
    "confirmed by insiders",
    "cover-up",
    "must share",
    "urgent",
    "exclusive leak",
    "viral claim",
    "click here",
    "\u062a\u0646\u0628\u064a\u0647",
    "\u0639\u0627\u062c\u0644",
    "\u0645\u0641\u0627\u062c\u0623\u0629",
]

LOW_TRUST_DOMAINS = {
    "blogspot.com",
    "wordpress.com",
    "t.me",
    "telegram.me",
    "bit.ly",
    "tinyurl.com",
}

VISUAL_SIGNAL_SCORES = {
    "unknown": 0.35,
    "no_image": 0.20,
    "verified_image": 0.12,
    "unclear_image": 0.55,
    "manipulated_image": 0.82,
    "ai_generated": 0.92,
}


app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("FLASK_COOKIE_SECURE", "").lower() in {"1", "true", "yes"},
    MAX_CONTENT_LENGTH=1 * 1024 * 1024,
)


def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def get_csrf_token():
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)
    return session["csrf_token"]


@app.context_processor
def inject_csrf_token():
    return {"csrf_token": get_csrf_token}


@app.before_request
def protect_post_requests():
    if request.method != "POST":
        return None

    submitted_token = request.form.get("csrf_token", "")
    session_token = session.get("csrf_token", "")
    if not submitted_token or not session_token or not secrets.compare_digest(submitted_token, session_token):
        abort(400)


def init_db():
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS user_accounts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            headline TEXT NOT NULL,
            article_text TEXT NOT NULL,
            source_name TEXT,
            source_url TEXT,
            platform TEXT,
            language TEXT,
            visual_signal TEXT,
            likes INTEGER NOT NULL DEFAULT 0,
            shares INTEGER NOT NULL DEFAULT 0,
            comments INTEGER NOT NULL DEFAULT 0,
            verdict TEXT NOT NULL,
            overall_score REAL NOT NULL,
            confidence REAL NOT NULL,
            text_score REAL NOT NULL,
            engagement_score REAL NOT NULL,
            visual_score REAL NOT NULL,
            source_score REAL NOT NULL,
            explanation_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES user_accounts(id)
        )
        """
    )
    connection.commit()
    connection.close()


def load_pickle(path):
    with open(path, "rb") as file_handle:
        return pickle.load(file_handle)


MODEL = load_pickle(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
VECTORIZER = load_pickle(VECTORIZER_PATH) if os.path.exists(VECTORIZER_PATH) else None


def clamp(value, lower=0.0, upper=1.0):
    return max(lower, min(upper, value))


def safe_int(value):
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def combine_text(headline, article_text):
    headline = (headline or "").strip()
    article_text = (article_text or "").strip()
    if headline and article_text:
        return f"{headline}. {article_text}"
    return headline or article_text


def detect_suspicious_terms(text):
    lowered = text.lower()
    return [term for term in SUSPICIOUS_TERMS if term in lowered]


def get_text_model_score(text):
    if not text or MODEL is None or VECTORIZER is None:
        return 0.5

    transformed = VECTORIZER.transform([text])
    if hasattr(MODEL, "predict_proba"):
        probabilities = MODEL.predict_proba(transformed)[0]
        return float(probabilities[1])

    prediction = MODEL.predict(transformed)[0]
    return 0.75 if int(prediction) == 1 else 0.25


def get_stylistic_score(text, matched_terms):
    if not text:
        return 0.0, []

    flags = []
    exclamation_count = text.count("!")
    uppercase_ratio = sum(1 for char in text if char.isupper()) / max(1, sum(1 for char in text if char.isalpha()))
    question_count = text.count("?")

    if matched_terms:
        flags.append(f"Matched sensational language: {', '.join(matched_terms[:4])}")
    if exclamation_count >= 3:
        flags.append(f"Heavy emotional punctuation detected ({exclamation_count} exclamation marks)")
    if uppercase_ratio >= 0.22:
        flags.append("High capital-letter usage suggests urgency or emphasis")
    if question_count >= 3:
        flags.append("Repeated rhetorical questions increase uncertainty")

    score = 0.0
    score += min(0.28, len(matched_terms) * 0.07)
    score += min(0.18, exclamation_count * 0.03)
    score += 0.18 if uppercase_ratio >= 0.22 else 0.0
    score += 0.08 if question_count >= 3 else 0.0
    return clamp(score), flags


def get_source_score(source_name, source_url):
    notes = []
    if not source_name and not source_url:
        return 0.68, ["No source information was provided"]

    score = 0.28

    if source_name:
        notes.append(f"Source provided: {source_name}")
        score -= 0.08
    else:
        notes.append("Publisher name missing")
        score += 0.12

    if source_url:
        parsed = urlparse(source_url)
        domain = (parsed.hostname or "").lower()
        if domain.startswith("www."):
            domain = domain[4:]
        if parsed.scheme.lower() not in {"http", "https"} or not domain:
            notes.append("Source link format looks incomplete")
            score += 0.16
        else:
            notes.append(f"Source link domain: {domain}")
            if any(domain == low_trust or domain.endswith(f".{low_trust}") for low_trust in LOW_TRUST_DOMAINS):
                notes.append("Short-link or self-publishing domain increases risk")
                score += 0.22
            else:
                score -= 0.08
    else:
        notes.append("No article URL supplied")
        score += 0.12

    return clamp(score), notes


def get_visual_score(visual_signal):
    score = VISUAL_SIGNAL_SCORES.get(visual_signal, VISUAL_SIGNAL_SCORES["unknown"])
    labels = {
        "unknown": "Image evidence was not assessed",
        "no_image": "No visual evidence attached to the story",
        "verified_image": "Image appears credible or contextually aligned",
        "unclear_image": "Image context is unclear or incomplete",
        "manipulated_image": "Image may be edited or out of context",
        "ai_generated": "Visual appears AI-generated or synthetic",
    }
    return score, [labels.get(visual_signal, labels["unknown"])]


def get_engagement_score(likes, shares, comments):
    total = likes + shares + comments
    flags = []
    if total == 0:
        return 0.22, ["No engagement signals provided"]

    share_ratio = shares / max(1, likes + comments)
    comment_ratio = comments / max(1, likes + shares)
    virality_score = min(1.0, total / 5000)

    score = 0.18 + (virality_score * 0.22)
    if share_ratio > 1.2:
        flags.append("Shares are high relative to likes and comments")
        score += 0.24
    if comments == 0 and shares > 40:
        flags.append("High sharing with no discussion can indicate blind amplification")
        score += 0.16
    if comment_ratio < 0.08 and shares > likes:
        flags.append("Low discussion depth compared with forwarding activity")
        score += 0.10
    if likes > 0 and comments > likes * 1.5:
        flags.append("Unusually high comment volume may reflect controversy")
        score += 0.10
    if not flags:
        flags.append("Engagement pattern looks comparatively balanced")

    return clamp(score), flags


def derive_verdict(overall_score):
    if overall_score >= 0.67:
        return "Likely Fake", "High misinformation risk"
    if overall_score >= 0.48:
        return "Needs Verification", "Mixed credibility signals"
    return "Likely Real", "Lower misinformation risk"


def build_recommendations(overall_score, source_score, visual_score, engagement_score):
    steps = []
    if source_score >= 0.45:
        steps.append("Verify the publisher by checking whether a reputable outlet has published the same claim.")
    if visual_score >= 0.55:
        steps.append("Run the image through reverse-image search or compare it with older posts for context.")
    if engagement_score >= 0.55:
        steps.append("Treat virality as a warning sign and confirm the claim before resharing it.")
    if overall_score >= 0.48:
        steps.append("Cross-check the story with at least two trusted sources or a fact-checking site.")
    if not steps:
        steps.append("Keep monitoring the story, especially if it is still developing.")
    return steps


def analyze_submission(form_data):
    headline = (form_data.get("headline") or "").strip()
    article_text = (form_data.get("article_text") or "").strip()
    source_name = (form_data.get("source_name") or "").strip()
    source_url = (form_data.get("source_url") or "").strip()
    platform = (form_data.get("platform") or "Web article").strip()
    language = (form_data.get("language") or "English").strip()
    visual_signal = (form_data.get("visual_signal") or "unknown").strip()

    likes = safe_int(form_data.get("likes"))
    shares = safe_int(form_data.get("shares"))
    comments = safe_int(form_data.get("comments"))

    combined = combine_text(headline, article_text)
    text_score = get_text_model_score(combined)
    matched_terms = detect_suspicious_terms(combined)
    stylistic_score, stylistic_flags = get_stylistic_score(combined, matched_terms)
    text_score = clamp((text_score * 0.82) + (stylistic_score * 0.18))

    engagement_score, engagement_flags = get_engagement_score(likes, shares, comments)
    visual_score, visual_flags = get_visual_score(visual_signal)
    source_score, source_flags = get_source_score(source_name, source_url)

    language_penalty = 0.04 if language.lower() == "arabic" else 0.0
    overall_score = clamp(
        (text_score * 0.64)
        + (engagement_score * 0.14)
        + (visual_score * 0.14)
        + (source_score * 0.08)
        + language_penalty
    )
    confidence = round(abs(overall_score - 0.5) * 2, 3)
    verdict, summary = derive_verdict(overall_score)

    signals = stylistic_flags + engagement_flags + visual_flags + source_flags
    if language_penalty:
        signals.append("Arabic support is limited in this prototype, so manual verification remains important")

    recommendations = build_recommendations(overall_score, source_score, visual_score, engagement_score)

    return {
        "headline": headline,
        "article_text": article_text,
        "source_name": source_name,
        "source_url": source_url,
        "platform": platform,
        "language": language,
        "visual_signal": visual_signal,
        "likes": likes,
        "shares": shares,
        "comments": comments,
        "verdict": verdict,
        "summary": summary,
        "overall_score": round(overall_score, 3),
        "confidence": confidence,
        "text_score": round(text_score, 3),
        "engagement_score": round(engagement_score, 3),
        "visual_score": round(visual_score, 3),
        "source_score": round(source_score, 3),
        "signals": signals,
        "recommendations": recommendations,
    }


def save_analysis(user_id, analysis):
    connection = get_db_connection()
    connection.execute(
        """
        INSERT INTO analyses (
            user_id, headline, article_text, source_name, source_url, platform, language,
            visual_signal, likes, shares, comments, verdict, overall_score, confidence,
            text_score, engagement_score, visual_score, source_score, explanation_json, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            analysis["headline"],
            analysis["article_text"],
            analysis["source_name"],
            analysis["source_url"],
            analysis["platform"],
            analysis["language"],
            analysis["visual_signal"],
            analysis["likes"],
            analysis["shares"],
            analysis["comments"],
            analysis["verdict"],
            analysis["overall_score"],
            analysis["confidence"],
            analysis["text_score"],
            analysis["engagement_score"],
            analysis["visual_score"],
            analysis["source_score"],
            json.dumps(
                {
                    "signals": analysis["signals"],
                    "recommendations": analysis["recommendations"],
                    "summary": analysis["summary"],
                }
            ),
            datetime.utcnow().isoformat(timespec="seconds"),
        ),
    )
    connection.commit()
    connection.close()


def fetch_recent_analyses(user_id, limit=5):
    connection = get_db_connection()
    rows = connection.execute(
        """
        SELECT headline, verdict, overall_score, confidence, created_at
        FROM analyses
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()
    connection.close()

    recent = []
    for row in rows:
        timestamp = row["created_at"].replace("T", " ")
        recent.append(
            {
                "headline": row["headline"],
                "verdict": row["verdict"],
                "overall_score": row["overall_score"],
                "confidence": row["confidence"],
                "created_at": timestamp,
            }
        )
    return recent


def get_current_user():
    user_id = session.get("user_id")
    username = session.get("username")
    if not user_id or not username:
        return None
    return {"id": user_id, "username": username}


@app.route("/")
def login_page():
    if get_current_user():
        return redirect(url_for("home"))
    return render_template("login.html")


@app.route("/signup_page")
def signup_page():
    if get_current_user():
        return redirect(url_for("home"))
    return render_template("signup.html")


@app.route("/forgot_page")
def forgot_page():
    if get_current_user():
        return redirect(url_for("home"))
    return render_template("forget.html")


@app.route("/signup", methods=["POST"])
def signup():
    username = (request.form.get("username") or "").strip()
    email = (request.form.get("email") or "").strip().lower()
    password = request.form.get("password") or ""

    if not username or not email or not password:
        flash("Please complete every field.", "error")
        return redirect(url_for("signup_page"))

    if len(username) > 32 or len(email) > 254:
        flash("Please use a username under 33 characters and a valid email address.", "error")
        return redirect(url_for("signup_page"))

    if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
        flash("Enter a valid email address.", "error")
        return redirect(url_for("signup_page"))

    if len(password) < 8 or len(password) > 128:
        flash("Your password must be between 8 and 128 characters.", "error")
        return redirect(url_for("signup_page"))

    connection = get_db_connection()
    existing_user = connection.execute(
        "SELECT id FROM user_accounts WHERE username = ? OR email = ?",
        (username, email),
    ).fetchone()

    if existing_user:
        connection.close()
        flash("That username or email is already registered.", "error")
        return redirect(url_for("signup_page"))

    connection.execute(
        """
        INSERT INTO user_accounts (username, email, password_hash, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (
            username,
            email,
            generate_password_hash(password),
            datetime.utcnow().isoformat(timespec="seconds"),
        ),
    )
    connection.commit()
    connection.close()

    flash("Account created successfully. Please log in.", "success")
    return redirect(url_for("login_page"))


@app.route("/login", methods=["POST"])
def login():
    username = (request.form.get("username") or "").strip()
    password = request.form.get("password") or ""

    connection = get_db_connection()
    user = connection.execute(
        "SELECT id, username, password_hash FROM user_accounts WHERE username = ?",
        (username,),
    ).fetchone()
    connection.close()

    if user and check_password_hash(user["password_hash"], password):
        session.clear()
        session["user_id"] = user["id"]
        session["username"] = user["username"]
        flash("You are now signed in.", "success")
        return redirect(url_for("home"))

    flash("Invalid username or password.", "error")
    return redirect(url_for("login_page"))


@app.route("/forgot", methods=["POST"])
def forgot():
    flash("Password recovery is not configured. Please contact the application administrator.", "error")
    return redirect(url_for("login_page"))


@app.route("/home")
def home():
    user = get_current_user()
    if not user:
        return redirect(url_for("login_page"))

    return render_template(
        "index.html",
        username=user["username"],
        form_data={},
        analysis=None,
        recent_analyses=fetch_recent_analyses(user["id"]),
        model_ready=MODEL is not None and VECTORIZER is not None,
    )


@app.route("/predict", methods=["POST"])
def predict():
    user = get_current_user()
    if not user:
        return redirect(url_for("login_page"))

    headline = (request.form.get("headline") or "").strip()
    article_text = (request.form.get("article_text") or "").strip()
    form_data = request.form.to_dict()

    if not headline or not article_text:
        flash("Please provide both a headline and article text for analysis.", "error")
        return render_template(
            "index.html",
            username=user["username"],
            form_data=form_data,
            analysis=None,
            recent_analyses=fetch_recent_analyses(user["id"]),
            model_ready=MODEL is not None and VECTORIZER is not None,
        )

    analysis = analyze_submission(form_data)
    save_analysis(user["id"], analysis)

    return render_template(
        "index.html",
        username=user["username"],
        form_data=form_data,
        analysis=analysis,
        recent_analyses=fetch_recent_analyses(user["id"]),
        model_ready=MODEL is not None and VECTORIZER is not None,
    )


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login_page"))


init_db()


if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "").lower() in {"1", "true", "yes"}
    app.run(debug=debug_enabled)
