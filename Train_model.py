import pandas as pd
import pickle
import os
import glob

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


DATASET_DIR = "datasets"


def _read_csv_safe(path):
    try:
        return pd.read_csv(path, engine="python", on_bad_lines="skip")
    except Exception:
        return None


def _normalize_label_series(series):
    if series is None:
        return None
    if pd.api.types.is_numeric_dtype(series):
        return series.astype("Int64")

    label_map = {
        "true": 0,
        "mostly-true": 0,
        "half-true": 1,
        "barely-true": 1,
        "false": 1,
        "pants-fire": 1,
        "real": 0,
        "fake": 1,
    }
    normalized = series.astype(str).str.strip().str.lower().map(label_map)
    return normalized.astype("Int64")


def _extract_text(df):
    if "text" in df.columns:
        text = df["text"].astype(str)
    elif "content" in df.columns:
        text = df["content"].astype(str)
    elif "article" in df.columns:
        text = df["article"].astype(str)
    elif "statement" in df.columns:
        text = df["statement"].astype(str)
    else:
        return None

    if "title" in df.columns:
        title = df["title"].fillna("").astype(str)
        text = (title + ". " + text).str.strip()

    return text


def _load_labeled_csv(path):
    df = _read_csv_safe(path)
    if df is None:
        return None

    text = _extract_text(df)
    if text is None:
        return None

    label_col = None
    for candidate in ["label", "labels", "target", "class"]:
        if candidate in df.columns:
            label_col = candidate
            break

    if label_col is None:
        return None

    labels = _normalize_label_series(df[label_col])
    if labels is None:
        return None

    out = pd.DataFrame({"text": text, "label": labels})
    out = out.dropna()
    return out


def _load_fake_true_pair(fake_path, true_path):
    fake_df = _read_csv_safe(fake_path)
    true_df = _read_csv_safe(true_path)
    if fake_df is None or true_df is None:
        return None

    fake_text = _extract_text(fake_df)
    true_text = _extract_text(true_df)
    if fake_text is None or true_text is None:
        return None

    fake = pd.DataFrame({"text": fake_text, "label": 1})
    true = pd.DataFrame({"text": true_text, "label": 0})
    return pd.concat([fake, true], ignore_index=True)


def load_all_datasets():
    datasets = []

    # ISOT-style pair (Fake/True)
    fake_candidates = [
        os.path.join(DATASET_DIR, "Fake.csv"),
        os.path.join(DATASET_DIR, "fake.csv"),
    ]
    true_candidates = [
        os.path.join(DATASET_DIR, "True.csv"),
        os.path.join(DATASET_DIR, "true.csv"),
    ]

    fake_path = next((p for p in fake_candidates if os.path.exists(p)), None)
    true_path = next((p for p in true_candidates if os.path.exists(p)), None)
    if fake_path and true_path:
        pair = _load_fake_true_pair(fake_path, true_path)
        if pair is not None:
            datasets.append(pair)

    # Any additional labeled CSVs in datasets/
    for path in glob.glob(os.path.join(DATASET_DIR, "*.csv")):
        if path in {fake_path, true_path}:
            continue
        labeled = _load_labeled_csv(path)
        if labeled is not None and not labeled.empty:
            datasets.append(labeled)

    if not datasets:
        raise RuntimeError("No usable datasets found in the datasets folder.")

    data = pd.concat(datasets, ignore_index=True).dropna()
    data = data.dropna(subset=["text", "label"])
    return data


data = load_all_datasets()
X = data["text"]
y = data["label"].astype(int)
print(f"Loaded {len(data)} rows from datasets folder.")

# -------------------------
# TEXT VECTORIZATION
# -------------------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7
)

X_vector = vectorizer.fit_transform(X)

# -------------------------
# TRAIN TEST SPLIT
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_vector,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------
# TRAIN MODEL
# -------------------------

model = LogisticRegression()

model.fit(X_train, y_train)

# -------------------------
# SAVE MODEL
# -------------------------

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained successfully")
