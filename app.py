# app.py
from flask import Flask, render_template, request, redirect
import joblib, re, hashlib, sys, os
from feature_extractor import extract_features, normalize_url
from purpose_detector import simple_purpose_detector

app = Flask(__name__)
MODEL_PATH = "ppb_analyzer_pipeline.joblib"

# Load model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run train_model.py first.")
model = joblib.load(MODEL_PATH)

# Validation regex: accept plain domain, www, http(s)
URL_CANDIDATE = re.compile(r'^(https?:\/\/)?(www\.)?([A-Za-z0-9-]+\.)+[A-Za-z]{2,}(/.*)?$', re.IGNORECASE)

def is_valid_candidate(url):
    return bool(URL_CANDIDATE.match(url.strip()))

def features_to_vector(fdict):
    # must match training order in train_model.py
    return [
        fdict.get('url_length',0),
        fdict.get('host_length',0),
        fdict.get('path_length',0),
        fdict.get('num_dots',0),
        fdict.get('num_slashes',0),
        fdict.get('num_hyphens',0),
        fdict.get('num_digits',0),
        fdict.get('digits_ratio',0.0),
        fdict.get('entropy',0.0),
        fdict.get('suspicious_keyword_count',0),
        fdict.get('dns_resolves',0),
        fdict.get('http_status',0),
        fdict.get('is_redirect',0)
    ]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    raw = request.form.get('url','').strip()
    if raw == "":
        return render_template('result.html', error="Please enter a URL", url=raw)

    if not is_valid_candidate(raw):
        return render_template('result.html', invalid=True, url=raw)

    # normalize (add https if missing)
    url = normalize_url(raw)

    # extract features
    feats = extract_features(url)
    vec = [features_to_vector(feats)]
    try:
        proba = model.predict_proba(vec)[0][1]  # suspicious prob
    except Exception as e:
        print("Prediction error:", e)
        return render_template('result.html', error="Prediction error", url=url)

    label = "Suspicious" if proba > 0.5 else "Safe"
    hash_short = hashlib.sha256(url.encode()).hexdigest()[:10]
    purpose = simple_purpose_detector(feats.get('content_snippet',''))

    # risk tier
    if proba < 0.33:
        risk = "Low Risk"
    elif proba < 0.66:
        risk = "Medium Risk"
    else:
        risk = "High Risk"

    # explainability: show a small dict of important features
    explain = {
        'url_length': feats.get('url_length'),
        'suspicious_keyword_count': feats.get('suspicious_keyword_count'),
        'dns_resolves': feats.get('dns_resolves'),
        'http_status': feats.get('http_status'),
        'contains_ip': feats.get('has_ip'),
        'entropy': round(feats.get('entropy',0),3)
    }

    return render_template('result.html',
                           url=url,
                           hash=hash_short,
                           label=label,
                           probability=f"{proba*100:.2f}",
                           risk_tier=risk,
                           purpose=purpose,
                           explain=explain)

if __name__ == '__main__':
    app.run(debug=True)
