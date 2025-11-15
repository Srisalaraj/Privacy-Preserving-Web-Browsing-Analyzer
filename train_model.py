# train_model.py
import joblib
import random
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import pandas as pd
from feature_extractor import extract_features
import numpy as np

def build_synthetic_dataset():
    safe_domains = [
        "https://google.com", "https://facebook.com", "https://github.com", "https://openai.com",
        "https://linkedin.com", "https://amazon.com", "https://nytimes.com"
    ]
    phishing_templates = [
        "http://{d}-secure-login.com/{tok}",
        "http://{d}.verify-account.{tld}/{tok}",
        "http://secure-{d}.{tld}/login",
        "http://{d}.update-account.info/{tok}",
        "http://{num}.{d}.com/login"
    ]
    benign_domains = ["google", "facebook", "github", "openai", "amazon", "linkedin"]
    tlds = ["com", "net", "org", "info", "xyz"]

    data = []
    labels = []

    # safe
    for s in safe_domains:
        data.append(s); labels.append(0)
    # benign variations
    for d in benign_domains:
        data.append(f"https://{d}.com/about"); labels.append(0)
        data.append(f"https://{d}.{random.choice(tlds)}/home"); labels.append(0)
    # phishing synthetic
    for i in range(300):
        tpl = random.choice(phishing_templates)
        d = random.choice(benign_domains)
        t = random.choice(tlds)
        tok = ''.join(random.choices('abcd1234xyz', k=8))
        num = random.randint(1,999)
        data.append(tpl.format(d=d, tld=t, tok=tok, num=num)); labels.append(1)
    # random gibberish (safe)
    for i in range(100):
        data.append("https://example-"+str(i)+".com"); labels.append(0)
    # return
    df = pd.DataFrame({"url": data, "label": labels})
    return df.sample(frac=1, random_state=42).reset_index(drop=True)

def df_to_features(df):
    X = []
    y = df['label'].values
    for u in df['url'].tolist():
        f = extract_features(u)
        # choose numeric features for training
        vec = [
            f['url_length'], f['host_length'], f['path_length'],
            f['num_dots'], f['num_slashes'], f['num_hyphens'],
            f['num_digits'], f['digits_ratio'], f['entropy'],
            f['suspicious_keyword_count'], f['dns_resolves'],
            f['http_status'], f['is_redirect']
        ]
        X.append(vec)
    return np.array(X), y

def train_and_save(path="ppb_analyzer_pipeline.joblib"):
    df = build_synthetic_dataset()
    X, y = df_to_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
    calib = CalibratedClassifierCV(estimator=rf, cv=3)
    calib.fit(X_train, y_train)
    y_pred = calib.predict(X_test)
    y_proba = calib.predict_proba(X_test)[:,1]
    print("Report:\n", classification_report(y_test, y_pred))
    try:
        print("ROC AUC:", roc_auc_score(y_test, y_proba))
    except:
        pass
    joblib.dump(calib, path)
    print("Saved:", path)

if __name__ == "__main__":
    train_and_save()
