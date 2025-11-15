# feature_extractor.py
import re
import socket
import math
import requests
from urllib.parse import urlparse
from collections import Counter

# be mindful: network requests are used but have short timeouts

def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [float(s.count(c)) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)

def normalize_url(url: str) -> str:
    url = url.strip()
    if not url.startswith(('http://', 'https://')):
        url = 'https://' + url
    return url

def extract_basic_lexical(url: str) -> dict:
    u = url
    parsed = urlparse(u)
    host = parsed.netloc
    path = parsed.path or ""
    query = parsed.query or ""
    full = u

    features = {}
    features['url_length'] = len(full)
    features['host_length'] = len(host)
    features['path_length'] = len(path)
    features['num_dots'] = full.count('.')
    features['num_slashes'] = full.count('/')
    features['num_hyphens'] = full.count('-')
    features['num_underscores'] = full.count('_')
    features['num_digits'] = sum(ch.isdigit() for ch in full)
    features['digits_ratio'] = features['num_digits'] / features['url_length'] if features['url_length'] else 0
    features['entropy'] = shannon_entropy(full)
    features['has_at_symbol'] = int('@' in full)
    features['has_ip'] = 1 if re.search(r'\d+\.\d+\.\d+\.\d+', host) else 0
    features['suspicious_keyword_count'] = sum(1 for k in
        ['login', 'secure', 'update', 'account', 'verify', 'bank', 'confirm', 'signin', 'auth', 'payment', 'free'] if k in full.lower())
    return features

def dns_resolves(host: str, timeout=2) -> int:
    try:
        socket.setdefaulttimeout(timeout)
        socket.gethostbyname(host)
        return 1
    except Exception:
        return 0

def http_probe(url: str, timeout=3) -> dict:
    out = {'http_status': 0, 'is_redirect': 0, 'content_snippet': ''}
    try:
        r = requests.head(url, allow_redirects=True, timeout=timeout, headers={"User-Agent":"Mozilla/5.0"})
        out['http_status'] = r.status_code
        out['is_redirect'] = int(300 <= r.status_code < 400)
        # try GET snippet for purpose detection (small)
        try:
            r2 = requests.get(url, timeout=timeout, allow_redirects=True, headers={"User-Agent":"Mozilla/5.0"})
            txt = r2.text[:2000]  # limit size
            out['content_snippet'] = re.sub(r'\s+', ' ', txt)
        except Exception:
            out['content_snippet'] = ''
    except Exception:
        pass
    return out

def extract_features(url: str) -> dict:
    """
    Returns a flat dict with numeric and small text fields for prediction/explainability.
    """
    url = normalize_url(url)
    parsed = urlparse(url)
    host = parsed.netloc

    feats = extract_basic_lexical(url)
    feats['host'] = host

    # DNS
    feats['dns_resolves'] = dns_resolves(host)

    # HTTP probe (safe, short timeout)
    probe = http_probe(url)
    feats.update(probe)

    return feats
