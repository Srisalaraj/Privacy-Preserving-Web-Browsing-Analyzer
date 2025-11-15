# purpose_detector.py
import re

def simple_purpose_detector(text_snippet: str) -> str:
    """
    Very lightweight heuristic purpose detector.
    Replace with ML model for better accuracy.
    """
    if not text_snippet:
        return "Unknown"
    s = text_snippet.lower()
    if any(k in s for k in ['facebook', 'twitter', 'instagram', 'social', 'feed']):
        return "Social"
    if any(k in s for k in ['cart', 'checkout', 'buy', 'product', 'shop', 'order']):
        return "E-commerce"
    if any(k in s for k in ['bank', 'account', 'login', 'online banking']):
        return "Banking/Login"
    if any(k in s for k in ['news', 'article', 'headline', 'report']):
        return "News/Media"
    return "General Website"
