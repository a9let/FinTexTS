"""Explicit cohort override; legacy entry points retain their ten-stock defaults."""
import hashlib
import json
import os
from pathlib import Path


def configured(default):
    path = os.environ.get('FINTEXTS_COHORT_FILE')
    if not path:
        return tuple(default)
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    names = value['tickers']
    if not names or names!=sorted(set(names)) or any(not isinstance(s,str) or not s or '/' in s or '\\' in s for s in names):
        raise ValueError('Cohort must contain sorted unique ticker names')
    return tuple(names)


def binding():
    path = os.environ.get('FINTEXTS_COHORT_FILE')
    if not path:
        return None
    return dict(tickers=list(configured(())),cohort_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
