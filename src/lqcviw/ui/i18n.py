"""Textos da interface. O português é a chave; outros idiomas entram como data/i18n/<código>.json."""
import json
from importlib.resources import files

_CATALOG = {}


def set_language(code):
    _CATALOG.clear()
    if code and code != "pt_BR":
        f = files("lqcviw") / "data" / "i18n" / f"{code}.json"
        if f.is_file():
            _CATALOG.update(json.loads(f.read_text(encoding="utf-8")))


def t(text, *args):
    s = _CATALOG.get(text, text)
    return s.format(*args) if args else s
