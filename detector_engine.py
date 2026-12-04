"""Motor de extracción léxica y estructural de URLs para detección de Phishing."""

from __future__ import annotations

import math
import re
from typing import Any
from urllib.parse import urlparse

SHORTENERS = re.compile(
    r"(^|\.)(bit\.ly|goo\.gl|tinyurl\.com|ow\.ly|t\.co|is\.gd|buff\.ly|short\.to|tiny\.cc|cutt\.us|rebrand\.ly)$",
    re.I,
)

SUSPICIOUS_SUBSTRINGS = [
    "paypal",
    "webscr",
    "wp-content",
    "wp-admin",
    "wp-includes",
    "checkpoint",
    "cmd=",
    ".php",
    "passwd",
    "password",
    "signin",
    "verific",
    "actualiz",
    "suspend",
    "billing",
    "premio",
    "reclama",
    "desbloqu",
]

SUSPICIOUS_WORD_RE = re.compile(
    r"(?<![a-z0-9])("
    r"login|verify|update|secure|account|confirm|auth|recover|unlock|"
    r"bank|banco|clave|token|wallet|soporte|alerta|pago|bono|factur|cliente"
    r")(?![a-z0-9])",
    re.I,
)

COMPOUND_PUBLIC_SUFFIXES = {
    "com.pe", "edu.pe", "gob.pe", "org.pe", "net.pe", "mil.pe",
    "co.uk", "ac.uk", "gov.uk", "org.uk", "me.uk", "net.uk",
    "ac.jp", "co.jp", "ne.jp", "or.jp", "go.jp",
    "com.br", "org.br", "gov.br", "edu.br",
    "com.mx", "gob.mx", "edu.mx", "org.mx",
    "com.ar", "gob.ar", "edu.ar", "org.ar",
    "com.co", "edu.co", "gov.co", "org.co",
    "com.cl", "gob.cl", "com.ec", "edu.ec",
    "com.au", "edu.au", "gov.au", "net.au",
    "com.es", "gob.es", "edu.es", "org.es",
    "co.kr", "co.in", "com.tr", "com.cn", "co.za", "co.nz",
}

RISKY_TLDS = {
    "xyz",
    "top",
    "site",
    "tk",
    "ml",
    "ga",
    "cf",
    "gq",
    "ru",
    "icu",
    "buzz",
    "click",
    "link",
    "club",
    "work",
    "online",
    "cam",
    "pw",
    "cc",
    "cn",
    "cfd",
    "sbs",
    "shop",
    "rest",
    "monster",
    "quest",
    "cyou",
    "uno",
}

FEATURE_NAMES = [
    "has_ip",
    "have_at",
    "dash_in_domain",
    "dash_count_domain",
    "subdomains",
    "domain_len",
    "digits_host",
    "digit_ratio_host",
    "domain_entropy",
    "https_in_domain",
    "tiny_url",
    "risky_tld",
    "suspicious_tokens",
    "suspicious_in_host",
    "url_depth",
    "redirection",
    "special_chars",
    "long_url_flag",
]

FEATURE_LABELS_ES = {
    "has_ip": "Dirección IP en lugar de dominio",
    "have_at": "Uso de símbolo '@' en URL",
    "dash_in_domain": "Guion '-' en el dominio",
    "dash_count_domain": "Cantidad de guiones en dominio",
    "subdomains": "Subdominios adicionales",
    "domain_len": "Longitud del dominio (caracteres)",
    "digits_host": "Dígitos numéricos en el dominio",
    "digit_ratio_host": "Proporción de dígitos en dominio",
    "domain_entropy": "Entropía de Shannon del dominio",
    "https_in_domain": "Token 'https' camuflado en dominio",
    "tiny_url": "Servicio acortador de URL",
    "risky_tld": "Extensión TLD de alto riesgo",
    "suspicious_tokens": "Palabras clave de ingeniería social",
    "suspicious_in_host": "Términos sensibles dentro del dominio",
    "url_depth": "Profundidad de rutas ('/')",
    "redirection": "Redirección oculta ('//') en ruta",
    "special_chars": "Caracteres especiales en consulta",
    "long_url_flag": "URL extensa (>= 75 caracteres)",
}


def shannon_entropy(text: str) -> float:
    """Calcula la entropía de Shannon de una cadena para detectar dominios aleatorios."""
    if not text:
        return 0.0
    length = len(text)
    probs = [text.count(ch) / length for ch in set(text)]
    return -sum(p * math.log2(p) for p in probs)


def extract_url_features(url: str) -> dict[str, float | int]:
    """Extrae 18 variables léxicas y estructurales de ciberseguridad en < 1 ms."""
    u = url.strip()
    if not u.startswith(("http://", "https://")):
        u = "http://" + u

    parsed = urlparse(u)
    host = parsed.netloc.lower().split(":")[0]
    no_proto = re.sub(r"^https?://", "", u.lower())
    host_no_www = host[4:] if host.startswith("www.") else host
    path_q = (parsed.path or "") + ("?" + parsed.query if parsed.query else "")

    has_ip = 1 if re.match(r"^(\d{1,3}\.){3}\d{1,3}$", host) else 0
    have_at = 1 if "@" in parsed.netloc else 0
    dash_dom = host_no_www.count("-")
    has_dash_dom = 1 if dash_dom > 0 else 0
    dots_host = host_no_www.count(".")
    parts_host = host_no_www.split(".")
    last_two = ".".join(parts_host[-2:]) if len(parts_host) >= 2 else ""
    base_dots = 2 if last_two in COMPOUND_PUBLIC_SUFFIXES else 1
    subdomains = max(0, dots_host - base_dots)
    depth = len([s for s in parsed.path.split("/") if s])
    redir = 1 if u.rfind("//") > 7 else 0
    https_in_dom = 1 if ("https" in host_no_www or "xn--" in host_no_www) else 0
    tiny = 1 if SHORTENERS.search(host_no_www) else 0
    sus_hits = sum(1 for w in SUSPICIOUS_SUBSTRINGS if w in no_proto) + len(set(SUSPICIOUS_WORD_RE.findall(no_proto)))
    sus_in_host = sum(1 for w in SUSPICIOUS_SUBSTRINGS if w in host_no_www) + len(set(SUSPICIOUS_WORD_RE.findall(host_no_www)))
    tld = parts_host[-1] if len(parts_host) > 1 else ""
    risky_tld = 1 if tld in RISKY_TLDS else 0
    digits_host = sum(c.isdigit() for c in host_no_www)
    digit_ratio_host = digits_host / max(1, len(host_no_www))
    special_chars = sum(path_q.count(ch) for ch in ["?", "=", "&", "%", "_", "~", "@", ";"])
    ent_host = shannon_entropy(host_no_www)
    long_url_flag = 1 if len(no_proto) >= 75 else 0

    return {
        "has_ip": has_ip,
        "have_at": have_at,
        "dash_in_domain": has_dash_dom,
        "dash_count_domain": dash_dom,
        "subdomains": subdomains,
        "domain_len": len(host_no_www),
        "digits_host": digits_host,
        "digit_ratio_host": round(digit_ratio_host, 4),
        "domain_entropy": round(ent_host, 4),
        "https_in_domain": https_in_dom,
        "tiny_url": tiny,
        "risky_tld": risky_tld,
        "suspicious_tokens": sus_hits,
        "suspicious_in_host": sus_in_host,
        "url_depth": depth,
        "redirection": redir,
        "special_chars": special_chars,
        "long_url_flag": long_url_flag,
    }


def explain_url_signals(url: str, features: dict[str, Any]) -> list[dict[str, str]]:
    """Genera alertas legibles en español sobre los patrones de riesgo hallados."""
    alerts: list[dict[str, str]] = []
    if features["has_ip"]:
        alerts.append({"level": "danger", "text": "Usa una dirección IP directa en lugar de un nombre de dominio legítimo."})
    if features["have_at"]:
        alerts.append({"level": "danger", "text": "Contiene el símbolo '@' para enmascarar el destino real en el navegador."})
    if features["https_in_domain"]:
        alerts.append({"level": "danger", "text": "Incluye 'https' camuflado o codificación homógrafa Punycode ('xn--') en el dominio."})
    if features["tiny_url"]:
        alerts.append({"level": "warning", "text": "Utiliza un acortador de enlaces que oculta la dirección final real."})
    if features["risky_tld"]:
        alerts.append({"level": "warning", "text": "Emplea una extensión de dominio (TLD) frecuentemente asociada a campañas de phishing."})
    if features["dash_in_domain"]:
        alerts.append({"level": "warning", "text": f"El dominio incluye {features['dash_count_domain']} guion(es) separadores (patrón común de suplantación)."})
    if features["suspicious_tokens"] > 0:
        alerts.append({"level": "warning", "text": f"Se detectaron {features['suspicious_tokens']} palabra(s) sensible(s) de ingeniería social en la URL."})
    if features["redirection"]:
        alerts.append({"level": "danger", "text": "Contiene doble barra '//' adicional en la ruta indicando posible redirección."})
    if not url.strip().lower().startswith("https://") and features["suspicious_tokens"] > 0:
        alerts.append({"level": "danger", "text": "Solicita credenciales o acciones sensibles sin cifrado HTTPS."})

    if not alerts:
        alerts.append({"level": "safe", "text": "No se detectaron patrones léxicos maliciosos ni ofuscación en la estructura de la URL."})
    return alerts
