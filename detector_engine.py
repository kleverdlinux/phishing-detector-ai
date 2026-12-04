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

SUSPICIOUS_WORDS = [
    "login",
    "signin",
    "verify",
    "update",
    "secure",
    "account",
    "bank",
    "paypal",
    "confirm",
    "password",
    "passwd",
    "clave",
    "premio",
    "suspend",
    "wp-content",
    "wp-admin",
    "wp-includes",
    "checkpoint",
    "billing",
    "webscr",
    ".php",
    "cmd=",
    "auth",
    "recover",
    "unlock",
]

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
    have_at = 1 if "@" in u else 0
    dash_dom = host_no_www.count("-")
    has_dash_dom = 1 if dash_dom > 0 else 0
    dots_host = host_no_www.count(".")
    subdomains = max(0, dots_host - 1)
    depth = len([s for s in parsed.path.split("/") if s])
    redir = 1 if u.rfind("//") > 7 else 0
    https_in_dom = 1 if "https" in host_no_www else 0
    tiny = 1 if SHORTENERS.search(host_no_www) else 0
    sus_hits = sum(1 for w in SUSPICIOUS_WORDS if w in no_proto)
    sus_in_host = sum(1 for w in SUSPICIOUS_WORDS if w in host_no_www)
    tld = host_no_www.split(".")[-1] if "." in host_no_www else ""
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
        alerts.append({"level": "danger", "text": "Incluye la palabra 'https' dentro del dominio para engañar visualmente al usuario."})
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
