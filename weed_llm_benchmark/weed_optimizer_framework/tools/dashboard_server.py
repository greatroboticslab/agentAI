"""
v3.0.30 — Live dashboard FastAPI server (Cloudflare Tunnel friendly).

Hosts the autonomous-weed-detection dashboard from the cluster, serving:
  - GET /                       → smart index (auto-redirects to /dashboard/)
  - GET /dashboard/{page}       → static HTML pages
  - GET /api/state              → JSON of current registry state (cached 60s)
  - GET /api/sample/{slug}/{file} → on-demand bbox-rendered thumbnail
  - GET /api/img/{slug}/{file}  → original full-resolution image
  - GET /healthz                → liveness probe

Image rendering is on-demand with a filesystem cache so repeated requests are
fast and we never preload all 372 (eventually 50K+) thumbnails into RAM.

Run via:
  uvicorn weed_optimizer_framework.tools.dashboard_server:app --host 0.0.0.0 --port 8080

Environment:
  REPO_ROOT  — defaults to /ocean/projects/cis240145p/byler/harry/weed_llm_benchmark
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Response, Body, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
log = logging.getLogger("dash")

REPO = Path(os.environ.get(
    "REPO_ROOT",
    "/ocean/projects/cis240145p/byler/harry/weed_llm_benchmark",
)).resolve()

REGISTRY_PATH = REPO / "results" / "framework" / "dataset_registry.json"
DOCS_DIR      = REPO / "docs" / "dashboard"
CACHE_DIR     = REPO / "dashboard_cache"
JOBD_DIR      = REPO / "results" / "framework" / "jobd_runs"
PYCOCO_GLOB   = REPO / "results" / "framework"
FLAGS_PATH    = REPO / "results" / "framework" / "dataset_flags.json"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
FLAGS_PATH.parent.mkdir(parents=True, exist_ok=True)

NEVER_TRAIN = {"cottonweeddet12", "weedsense", "francesco__weed_crop_aerial"}

# v3.60.0: the cwd12 class ids are named by species (cwd12_species). The
# legacy labels are read only where the source is known to be legacy: cwd12
# copies by id, whole legacy lists, and our uploads into the legacy Roboflow
# projects. The unused legacy CANONICAL_12 slot list is gone.
from weed_optimizer_framework.tools.cwd12_species import (  # noqa: E402
    CWD12_SPECIES, CWD12_LEGACY_LABELS, CWD12_COMMON, CWD12_BINOMIAL,
    CWD12_ID_SPACE, LEGACY_ROBOFLOW_PROJECTS,
    class_species, is_legacy_label_list, legacy_to_species, species_names_for,
    species_of, species_to_legacy, uploaded_label_species,
    bank_in_use, bank_folder_for, bank_vocabulary,
)

# Reuse the static HTML generator's slug helpers
from weed_optimizer_framework.tools.dashboard_generator import (  # noqa: E402
    slug_source, slug_crop, annotation_type_human,
)

app = FastAPI(title="Autonomous Weed Detection Dashboard")
# Allow GitHub Pages and any browser to call the API.
# v3.0.71.7 (2026-06-01): OPTIONS added so preflight succeeds for
# cross-origin fetches with Authorization header (which github.io
# password prompt sends). Without this, browser sees preflight 401,
# returns TypeError: Failed to fetch, password page can't auth.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["WWW-Authenticate"],
    max_age=3600,
)

# ============================================================================
# v3.0.70 (2026-05-31) — HTTP Basic auth + IP rate-limit
#
# Threat model: tunnel URL is on a public github.io page (necessary for the
# redirect to work). Without auth, anyone who finds the github profile can
# trigger SLURM jobs / read all data. This middleware adds:
#
#   - HTTP Basic auth with password loaded from /jet/home/byler/.dashpass
#     (read at startup; never logged; never returned in responses).
#   - Per-IP failed-attempt counter: 5 failures → 1h lockout.
#   - Exempt paths: /healthz (so cloudflared/uvicorn keep-alive works), and
#     /tunnel_url.json (read by 404.html — not a secret).
#
# Username is fixed to "harry" (single-tenant research dashboard). Password
# in plain-text file is acceptable for a research cluster — encrypted disk +
# UNIX permissions (0600) are the access control.
# ============================================================================
import base64 as _base64
import secrets as _secrets
from collections import defaultdict as _defaultdict

# v3.0.99.35: portable secret paths. os.path.expanduser("~") = /jet/home/byler on
# the cluster (unchanged) and /home/lab on the lab server → works in BOTH places.
# Env override DASHPASS_FILE / ROBOFLOW_KEY_FILE for non-standard locations.
_DASHPASS_FILE = os.environ.get("DASHPASS_FILE", os.path.expanduser("~/.dashpass"))
_ROBOFLOW_KEY_FILE = os.environ.get("ROBOFLOW_KEY_FILE", os.path.expanduser("~/.roboflow_key"))
_AUTH_USER = os.environ.get("DASH_USER", "harry")  # env-configurable for testing
_AUTH_PASS = None
try:
    with open(_DASHPASS_FILE, "r") as _f:
        _AUTH_PASS = _f.read().strip() or None
    if _AUTH_PASS:
        log.info(f"[auth] HTTP Basic auth ENABLED (password from {_DASHPASS_FILE})")
    else:
        log.warning(f"[auth] {_DASHPASS_FILE} empty — auth DISABLED")
except FileNotFoundError:
    log.warning(f"[auth] {_DASHPASS_FILE} missing — auth DISABLED. "
                f"Run: echo '<password>' > {_DASHPASS_FILE} && "
                f"chmod 600 {_DASHPASS_FILE}")
except Exception as _e:
    log.error(f"[auth] could not read {_DASHPASS_FILE}: {_e}; auth DISABLED")

# Per-IP attempt tracker. {ip: (failed_count, lockout_until_epoch)}
# In-memory: forgets on uvicorn restart, which is fine — that means a
# legitimate user who got locked just needs to wait for the next dashboard
# refresh (≤48h auto-resubmit, or restart_dashboard button).
_AUTH_FAIL = _defaultdict(lambda: (0, 0.0))
_AUTH_LOCK_THRESHOLD = 5      # 5 failures
_AUTH_LOCK_SECONDS = 3600     # locks for 1h

# --------------------------------------------------------------------------- #
# v3.0.130 (Z3) — OPTIONAL Google OAuth login (Prof Zhang: students sign in with
# their own account; we save users + attribute uploads). Enabled ONLY when the
# OAuth env vars are all set; otherwise the dashboard stays exactly on Basic auth
# (1/1). A signed (HMAC, stdlib — no new deps) session cookie carries the logged
# in user. Basic auth always remains valid (curl -u, the cluster-control path).
#
# To ENABLE Google login the operator must (one-time):
#   1. Google Cloud Console → APIs & Services → Credentials → Create OAuth client
#      ID (type: Web application).
#   2. Authorized redirect URI = <public dashboard URL>/auth/google/callback
#      (e.g. https://lab-b660m-c.tailfa6424.ts.net/auth/google/callback).
#   3. Put the values in the dashboard service env (deploy/run_dashboard_labserver.sh):
#        export GOOGLE_CLIENT_ID=...    export GOOGLE_CLIENT_SECRET=...
#        export OAUTH_REDIRECT_BASE=https://lab-b660m-c.tailfa6424.ts.net
#      then restart weed-dashboard. /login then shows "Sign in with Google".
# --------------------------------------------------------------------------- #
import hmac as _hmac
_GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
_GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
_OAUTH_REDIRECT_BASE = os.environ.get("OAUTH_REDIRECT_BASE", "").rstrip("/")
_GOOGLE_ENABLED = bool(_GOOGLE_CLIENT_ID and _GOOGLE_CLIENT_SECRET and _OAUTH_REDIRECT_BASE)
_SESSION_COOKIE = "agentai_session"
_SESSION_TTL = 7 * 24 * 3600


def _load_session_secret() -> bytes:
    k = os.environ.get("SESSION_SECRET", "").strip()
    if k:
        return k.encode()
    p = os.path.expanduser("~/.dash_session_key")
    try:
        if os.path.isfile(p):
            return open(p, "rb").read()
        kb = _secrets.token_bytes(32)
        with open(p, "wb") as f:
            f.write(kb)
        try:
            os.chmod(p, 0o600)
        except Exception:
            pass
        return kb
    except Exception:
        return (_AUTH_PASS or "agentai-session-fallback").encode()


_SESSION_SECRET = _load_session_secret()


def _b64u(b: bytes) -> str:
    return _base64.urlsafe_b64encode(b).decode().rstrip("=")


def _b64u_dec(s: str) -> bytes:
    return _base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _sign_session(payload: dict) -> str:
    body = _b64u(json.dumps(payload, separators=(",", ":")).encode())
    sig = _b64u(_hmac.new(_SESSION_SECRET, body.encode(), hashlib.sha256).digest())
    return body + "." + sig


def _verify_session(cookie: str):
    try:
        body, _, sig = (cookie or "").partition(".")
        if not body or not sig:
            return None
        exp_sig = _b64u(_hmac.new(_SESSION_SECRET, body.encode(),
                                  hashlib.sha256).digest())
        if not _hmac.compare_digest(sig, exp_sig):
            return None
        data = json.loads(_b64u_dec(body))
        if float(data.get("exp", 0)) < time.time():
            return None
        return data
    except Exception:
        return None


def _session_user(request):
    try:
        c = request.cookies.get(_SESSION_COOKIE)
    except Exception:
        c = None
    if not c:
        return None
    return _verify_session(c)


# v3.0.140 — OUR-OWN API keys (no paid/Google needed): scripts/robots/other
# machines authenticate by sending  X-API-Key: ak_...  The server stores only the
# sha256 hash. A key authenticates as a member-level identity (upload/read); it
# does NOT grant cluster GPU access (that stays admin/granted). Keys live in
# ~/.dash_api_keys.json {hash: {label, created, owner}} (chmod 600, not in git).
_API_KEYS_FILE = os.path.expanduser("~/.dash_api_keys.json")


def _read_api_keys() -> dict:
    try:
        if os.path.isfile(_API_KEYS_FILE):
            return json.load(open(_API_KEYS_FILE)) or {}
    except Exception:
        pass
    return {}


def _write_api_keys(d: dict) -> None:
    tmp = _API_KEYS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, _API_KEYS_FILE)
    try:
        os.chmod(_API_KEYS_FILE, 0o600)
    except Exception:
        pass


def _check_api_key(request):
    """Return the key record {label,...} if a valid X-API-Key is present, else None."""
    try:
        k = (request.headers.get("x-api-key") or "").strip()
    except Exception:
        k = ""
    if not k:
        return None
    h = hashlib.sha256(k.encode()).hexdigest()
    rec = _read_api_keys().get(h)
    return rec if rec else None


# ===========================================================================
# v3.10 — BRING-YOUR-OWN-KEY commercial models (Prof. Zhang's ask: let users use
# strong commercial AI — GPT/Claude/Gemini — from inside our chat, on their OWN
# account, while the DATA and CODE EXECUTION stay on our platform). Each user
# pastes their own API key; we store it ENCRYPTED AT REST (Fernet, or a stdlib
# authenticated fallback), scoped to that user, and NEVER echo it back — the UI
# only ever learns "configured / not". The key is decrypted for exactly one
# request and injected into llm_providers.chat(keys=...); it is never written to
# the shared server key file.
# ===========================================================================
_LLM_MASTER_KEY_FILE = os.path.expanduser("~/.llm_master_key")
_USER_LLM_KEYS_FILE = os.path.expanduser("~/.user_llm_keys.json")
# dropdown provider -> (env var llm_providers expects, default model, label)
_BYOK_PROVIDERS = {
    "openai":    ("OPENAI_API_KEY",    "gpt-4o",                    "OpenAI · GPT-4o"),
    "anthropic": ("ANTHROPIC_API_KEY", "claude-3-5-sonnet-latest",  "Anthropic · Claude"),
    "gemini":    ("GEMINI_API_KEY",    "gemini-2.0-flash",          "Google · Gemini"),
}


def _llm_master_key() -> bytes:
    """32-byte urlsafe-b64 master key (Fernet format), created once, chmod 600."""
    try:
        if os.path.isfile(_LLM_MASTER_KEY_FILE):
            return open(_LLM_MASTER_KEY_FILE, "rb").read().strip()
    except Exception:
        pass
    try:
        from cryptography.fernet import Fernet
        kb = Fernet.generate_key()
    except Exception:
        kb = _base64.urlsafe_b64encode(_secrets.token_bytes(32))
    try:
        with open(_LLM_MASTER_KEY_FILE, "wb") as f:
            f.write(kb)
        os.chmod(_LLM_MASTER_KEY_FILE, 0o600)
    except Exception:
        pass
    return kb


def _llm_enc(plaintext: str) -> str:
    """Encrypt a secret. Prefers Fernet; falls back to a stdlib encrypt-then-MAC
    stream (HMAC-SHA256 keystream + HMAC tag) so the feature works even without
    the cryptography lib. Tagged 'f:' / 's:' so decrypt knows which."""
    mk = _llm_master_key()
    try:
        from cryptography.fernet import Fernet
        return "f:" + Fernet(mk).encrypt(plaintext.encode()).decode()
    except Exception:
        raw = _base64.urlsafe_b64decode(mk)
        nonce = _secrets.token_bytes(16)
        ek = _hmac.new(raw, b"enc", hashlib.sha256).digest()
        pt = plaintext.encode()
        ks = b""
        i = 0
        while len(ks) < len(pt):
            ks += _hmac.new(ek, nonce + i.to_bytes(8, "big"), hashlib.sha256).digest()
            i += 1
        ct = bytes(a ^ b for a, b in zip(pt, ks))
        tag = _hmac.new(_hmac.new(raw, b"mac", hashlib.sha256).digest(),
                        nonce + ct, hashlib.sha256).digest()
        return "s:" + _base64.urlsafe_b64encode(nonce + ct + tag).decode()


def _llm_dec(token: str) -> str:
    mk = _llm_master_key()
    if token.startswith("f:"):
        from cryptography.fernet import Fernet
        return Fernet(mk).decrypt(token[2:].encode()).decode()
    if token.startswith("s:"):
        raw = _base64.urlsafe_b64decode(mk)
        blob = _base64.urlsafe_b64decode(token[2:])
        nonce, ct, tag = blob[:16], blob[16:-32], blob[-32:]
        exp = _hmac.new(_hmac.new(raw, b"mac", hashlib.sha256).digest(),
                        nonce + ct, hashlib.sha256).digest()
        if not _hmac.compare_digest(tag, exp):
            raise ValueError("bad tag")
        ek = _hmac.new(raw, b"enc", hashlib.sha256).digest()
        ks = b""
        i = 0
        while len(ks) < len(ct):
            ks += _hmac.new(ek, nonce + i.to_bytes(8, "big"), hashlib.sha256).digest()
            i += 1
        return bytes(a ^ b for a, b in zip(ct, ks)).decode()
    raise ValueError("unknown token format")


def _read_user_llm_keys() -> dict:
    try:
        if os.path.isfile(_USER_LLM_KEYS_FILE):
            return json.load(open(_USER_LLM_KEYS_FILE)) or {}
    except Exception:
        pass
    return {}


def _write_user_llm_keys(d: dict) -> None:
    tmp = _USER_LLM_KEYS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, _USER_LLM_KEYS_FILE)
    try:
        os.chmod(_USER_LLM_KEYS_FILE, 0o600)
    except Exception:
        pass


def _user_provider_status(actor: str) -> dict:
    """{provider: {configured: bool, model: str, label: str}} — NEVER the key."""
    store = _read_user_llm_keys().get(actor or "", {})
    out = {}
    for prov, (_env, default_model, label) in _BYOK_PROVIDERS.items():
        rec = store.get(prov) or {}
        out[prov] = {"configured": bool(rec.get("enc")),
                     "model": rec.get("model") or default_model,
                     "label": label}
    return out


def _user_keys_for_chat(actor: str, provider: str) -> dict:
    """Decrypt this user's key for `provider` into the env-name map that
    llm_providers.chat(keys=...) consumes. Returns {} if not configured."""
    rec = (_read_user_llm_keys().get(actor or "", {}) or {}).get(provider) or {}
    if not rec.get("enc"):
        return {}
    try:
        env = _BYOK_PROVIDERS[provider][0]
        return {env: _llm_dec(rec["enc"])}
    except Exception as e:
        log.warning(f"[byok] decrypt failed for {actor}/{provider}: {type(e).__name__}")
        return {}


# Public paths (no auth required)
_AUTH_EXEMPT_PATHS = {
    "/healthz",                      # cloudflared probe
    "/tunnel_url.json",              # not a secret, github.io reads it
    "/login",                        # v3.0.130: login page
    "/logout",                       # clear session
    "/auth/google/start",            # OAuth redirect to Google
    "/auth/google/callback",         # OAuth return
    # v3.24.3: the sync freshness alarm. Deliberately unauthenticated — an
    # external monitor has to be able to reach it, and a health check that needs
    # a session cookie is a health check nobody runs. It returns timing only
    # (last-success age, stage name, outcome word), no data and no credentials.
    "/api/health/sync",
    "/api/health/scheduler",         # v3.25.0: same reasoning, unattended loop
    "/api/health/supervision",       # v3.56.0: is the watcher itself reportable
    "/api/health/inc",               # v3.61.0: is an INC campaign paused, stale or alarming
}
_AUTH_EXEMPT_PREFIXES = (
    "/static/",                      # static assets if any
)


def _client_ip(request) -> str:
    """Best-effort client IP — through cloudflared the real IP is in headers."""
    hdr = request.headers
    for k in ("cf-connecting-ip", "x-forwarded-for", "x-real-ip"):
        v = hdr.get(k, "").split(",")[0].strip()
        if v:
            return v
    return getattr(request.client, "host", "?") or "?"


@app.middleware("http")
async def _auth_and_rate_limit(request, call_next):
    """Gate every non-exempt request behind HTTP Basic auth.

    Rate limit: 5 failed attempts from an IP → 1h lockout (HTTP 429)."""
    # C5 fix: FAIL CLOSED. Previously `if _AUTH_PASS is None: allow everything`,
    # so a missing/empty ~/.dashpass left the entire dashboard open on the public
    # Cloudflare tunnel (trigger GPU jobs, delete datasets, manage users). Now, if
    # NO auth method is configured at all — no Basic password, no Google login — we
    # refuse every non-exempt request with 503 instead of allowing it. (Google-only
    # deployments legitimately have _AUTH_PASS=None; those still authenticate via
    # the signed session cookie checked below, so they are NOT blocked.)
    _auth_configured = (_AUTH_PASS is not None) or _GOOGLE_ENABLED
    if not _auth_configured:
        path = request.url.path
        if request.method == "OPTIONS" or path in _AUTH_EXEMPT_PATHS or any(
            path.startswith(p) for p in _AUTH_EXEMPT_PREFIXES
        ):
            return await call_next(request)
        return JSONResponse(
            status_code=503,
            content={"error": "auth-not-configured",
                     "msg": "Dashboard auth is not configured (no ~/.dashpass, no "
                            "Google login). Refusing requests. Configure auth before "
                            "exposing the server."},
        )

    # v3.0.71.7: CORS preflight (OPTIONS) must pass without auth. Otherwise
    # cross-origin browser fetches with Authorization header fail with
    # 'TypeError: Failed to fetch' — user-reported bug 2026-06-01 ~03:30.
    if request.method == "OPTIONS":
        return await call_next(request)

    path = request.url.path
    if path in _AUTH_EXEMPT_PATHS or any(
        path.startswith(p) for p in _AUTH_EXEMPT_PREFIXES
    ):
        return await call_next(request)

    ip = _client_ip(request)
    n_fail, locked_until = _AUTH_FAIL[ip]
    now = time.time()
    if locked_until > now:
        remaining = int(locked_until - now)
        return JSONResponse(
            status_code=429,
            content={"error": "rate-limited",
                     "msg": f"too many failed auth attempts; locked for "
                            f"{remaining // 60}m {remaining % 60}s"},
            headers={"Retry-After": str(remaining)},
        )

    # v3.0.130: a valid signed session cookie (Google login) authenticates first.
    if _session_user(request) is not None:
        if n_fail > 0:
            _AUTH_FAIL[ip] = (0, 0.0)
        return await call_next(request)

    # v3.0.140: our-own API key (X-API-Key) — for scripts / robots / other machines.
    if _check_api_key(request) is not None:
        if n_fail > 0:
            _AUTH_FAIL[ip] = (0, 0.0)
        return await call_next(request)

    auth_hdr = request.headers.get("authorization", "")
    ok = False
    if auth_hdr.startswith("Basic "):
        try:
            decoded = _base64.b64decode(auth_hdr[6:]).decode("utf-8")
            user, sep, passwd = decoded.partition(":")
            ok = (sep == ":"
                  and _secrets.compare_digest(user, _AUTH_USER)
                  and _secrets.compare_digest(passwd, _AUTH_PASS))
        except Exception:
            ok = False

    if not ok:
        # v3.0.130: when Google login is enabled and a browser navigates here
        # with NO credentials at all, send them to /login instead of a Basic
        # popup. Requests that DO present a (wrong) Basic header still count as
        # failed attempts; curl -u and API calls are unaffected.
        if (_GOOGLE_ENABLED and not auth_hdr and request.method == "GET"
                and "text/html" in request.headers.get("accept", "")):
            return RedirectResponse(url="/login", status_code=302)
        # v3.8.3: only a request that PRESENTED a credential and got it wrong
        # (bad Basic password, bad X-API-Key) counts toward the brute-force
        # lock. A request with no credential at all is a browser with an
        # expired/missing session cookie — its background fetches (chat
        # history, status polls) were racking up "failed attempts" and locking
        # the user's IP for 1h just for reopening the site (hit 2026-07-22).
        presented = bool(auth_hdr) or bool(
            (request.headers.get("x-api-key") or "").strip())
        if not presented:
            return Response(
                status_code=401,
                content=b'{"error":"unauthorized",'
                        b'"msg":"not logged in or session expired - '
                        b'open /login to sign in again"}',
                headers={"Content-Type": "application/json"},
            )
        n_fail += 1
        if n_fail >= _AUTH_LOCK_THRESHOLD:
            _AUTH_FAIL[ip] = (n_fail, now + _AUTH_LOCK_SECONDS)
            log.warning(
                f"[auth] IP {ip} reached {n_fail} failed attempts → "
                f"locked for {_AUTH_LOCK_SECONDS}s"
            )
        else:
            _AUTH_FAIL[ip] = (n_fail, 0.0)
            log.info(f"[auth] failed attempt from {ip} ({n_fail}/{_AUTH_LOCK_THRESHOLD})")
        return Response(
            status_code=401,
            content=b'{"error":"unauthorized","msg":"Basic auth required"}',
            headers={"WWW-Authenticate": 'Basic realm="weed-dashboard"',
                     "Content-Type": "application/json"},
        )

    # Reset on success
    if n_fail > 0:
        _AUTH_FAIL[ip] = (0, 0.0)
    return await call_next(request)


# v3.0.99.45: global RESPONSIVE CSS — inject once into every HTML page so the
# dashboard renders well on BOTH phone and desktop (pages already have viewport +
# auto-fill grids; this adds: fluid images, mobile-scrollable tables, and a
# <=768px breakpoint that shrinks padding/fonts). Conservative — doesn't override
# existing layouts. Marker id="_rwd" prevents double-injection.
_RESPONSIVE_CSS = (
    '<style id="_rwd">'
    'img,svg,canvas,video{max-width:100%;height:auto}'
    'table{max-width:100%}'
    '@media (max-width:768px){'
    'html{-webkit-text-size-adjust:100%}'
    'body{font-size:14px}'
    'table{display:block;overflow-x:auto;white-space:nowrap;-webkit-overflow-scrolling:touch}'
    '.hero,.nav,header,section,main,.wrap,.container{padding-left:.6rem!important;padding-right:.6rem!important}'
    'h1{font-size:1.3rem}h2{font-size:1.1rem}'
    '}'
    '</style>'
)

# v3.12 — GLOBAL DESIGN SYSTEM. One stylesheet injected (id="_ui") into every
# page's <head> AFTER the page's own <style>, so it unifies the SKIN — palette,
# typography, nav bar, cards, buttons, inputs, pills, tables, shadows, focus
# rings — across the whole platform. Deliberately touches only skin properties
# (color/background/border/radius/shadow/font/transition), never layout
# (display/flex/grid/width/position), so no page's layout can break. Pages keep
# their structure; they all now look like one product.
_UI_CSS = '''<style id="_ui">
/* the browser's built-in media controls default to a light bar, which reads as a
   white island on these pages — color-scheme makes Chrome/Safari draw them dark */
audio,video{color-scheme:dark}
:root{
 --brand:#10b981;--brand-600:#059669;--ring:rgba(16,185,129,.30);
 --txt:#e2e8f4;--txt-dim:#aab4c6;--mut:#8a96ab;
 --glass:rgba(255,255,255,.045);--glass-2:rgba(255,255,255,.07);
 --line:rgba(255,255,255,.10);--line-2:rgba(255,255,255,.16);
 --info:#8ecbff;
 --sh-1:0 6px 22px rgba(0,0,0,.34);--sh-2:0 18px 48px -14px rgba(0,0,0,.6);
}
/* premium dark gradient backdrop — fixed so it reads as depth, not a scrolling panel */
body{-webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale;
 font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,sans-serif;text-rendering:optimizeLegibility;
 background:
  radial-gradient(1200px 640px at 50% -12%, rgba(16,185,129,.11), transparent 60%),
  radial-gradient(1000px 560px at 88% 6%, rgba(56,120,255,.09), transparent 55%),
  linear-gradient(180deg,#0b1020 0%,#080b13 100%) !important;
 background-attachment:fixed !important; color:var(--txt) !important;}
.wrap{color:var(--txt)}
h1,h2,h3,h4{letter-spacing:-.01em;color:#f2f6fc !important}
.muted{color:var(--mut) !important}
a{transition:color .12s}
.wrap a:not(.btn):not(.pill){color:var(--info)}
::selection{background:rgba(16,185,129,.28)}
::placeholder{color:#7f8ba0 !important}
::-webkit-scrollbar{width:11px;height:11px}
::-webkit-scrollbar-thumb{background:rgba(255,255,255,.14);border-radius:8px;border:3px solid transparent;background-clip:content-box}
::-webkit-scrollbar-thumb:hover{background:rgba(255,255,255,.24);background-clip:content-box}
/* v3.14 — the ONE global app bar (same on every page) */
#_appnav{position:sticky;top:0;z-index:80;display:flex;align-items:center;gap:8px;flex-wrap:wrap;
 padding:9px 16px;background:rgba(9,13,21,.86);-webkit-backdrop-filter:blur(14px);backdrop-filter:blur(14px);
 border-bottom:1px solid rgba(255,255,255,.10)}
#_appnav ._brand{display:inline-flex;align-items:center;gap:8px;color:#fff !important;text-decoration:none;
 font-weight:800;font-size:14.5px;letter-spacing:-.01em;margin-right:6px}
#_appnav ._brand svg{width:20px;height:20px;flex:0 0 20px}
#_appnav ._brand b{color:#34d399}
#_appnav ._lk{display:flex;gap:4px;flex-wrap:wrap;align-items:center}
#_appnav a{color:#c7d3e8 !important;text-decoration:none;font-size:13px;font-weight:600;
 padding:7px 12px;border-radius:9px;transition:background .12s,color .12s}
#_appnav ._lk a:hover{background:rgba(255,255,255,.09);color:#fff !important}
#_appnav ._lk a.on{background:rgba(16,185,129,.18);color:#6ee7b7 !important;box-shadow:inset 0 0 0 1px rgba(16,185,129,.35)}
#_appnav ._more{position:relative;margin-left:auto}
#_appnav ._more>button{background:rgba(255,255,255,.07);color:#c7d3e8;border:1px solid rgba(255,255,255,.14);
 font-size:13px;font-weight:600;padding:7px 12px;border-radius:9px;cursor:pointer}
#_appnav ._more>button:hover{background:rgba(255,255,255,.14);color:#fff}
#_appnav ._menu{display:none;position:absolute;right:0;top:calc(100% + 8px);min-width:224px;
 background:#111b2e;border:1px solid rgba(255,255,255,.14);border-radius:12px;padding:6px;
 box-shadow:0 20px 46px rgba(0,0,0,.55);z-index:90}
#_appnav ._menu.on{display:block}
#_appnav ._menu a{display:block;padding:9px 12px;font-weight:500}
#_appnav ._menu a:hover{background:rgba(255,255,255,.08);color:#fff !important}
#_appnav ._thsw{align-self:center;display:flex;align-items:center;gap:2px;margin-left:4px;padding:2px;border-radius:9px;
 border:1px solid rgba(255,255,255,.14);background:rgba(255,255,255,.04)}
#_appnav ._thsw b,#_appnav ._thsw a{font-size:12.5px;font-weight:600;padding:5px 10px;border-radius:7px}
#_appnav ._thsw b{background:rgba(255,255,255,.13);color:#fff}
#_appnav ._menu a._thm{display:none}
@media(max-width:640px){
 #_appnav{padding:8px 10px;gap:6px}
 #_appnav ._brand{font-size:13px;width:100%;margin-bottom:2px}
 #_appnav a{font-size:12.5px;padding:6px 10px}
 #_appnav ._more{margin-left:auto}
 #_appnav ._thsw{display:none}
 #_appnav ._menu a._thm{display:block;border-top:1px solid rgba(255,255,255,.10);margin-top:4px;border-radius:0 0 8px 8px}
}
/* page-specific old bars become a SECONDARY action row under the app bar */
.top{background:rgba(9,13,21,.72) !important;-webkit-backdrop-filter:blur(14px);backdrop-filter:blur(14px);
 border-bottom:1px solid var(--line) !important;position:sticky;top:0;z-index:60}
.top a{background:rgba(255,255,255,.07) !important;color:#cdd9ef !important;border-radius:9px !important;
 font-weight:600;transition:background .12s,color .12s}
.top a:hover{background:rgba(255,255,255,.15) !important;color:#fff !important}
/* hero band with a soft emerald glow */
.hero{background:
  radial-gradient(720px 300px at 28% 0%, rgba(16,185,129,.18), transparent 62%),
  linear-gradient(120deg,#0c1426,#0e1c2e 60%,#0b2230) !important;
 border-bottom:1px solid var(--line)}
.hero,.hero h1,.hero .sub,.hero .tag{color:#fff !important}
.hero .sub,.hero .tag{color:#c7d5ee !important}
/* cards — SOLID dark (with a faint top sheen) so they read correctly over ANY
   parent, including old pages that wrap content in a white div. A translucent
   "glass" card looked white on those pages; a solid base is robust. */
.card{background:linear-gradient(180deg,rgba(255,255,255,.035),rgba(255,255,255,0)),#131c30 !important;
 border:1px solid rgba(255,255,255,.10) !important;color:var(--txt) !important;
 border-radius:16px !important;box-shadow:var(--sh-1),inset 0 1px 0 rgba(255,255,255,.05) !important;
 transition:box-shadow .16s,border-color .16s,transform .16s}
.card:hover{border-color:rgba(16,185,129,.34) !important;box-shadow:var(--sh-2),0 0 0 1px rgba(16,185,129,.12) !important}
.card,.card *:not(a):not(.pill):not(button):not(code):not(.badge){border-color:rgba(255,255,255,.10)}
.kpi{background:#131c30 !important;border:1px solid rgba(255,255,255,.10) !important;border-radius:14px !important;
 box-shadow:var(--sh-1) !important;color:var(--txt) !important}
.kpi .v{color:#f2f6fc !important}.kpi .l{color:var(--mut) !important}
/* primary buttons — emerald with a soft glow */
.btn{background:linear-gradient(180deg,#13c084,#059669) !important;color:#fff !important;border:0 !important;
 border-radius:10px !important;font-weight:650;box-shadow:0 6px 18px -6px rgba(16,185,129,.55) !important;
 transition:filter .12s,transform .06s;cursor:pointer}
.btn:hover{filter:brightness(1.07)}
.btn:active{transform:translateY(1px)}
.btn:disabled{background:#39465a !important;box-shadow:none !important;color:#94a3b8 !important;cursor:default}
.pill{border-radius:999px !important;font-weight:650}
/* form controls — SOLID dark so they read over any parent + emerald focus ring */
input:not([type=checkbox]):not([type=radio]):not([type=range]),select,textarea{
 background:#0e1626 !important;border:1px solid var(--line-2) !important;color:#eaf0f8 !important;
 border-radius:10px !important;transition:border-color .12s,box-shadow .12s,background .12s}
/* code editors keep their rich dark editor bg */
textarea[id^="ed"],#agentIn{background:#1e1b2e !important}
input:not([type=checkbox]):not([type=radio]):not([type=range]):focus,select:focus,textarea:focus{
 outline:0 !important;border-color:var(--brand) !important;box-shadow:0 0 0 3px var(--ring) !important;
 background:rgba(255,255,255,.07) !important}
select option{background:#0e1523;color:#eaf0f8}
/* tables read light on dark */
table{color:var(--txt)}
table td,table th{border-color:rgba(255,255,255,.08) !important}
table.mini td{border-bottom:1px solid rgba(255,255,255,.08) !important}
/* legacy light components on older pages -> dark (class-based = reliable) */
.stat,.help,.filter-bar,.summary,.note,.box,.panel,.sec,.tile,.kv,.row,.item,.entry,.block,.subcard,
.pipe,.lg,.section,.stage,.proj,.slug-row,.act-btn,.step,.metric,.result,.job,.event,.round,.cardish,.grid-card,
.round-card,.ok-box,.warn-box,.info-box,.backbtn,.backbar{
 background:#131c30 !important;color:var(--txt) !important;border-color:rgba(255,255,255,.10) !important}
/* plain buttons: dark by default, but WITHOUT !important so inline-colored and
   class/active buttons (.btn, button.on, the purple Run button) keep their color */
button{background:#182236;color:#dbe6f5;border:1px solid rgba(255,255,255,.16)}
button:hover{background:#22304d}
th{background:#182236 !important;color:#dbe6f5 !important}
table{background-color:transparent !important}
img{background:#0e1626 !important}
/* my own components built in the light era (composer, recorder, key modal) -> dark */
.composer{background:#131c30 !important;border-color:rgba(255,255,255,.16) !important}
.composer textarea{color:#eaf0f8 !important}
.mdl{background:rgba(255,255,255,.06) !important;border-color:rgba(255,255,255,.16) !important}
.mdl select{color:#dbe6f5 !important;background:transparent !important}
.mdl .keybtn{background:rgba(37,99,235,.30) !important;color:#bcd3ff !important}
.iconbtn,.toolbtn{background:#182236 !important;color:#c7d0de !important;border-color:rgba(255,255,255,.18) !important}
.iconbtn:hover,.toolbtn:hover{background:#22304d !important}
.rb{background:#182236 !important;color:#e2e8f4 !important;border-color:rgba(255,255,255,.18) !important}
.rb:hover{background:rgba(16,185,129,.14) !important}
.km{background:#141d33 !important;color:var(--txt) !important}
.km-hd{border-color:rgba(255,255,255,.10) !important}
.km-x{background:rgba(255,255,255,.08) !important;color:#c7d0de !important}
.prov{background:#0f1830 !important;border-color:rgba(255,255,255,.12) !important}
.pill.off{background:rgba(255,255,255,.08) !important;color:#aab4c6 !important}
/* v3.12.4 — lift dark inline TEXT colours that are unreadable on dark (Rename/Edit
   buttons, "Filter similarity threshold", "Agent push cap", section labels, etc.
   whose inline color is a dark slate). Coloured text (blue/green/red) isn't listed
   so it stays. */
[style*="color:#334155"],[style*="color:#475569"],[style*="color:#0f172a"],[style*="color:#0f1b2d"],
[style*="color:#1a1a1d"],[style*="color:#1e293b"],[style*="color:#374151"],[style*="color:#1f2937"],
[style*="color:#334"],[style*="color:#333"],[style*="color:#111"],[style*="color:#222"],
[style*="color:#444"],[style*="color:#555"],[style*="color:#666"],[style*="color:#0b1220"],
[style*="color:#1e3a8a"],[style*="color:#3730a3"],[style*="color:#075985"],[style*="color:#312e81"],
[style*="color:#1e40af"],[style*="color:#166534"],[style*="color:#92400e"],[style*="color:#3f3f46"]{
 color:#cdd9ef !important}
[style*="color:#64748b"],[style*="color:#6b7280"],[style*="color:#94a3b8"]{color:#9fb0c7 !important}
/* bold/strong text on many pages has its own dark colour rule (b{color:#0f172a})
   -> make it INHERIT the (light) surrounding text colour so it's readable */
b,strong{color:inherit !important}
/* mobile: the account is a FULL-WIDTH top bar (fully visible, not hidden), and the
   page/nav drop below it so nothing is covered. */
@media(max-width:768px){
 #_authbadge{position:fixed !important;top:0 !important;left:0 !important;right:0 !important;
  width:100% !important;text-align:right !important;background:#0b1220 !important;
  padding:7px 12px !important;font-size:12px !important;box-shadow:0 1px 0 rgba(255,255,255,.07)}
 #_authbadge span{background:transparent !important;box-shadow:none !important;opacity:1 !important;padding:0 !important}
 body{padding-top:36px !important}
 .top{top:36px !important}
}
.stat .v,.stat b,.summary b,.stat .n{color:#f2f6fc !important}
.stat .l,.help,.note{color:var(--mut) !important}
.act-btn.danger,.act-btn.warn{border-color:rgba(220,38,38,.4) !important}
/* destructive actions keep their warning meaning, but as a dark red tint rather
   than a pale block that glares on the dark theme */
.dangerous,.act.dangerous,.danger-card{background:rgba(220,38,38,.13) !important;
 border:1px solid rgba(239,68,68,.38) !important}
.dangerous .nm,.dangerous b,.danger-card .nm{color:#fca5a5 !important}
.dangerous .ds,.dangerous div{color:#e3b9bd !important}
.filter-tab{background:rgba(255,255,255,.05) !important;color:#c7d0de !important;border:1px solid rgba(255,255,255,.14) !important}
.filter-tab.on,.filter-tab.active,.filter-tab[aria-selected="true"]{background:#059669 !important;color:#fff !important;border-color:#059669 !important}
.nav{background:rgba(9,13,21,.72) !important;color:var(--txt) !important;border-color:rgba(255,255,255,.10) !important}
.nav a{color:#cdd9ef !important}
/* bare page-banner headers (audit/roboflow/gallery) -> dark banner */
header:not(.top):not(.hero){background:linear-gradient(120deg,#0c1426,#0e1c2e) !important;color:#fff !important;
 border-bottom:1px solid rgba(255,255,255,.10) !important}
header:not(.top) h1,header:not(.top) h2{color:#fff !important}
/* inline code chips -> dark */
code{background:rgba(255,255,255,.08) !important;color:#dbe6f5 !important;border-color:rgba(255,255,255,.12) !important}
pre code,.mono code{background:transparent !important}
/* gallery thumbnail placeholder */
img.ld,.card img.ld{background:#0e1626 !important}
/* pale tints that start with #e (my #f prefix misses these) */
[style*="background:#ee"],[style*="background:#ef6"],[style*="background:#ef8"],[style*="background:#ec"],
[style*="background:#e0e"],[style*="background:#e0f"],[style*="background:#e2e"],[style*="background:#e3e"],
[style*="background:#e5e"],[style*="background:#e7"],[style*="background:#e8"],[style*="background:#ede"],
[style*="background:#dbe"],[style*="background:#dcf"],[style*="background:#d1f"]{
 background:#182236 !important;border-color:rgba(255,255,255,.12) !important}
/* light-tinted GRADIENT highlight banners (info callouts) -> dark tinted */
[style*="gradient(135deg,#d"],[style*="gradient(135deg,#e"],[style*="gradient(135deg,#f"],
[style*="gradient(135deg, #d"],[style*="gradient(135deg, #e"],[style*="gradient(120deg,#e"],
[style*="gradient(120deg,#f"],[style*="gradient(90deg,#e"],[style*="gradient(to right,#e"],
[style*="gradient(to right,#f"],[style*="gradient(160deg,#f"]{
 background:linear-gradient(135deg,rgba(37,99,235,.16),rgba(16,185,129,.08)) !important;
 color:#dbe6f5 !important;border-color:rgba(255,255,255,.12) !important}
/* net for inline light boxes on old pages: every PALE background is #fXXXXX
   (whites/greys/tints); darks never start with #f — so this one prefix match
   catches them all, in the HTML-parsed source form. JS-set styles serialize to
   rgb(); cover the common light rgb() prefixes too. */
[style*="background:#f"]:not(.top):not(.hero),[style*="background: rgb(255, 255, 255)"],
[style*="background: rgb(248"],[style*="background: rgb(249"],[style*="background: rgb(250"],
[style*="background: rgb(240"],[style*="background: rgb(238"],[style*="background: rgb(241"],
[style*="background: rgb(236"],[style*="background: rgb(239"]{
 background:#182236 !important;border-color:rgba(255,255,255,.12) !important}
.act,.class-card{background:#182236 !important;color:var(--txt) !important;border-color:rgba(255,255,255,.14) !important}
.act:hover,.class-card:hover{background:#1e2a44 !important}
/* v3.14.2 — buttons that pages style WHITE were unreadable (and glaring) on dark:
   contrast measured 1.15:1. Give them a dark surface and a MEANINGFUL colour
   (keep = green, junk = red, unsure = amber), which also calms the page down. */
.vbtn,button.vbtn{background:#1b2740 !important;border:1px solid rgba(255,255,255,.18) !important;
 color:#dbe6f5 !important;font-weight:700}
.vbtn:hover{background:#243356 !important}
.vbtn.keep{color:#6ee7b7 !important;border-color:rgba(16,185,129,.45) !important}
.vbtn.keep:hover,.vbtn.keep.on{background:rgba(16,185,129,.20) !important}
.vbtn.junk{color:#fca5a5 !important;border-color:rgba(239,68,68,.45) !important}
.vbtn.junk:hover,.vbtn.junk.on{background:rgba(239,68,68,.20) !important}
.vbtn.unsure{color:#fcd34d !important;border-color:rgba(245,158,11,.45) !important}
.vbtn.unsure:hover,.vbtn.unsure.on{background:rgba(245,158,11,.18) !important}
/* generic guard: ANY control the page paints white/near-white gets a dark surface
   (keeps its own text colour readable) */
button[style*="background:#f"],button[style*="background: #f"],
button[style*="background:#e"],button[style*="background: rgb(244"],
.pill[style*="background:#f"]{background:#1b2740 !important;color:#dbe6f5 !important;
 border-color:rgba(255,255,255,.18) !important}
/* descendant buttons in legacy containers (e.g. `.filter-bar button{background:#f4f4f7}`)
   out-specify a bare `button` rule — override them explicitly, but leave the
   ACTIVE/selected state its colour so the current filter still stands out. */
.filter-bar button,.summary button,.section button,.stat button,.box button,
.panel button,.card button:not(.btn):not(.askbtn):not(.save):not(.rm):not(.fstop):not(.stopb),
.help button,.note button,.item button,.row button,
.bulk button,.bulk-clear,.backbar button,.toolbar button:not(.ftab),
.filters button,.tabs button,.controls button,.actions button{
 background:#1b2740 !important;color:#dbe6f5 !important;border-color:rgba(255,255,255,.18) !important}
/* status badges that pages paint white/pale (e.g. "✗ mislabeled 0") */
.badge:not(.on),.badge.bad,.badge.ok,.badge.warn,.tag,.chip{
 background:#1b2740 !important;border:1px solid rgba(255,255,255,.16) !important}
/* v3.14.5 — text colours set by page RULES (not inline) that fail contrast on dark.
   Measured with a WCAG-style scan; every selector below was under ~3.2:1. */
.ds,.cls,.lab,.val,.num,.ord,.ord.alt,.act-status,.navhelp,.sub,.desc,.hint,.small,.meta2{
 color:#aab7cc !important}
h1,h2,h3,h4,h5,.val,.n,.big{color:#f2f6fc !important}
.badge,.pill,.cls-chip,.tag,.chip{color:#cfe0f7 !important}
.badge.ok,.pill.ok,.cls-chip.ok{color:#6ee7b7 !important}
.badge.bad,.pill.bad{color:#fca5a5 !important}
.badge.warn,.cls-chip.uncategorized,.cls-chip.warn{color:#fcd34d !important;
 background:rgba(245,158,11,.14) !important;border-color:rgba(245,158,11,.35) !important}
.act-status{color:#6ee7b7 !important}
.navhelp{color:#7dd3a8 !important}
/* saturated-blue buttons/links that pages use for actions -> readable on dark */
.exp,.cta,.go,button.exp{color:#04263a !important}
a[style*="color:#2563eb"],a[style*="color:#1d4ed8"],.pill[style*="color:#1d4ed8"]{color:#93c5fd !important}
.badge.bad{color:#fca5a5 !important;border-color:rgba(239,68,68,.40) !important}
.badge.ok{color:#6ee7b7 !important;border-color:rgba(16,185,129,.40) !important}
.badge.warn{color:#fcd34d !important;border-color:rgba(245,158,11,.40) !important}
.filter-bar button:hover,.item button:hover,.row button:hover{background:#243356 !important}
.filter-bar button.on,.filter-bar button.active,button.on{
 background:#059669 !important;color:#fff !important;border-color:#059669 !important}
/* links on dark: the page's dark-blue (#06c/#2563eb) reads as "muddy" — lift to a
   calm sky blue so tables stop looking noisy */
a{color:#93c5fd}
.wrap a:not(.btn):not(.pill):not(._brand){color:#93c5fd}
td a,tr a,table a{color:#9ec5fe !important;text-decoration:none}
td a:hover,table a:hover{color:#c7ddff !important;text-decoration:underline}
.class-card img{background:#0e1626}
tr[style*="background:#f"],td[style*="background:#f"]{background:#182236 !important}
/* bare layout containers (card grids etc.) -> transparent so the dark body shows */
section:not(.card):not(.hero),main:not(.card){background:transparent !important}
/* dark-mode fixes for interactive components that were designed light: the
   analysis chat bubbles + code editor (inline white/tinted backgrounds inside
   #agentLog). Scoped so it can't affect anything else. */
#agentLog{color:#e2e8f4}
#agentLog [style*="background:#fff;"],#agentLog [style*="background:#fff\""],#agentLog [style*="background:#fff "]{
 background:rgba(255,255,255,.045) !important;border-color:rgba(255,255,255,.10) !important}
#agentLog [style*="#faf5ff"]{background:rgba(139,92,246,.14) !important;color:#ede9fe !important}
#agentLog [style*="#fef2f2"]{background:rgba(220,38,38,.16) !important;color:#fecaca !important}
#agentLog [style*="#fffbeb"],#agentLog [style*="#fef3c7"]{background:rgba(245,158,11,.14) !important;color:#fde68a !important}
#agentLog [style*="#f8fafc"],#agentLog [style*="#f1f5f9"]{background:rgba(255,255,255,.05) !important}
#agentLog .mono{color:#e6ebf5 !important}
#agentLog table td,#agentLog table th{color:#dbe3f0}
</style>'''

# ===========================================================================
# v3.14 — ONE GLOBAL APP NAVIGATION, injected into every page (same technique as
# the design system). Before this the site had 5 different nav bars and two
# dead-end pages (/classes, /slugs had none): a newcomer could not build a mental
# model of "where am I / where can I go". Now every page carries the same bar,
# with plain-English labels; internal/advanced pages move under "More".
# Page-specific actions in a page's own old bar are kept; links that merely
# duplicate this global nav are hidden by _navTidy() so there's no double nav.
# ===========================================================================
_APP_NAV = '''<nav id="_appnav" aria-label="Main">
 <a class="_brand" href="/"><svg viewBox="0 0 64 64" fill="none" aria-hidden="true"><defs>
   <linearGradient id="_lgn" x1="6" y1="6" x2="58" y2="58" gradientUnits="userSpaceOnUse">
   <stop stop-color="#6ee7b7"/><stop offset="1" stop-color="#38bdf8"/></linearGradient></defs>
   <polygon points="32,4.5 55.4,18 55.4,45 32,58.5 8.6,45 8.6,18" stroke="url(#_lgn)" stroke-width="4" stroke-linejoin="round"/>
   <path d="M22.5 44.5c-.6-12.4 6.6-19.9 20-21.6 1 12.7-6.2 20.3-20 21.6z" fill="url(#_lgn)" fill-opacity=".25" stroke="url(#_lgn)" stroke-width="3.2" stroke-linejoin="round"/>
   <circle cx="22.5" cy="44.5" r="3.4" fill="url(#_lgn)"/><circle cx="42.5" cy="22.9" r="3.4" fill="url(#_lgn)"/>
  </svg><span>Greater Robotics <b>Lab</b></span></a>
 <div class="_lk">
  <a href="/" data-p="/">Projects</a>
  <a href="/slugs" data-p="/slugs">Data</a>
  <a href="/recordings" data-p="/recordings">Recordings</a>
  <a href="/guide" data-p="/guide">Guide</a>
 </div>
 <div class="_more">
  <button type="button" onclick="_navMore(event)">More &#9662;</button>
  <div class="_menu" id="_navmenu">
   <a href="/classes">&#128444; Browse images</a>
   <a href="/labeling">&#127991; Labeling</a>
   <a href="/rounds">&#128260; Collection rounds</a>
   <a href="/models">&#129504; AI models</a>
   <a href="/users">&#128100; Users &amp; access</a>
   <a href="/roboflow">&#128202; Roboflow</a>
   <a href="/console">&#9881; Advanced console</a>
   <a href="/manual">&#128214; Full documentation</a>
   <a class="_thm" href="#" data-t="light">&#9788; Light pages</a>
  </div>
 </div>
 <div class="_thsw" title="Page colours"><b>Dark</b><a href="#" data-t="light">Light</a></div>
</nav>
<script>
function _navMore(e){ if(e)e.stopPropagation();
 var m=document.getElementById('_navmenu'); if(m)m.classList.toggle('on'); }
document.addEventListener('click',function(){var m=document.getElementById('_navmenu');if(m)m.classList.remove('on');});
// Dark / Light page colours: the choice is the ui_theme cookie, which the server reads on every page
document.addEventListener('click',function(e){var a=e.target&&e.target.closest?e.target.closest('#_appnav [data-t]'):null;
 if(!a)return; e.preventDefault();
 document.cookie='ui_theme='+a.getAttribute('data-t')+'; path=/; max-age=31536000; samesite=lax'; location.reload();});
(function _navInit(){
 // highlight the current section
 var here=location.pathname;
 document.querySelectorAll('#_appnav ._lk a').forEach(function(a){
   var p=a.getAttribute('data-p');
   if(p==='/'? (here==='/'||here.indexOf('/agent/')===0) : here.indexOf(p)===0) a.classList.add('on');
 });
 // plain-English relabelling of internal jargon, wherever it appears in old bars
 var MAP={'slugs':'Datasets','📦 slugs':'📦 Datasets','hub':'Home','🏠 hub':'🏠 Home',
   'annotate':'Labeling guide','🏷️ annotate':'🏷️ Labeling guide','classes':'Browse images',
   '📋 classes':'📋 Browse images','rounds':'Collection rounds','🔄 rounds':'🔄 Collection rounds',
   'manual':'Documentation','📖 manual':'📖 Documentation','morning_report':'Daily report'};
 function _navTidy(){
  var globals=['/','/slugs','/recordings','/guide','/classes','/labeling','/rounds','/models','/users','/console','/manual','/roboflow'];
  document.querySelectorAll('.top,.nav').forEach(function(bar){
    if(bar.id==='_appnav')return;
    var kept=0;
    bar.querySelectorAll('a').forEach(function(a){
      var t=(a.textContent||'').trim();
      Object.keys(MAP).forEach(function(k){ if(t===k||t.replace(/\\s+/g,' ')===k) a.textContent=MAP[k]; });
      var href=a.getAttribute('href')||'';
      try{ var u=new URL(href,location.origin);
        // hide links that only duplicate the global nav (keep page actions)
        if(globals.indexOf(u.pathname)>=0 && !/gallery|Recompute|JSON|back/i.test(t)){ a.style.display='none'; return; }
      }catch(err){}
      kept++;
    });
    if(!kept) bar.style.display='none';   // the whole bar was duplicate nav
  });
 }
 if(document.readyState==='loading') document.addEventListener('DOMContentLoaded',_navTidy); else _navTidy();

 // v3.14.5 — runtime CONTRAST PASS. Legacy pages set text/background colours in
 // their own rules (sometimes !important) and in JS-rendered markup, so no static
 // stylesheet can catch them all. After load, measure each text node's colour
 // against its effective background and lift only what fails (<3.2:1) — dark text
 // on dark goes light, light text on a pale chip goes dark. Bounded and run twice
 // (load + after dynamic content) so it cannot cost noticeable time.
 function _fixContrast(){
   var lum=function(x){x/=255;return x<=0.03928?x/12.92:Math.pow((x+0.055)/1.055,2.4);};
   var L=function(c){return 0.2126*lum(c[0])+0.7152*lum(c[1])+0.0722*lum(c[2]);};
   var parse=function(s){var m=s&&s.match(/rgba?\\((\\d+), (\\d+), (\\d+)(?:, ([\\d.]+))?/);
     return m?{c:[+m[1],+m[2],+m[3]],a:(m[4]!==undefined?+m[4]:1)}:null;};
   var bgOf=function(el){var n=el;while(n&&n.nodeType===1){var b=parse(getComputedStyle(n).backgroundColor);
     if(b&&b.a>0.5)return b.c; n=n.parentElement;} return [11,16,32];};
   var els=document.querySelectorAll('a,button,span,td,th,li,p,h1,h2,h3,h4,label,div,strong,b,code');
   var n=0;
   for(var i=0;i<els.length && n<600;i++){
     var el=els[i];
     if(el.children.length||!el.offsetWidth||!el.offsetHeight)continue;
     var t=(el.textContent||'').trim(); if(!t||t.length>80)continue;
     var cs=getComputedStyle(el); var fg=parse(cs.color); if(!fg)continue;
     var bg=bgOf(el); var l1=L(fg.c), l2=L(bg);
     var ratio=(Math.max(l1,l2)+0.05)/(Math.min(l1,l2)+0.05);
     if(ratio>=3.2)continue;
     // pick the readable direction from the BACKGROUND, keeping a hint of the hue
     el.style.setProperty('color', l2>0.4?'#0b1220':'#dbe6f5', 'important');
     n++;
   }
 }
 var _cpass=function(){ try{_fixContrast();}catch(e){} };
 if(document.readyState==='loading') document.addEventListener('DOMContentLoaded',_cpass); else _cpass();
 setTimeout(_cpass,1800); setTimeout(_cpass,4000);

 // v3.15 — GLOBAL RECORDING INDICATOR. A web page cannot keep recording after you
 // navigate away, so the recorder itself runs in its own small window; this bar is
 // the part that "always exists wherever we are": every page shows the live red
 // dot + timer + Stop while a recording is running, and every page contributes its
 // clicks to the action trace.
 var _RCH=null; try{ _RCH=new BroadcastChannel('grl_rec'); }catch(e){}
 var _rbar=null,_rtimer=null;
 function _recState(){ try{ return JSON.parse(localStorage.getItem('grl_rec')||'{}'); }catch(e){ return {}; } }
 function _recFmt(s){var m=Math.floor(s/60),x=s%60;return (m<10?'0':'')+m+':'+(x<10?'0':'')+x;}
 function _recRender(){
   var st=_recState();
   if(!st.active){ if(_rbar){_rbar.remove();_rbar=null;} if(_rtimer){clearInterval(_rtimer);_rtimer=null;} return; }
   if(!_rbar){
     _rbar=document.createElement('div');
     _rbar.id='_recbar';
     _rbar.style.cssText='position:fixed;left:50%;transform:translateX(-50%);bottom:18px;z-index:100000;'
       +'display:flex;align-items:center;gap:12px;background:rgba(10,15,26,.96);color:#e2e8f4;'
       +'border:1px solid rgba(255,255,255,.18);border-radius:999px;padding:9px 16px;'
       +'box-shadow:0 18px 44px rgba(0,0,0,.55);font:600 13px -apple-system,BlinkMacSystemFont,sans-serif';
     _rbar.innerHTML='<span style="width:10px;height:10px;border-radius:50%;background:#ef4444;'
       +'animation:_rp 1s infinite"></span><span id="_rk"></span>'
       +'<span id="_rt" style="font-family:ui-monospace,Menlo,monospace;color:#34d399"></span>'
       +'<span id="_rs" style="color:#94a3b8;font-weight:500"></span>'
       +'<button id="_rx" style="border:0;background:#dc2626;color:#fff;font-weight:700;'
       +'padding:6px 13px;border-radius:999px;cursor:pointer">&#9632; Stop</button>';
     document.body.appendChild(_rbar);
     if(!document.getElementById('_rpkf')){ var s=document.createElement('style'); s.id='_rpkf';
       s.textContent='@keyframes _rp{50%{opacity:.3}}'; document.head.appendChild(s); }
     document.getElementById('_rx').onclick=function(){
       try{ localStorage.setItem('grl_rec_stop', String(Date.now())); }catch(e){}
       if(_RCH) try{ _RCH.postMessage({type:'stopRequest'}); }catch(e){}
     };
     if(!_rtimer) _rtimer=setInterval(_recRender,500);
   }
   var s2=_recState();
   document.getElementById('_rk').textContent='Recording '+(s2.kind||'');
   document.getElementById('_rt').textContent=_recFmt(Math.floor((Date.now()-(s2.t0||Date.now()))/1000));
   document.getElementById('_rs').textContent=s2.steps?(s2.steps+' step(s)'):'';
 }
 // this page's clicks/keys feed the trace while a recording is active
 document.addEventListener('click',function(e){
   var st=_recState(); if(!st.active||!_RCH)return;
   var el=(e.target&&e.target.closest)?(e.target.closest('button,a,input,select,textarea,[onclick]')||e.target):e.target;
   var lab=((el&&(el.innerText||el.value||(el.getAttribute&&(el.getAttribute('aria-label')||el.getAttribute('placeholder')))))||'').trim().replace(/\\s+/g,' ').slice(0,80);
   var sel=el&&el.tagName?(el.tagName.toLowerCase()+(el.id?('#'+el.id):'')):'';
   try{ _RCH.postMessage({type:'trace',ev:{t:(Date.now()-(st.t0||Date.now()))/1000,type:'click',
     label:lab,sel:sel,page:location.pathname}}); }catch(err){}
 },true);
 window.addEventListener('storage',function(e){ if(e.key==='grl_rec') _recRender(); });
 if(_RCH) _RCH.onmessage=function(e){ if((e.data||{}).type==='state') _recRender(); };
 if(document.readyState==='loading') document.addEventListener('DOMContentLoaded',_recRender); else _recRender();
 setInterval(_recRender,1500);
})();
</script>'''

# v3.0.134: global "signed in as X · Logout" badge, injected before </body> on
# every HTML page (one place). Fills itself from /api/me. Skipped on /login.
_LOGIN_BADGE = (
    '<div id="_authbadge" style="position:fixed;top:8px;right:10px;z-index:99999;'
    'font:12px -apple-system,BlinkMacSystemFont,sans-serif"></div>'
    '<script>(function(){fetch("/api/me",{credentials:"include"})'
    '.then(function(r){return r.json();}).then(function(m){'
    'if(!m||!m.ok)return;var el=document.getElementById("_authbadge");if(!el)return;'
    'var who=m.user||"?";var star=m.is_admin?"\\u2605 ":"";var dot="";'
    'if(m.is_admin&&m.pending_requests>0){dot="<a href=\\"/users\\" title=\\"pending cluster-access requests\\" '
    'style=\\"background:#dc2626;color:#fff;padding:3px 8px;border-radius:20px;text-decoration:none;'
    'font-weight:700;margin-right:6px\\">"+m.pending_requests+" \\u2691</a>";}'
    'el.innerHTML=dot+"<span style=\\"background:#0f172a;color:#fff;padding:4px 10px;'
    'border-radius:20px;box-shadow:0 1px 4px rgba(0,0,0,.25);opacity:.93\\">"+star+who'
    '+" \\u00b7 <a href=\\"/logout\\" style=\\"color:#93c5fd;text-decoration:none\\">Logout</a></span>";'
    '}).catch(function(){});})();</script>'
)


# Page colours, chosen by each user with the Dark / Light switch next to the account badge (the ui_theme
# cookie): "classic", the dark design system above, or "light" (ui_academic.py: white pages, one blue accent,
# serif titles, no emoji or decorative effects). DASH_THEME=light makes light the default for a server.
from . import ui_academic as _UIAC
_THEME_DEFAULT = "light" if (os.environ.get("DASH_THEME") or "").strip().lower() in ("light", "academic") else "classic"
_STATIC_UI = Path(__file__).resolve().parent / "static_ui"
if _STATIC_UI.is_dir():
    app.mount("/static/ui", StaticFiles(directory=str(_STATIC_UI)), name="static_ui")


def _ui_theme(request) -> str:
    v = (request.cookies.get("ui_theme") or "").strip().lower()
    return v if v in ("classic", "light") else _THEME_DEFAULT


# DASH_NO_WARMERS=1 skips the two startup warmers (cluster SSH and /classes thumbnails), for a second
# instance that shares the data directory with the main one.
_NO_WARMERS = os.environ.get("DASH_NO_WARMERS", "") == "1"


@app.on_event("startup")
def _warm_cluster_master():
    """v3.0.99.46: in lab-control mode, eagerly open + keep alive the SSH
    ControlMaster to the cluster so user actions hit a WARM connection (~1-2s)
    instead of a cold password handshake (~15s → felt like 'buttons hang')."""
    if not _CLUSTER_SSH or _NO_WARMERS:
        return
    import threading, time as _t

    def warmer():
        while True:
            try:
                _shell(_ssh_cluster_prefix() + ["true"], timeout=45)
            except Exception:
                pass
            _t.sleep(240)   # ControlPersist=12h; refresh well within it
    threading.Thread(target=warmer, daemon=True,
                     name="cluster_master_warmer").start()
    log.info("[cluster] ControlMaster warmer started")


def _light_page(text, path):
    """Light page colours: rewrite the page's own colours and effects, then add the responsive rules and the
    light navigation bar (the alarms, login badge and stylesheet are added by the caller)."""
    if "_rwd" not in text:
        if "</head>" in text:
            text = text.replace("</head>", _RESPONSIVE_CSS + "</head>", 1)
        else:
            text = _RESPONSIVE_CSS + text
    text = _UIAC.transform_cached(text, path)
    if ('id="_appnav"' not in text and path != "/login"
            and path != "/recorder" and not path.startswith("/r/")):
        _m = re.search(r"<body[^>]*>", text)
        if _m:
            text = text[:_m.end()] + _UIAC.nav_html(_APP_NAV) + text[_m.end():]
    return text


@app.middleware("http")
async def _inject_responsive_css(request: Request, call_next):
    resp = await call_next(request)
    # v3.22: /drive/* proxies the ROBOT's own console pages — pass them through
    # byte-for-byte (no platform CSS/nav/badge, no body buffering).
    if request.url.path.startswith("/drive/"):
        return resp
    ctype = (resp.headers.get("content-type", "") or "").lower()
    if "text/html" not in ctype:
        return resp
    body = b""
    async for chunk in resp.body_iterator:
        body += chunk
    try:
        text = body.decode("utf-8", "replace")
        _light = _ui_theme(request) == "light"
        if _light:
            text = _light_page(text, request.url.path)
        elif "_rwd" not in text:
            # v3.12: inject the design system (_ui) then the responsive tweaks,
            # both right before </head> so they sit AFTER the page's own <style>
            # (design system wins on skin; responsive @media wins on mobile).
            inject = (_UI_CSS if 'id="_ui"' not in text else "") + _RESPONSIVE_CSS
            if "</head>" in text:
                text = text.replace("</head>", inject + "</head>", 1)
            else:
                text = inject + text
        # v3.14: ONE global app nav on every page (not the login/share views), so
        # no page is a dead end and the whole site navigates the same way.
        _p = request.url.path
        if ('id="_appnav"' not in text and _p != "/login"
                and _p != "/recorder" and not _p.startswith("/r/")):
            _m = re.search(r"<body[^>]*>", text)
            if _m:
                text = text[:_m.end()] + _APP_NAV + text[_m.end():]
        # v3.24.3: stale-data alarm above everything else. The cluster->lab sync
        # has twice wedged silently and left the platform serving weeks-old data
        # that looked current; a page that may be lying about its freshness has
        # to say so on the page itself, not in a log nobody reads. Returns ''
        # when the sync is healthy, and is memoised so this costs one stat per
        # 30s, not one per request. Not on the public login page: a visitor who
        # has not signed in sees no data and can do nothing about the sync.
        if 'id="_syncalarm"' not in text and request.url.path != "/login":
            try:
                from . import sync_health as _sh
                _bar = _sh.banner_html()
            except Exception:
                _bar = ""
            if _bar:
                _mb = re.search(r"<body[^>]*>", text)
                if _mb:
                    text = text[:_mb.end()] + _bar + text[_mb.end():]
        # v3.25.0: the same positive-heartbeat check for the round scheduler. On
        # 2026-08-29 the weed loop tripped its stop-loss and stayed paused for six
        # days while every page still looked healthy — a stopped loop and an idle
        # one are indistinguishable unless the page says which it is. Memoised
        # the same way, so this costs one stat per 15s rather than one per request.
        # Not on the public login page either.
        if 'id="_schedalarm"' not in text and request.url.path != "/login":
            try:
                from .brain import scheduler_health as _shs
                _sbar = _shs.banner_html()
            except Exception:
                _sbar = ""
            if _sbar:
                _msb = re.search(r"<body[^>]*>", text)
                if _msb:
                    text = text[:_msb.end()] + _sbar + text[_msb.end():]
        # v3.0.134: login badge on every page except the login page itself.
        if ("_authbadge" not in text and request.url.path != "/login"
                and "</body>" in text):
            text = text.replace("</body>", _LOGIN_BADGE + "</body>", 1)
        if _light and "</head>" in text and 'id="_ac"' not in text:
            text = text.replace("</head>", _UIAC.head_html() + "</head>", 1)
        body = text.encode("utf-8")
    except Exception:
        pass
    headers = dict(resp.headers)
    headers.pop("content-length", None)
    # v3.12.6: never let a phone/browser serve a STALE cached HTML page — that's
    # why UI fixes "didn't show up". HTML is always fresh; static assets aren't
    # touched (this only runs for text/html responses).
    headers["cache-control"] = "no-store, max-age=0"
    return Response(content=body, status_code=resp.status_code, headers=headers)


# v3.0.43.8: pre-warm /classes thumbnail cache on startup in a background
# thread, so the user's first hit lands on a hot cache (otherwise the
# 350-class first-load times out the cloudflare tunnel at ~30s).
@app.on_event("startup")
def _prewarm_classes_cache():
    import threading
    if _NO_WARMERS:
        return
    # v3.0.43.22: uvicorn runs --workers 2, so this startup hook fires in
    # BOTH processes → two prewarm threads racing on the same cache dir
    # (duplicate work + Lustre contention). Guard with an atomic lock file
    # so only the first worker prewarms; the second exits immediately.
    lock_fp = _pool_cache_dir / ".prewarm.lock"
    try:
        _pool_cache_dir.mkdir(parents=True, exist_ok=True)
        # O_CREAT|O_EXCL is atomic across processes on the same node.
        fd = os.open(str(lock_fp), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        # Stale lock (>2h) → take over; else another worker owns prewarm.
        try:
            if time.time() - lock_fp.stat().st_mtime > 7200:
                lock_fp.unlink(missing_ok=True)
                os.close(os.open(str(lock_fp), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            else:
                log.info("[prewarm] another worker owns the lock — skipping")
                return
        except Exception:
            log.info("[prewarm] lock contention — skipping")
            return
    except Exception as e:
        log.debug(f"[prewarm] lock setup failed ({e}) — proceeding anyway")
    def worker():
        try:
            import time as _t
            _t.sleep(8)  # give uvicorn time to start; serve real requests first
            log.info("[prewarm] starting /classes thumb cache warmer")
            # Call _class_summary_landing for every class — same work
            # /classes does, but on a background thread.
            classes = _all_known_classes()
            n_total = len(classes)
            t0 = _t.time()
            n_done = 0
            for cls in classes:
                try:
                    _class_summary_landing(cls)
                    n_done += 1
                    if n_done % 50 == 0:
                        log.info(f"[prewarm] {n_done}/{n_total} done "
                                  f"({_t.time()-t0:.1f}s elapsed)")
                except Exception as e:
                    log.warning(f"[prewarm] {cls}: {e}")
            log.info(f"[prewarm] complete: {n_done}/{n_total} in "
                      f"{_t.time()-t0:.1f}s — /classes is now hot")
        except Exception as e:
            log.warning(f"[prewarm] worker error: {e}")
    threading.Thread(target=worker, daemon=True, name="thumb_prewarm").start()
    log.info("[prewarm] scheduled thumb-cache warmer in background")

# Mount static HTML if present (generated by dashboard_generator.py at boot)
if DOCS_DIR.is_dir():
    app.mount("/dashboard/static", StaticFiles(directory=DOCS_DIR),
              name="dashboard_static")


# ---------- state caching ----------
_state_cache: dict = {"data": None, "ts": 0.0}
STATE_TTL = 60  # seconds


def _build_state() -> dict:
    """Rebuild full state from disk. Cached for STATE_TTL seconds."""
    state: dict = {
        "generated_at": time.time(),
        "registry_path": str(REGISTRY_PATH),
        "totals": {},
        "datasets": [],
        "crop_counts": {},
        "source_counts": {},
        "annotation_counts": {},
        "jobd_runs": [],
        "pyco_history": [],
        "twelve_class_gt": {},
    }
    try:
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
    except Exception as e:
        log.error(f"failed loading registry: {e}")
        return state

    flags = _load_flags()
    state["flags"] = flags

    datasets = reg.get("datasets", {})
    crop_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    annotation_counts: dict[str, int] = {}
    real_slugs = 0
    autolabel_slugs = 0
    downloaded_imgs = 0

    for slug, info in datasets.items():
        if not isinstance(info, dict):
            continue
        ann = info.get("annotation") or info.get("status", "")
        ann_h = annotation_type_human(ann)
        annotation_counts[ann_h] = annotation_counts.get(ann_h, 0) + 1
        src = slug_source(slug)
        source_counts[src] = source_counts.get(src, 0) + 1
        crops = slug_crop(slug, info)
        for c in crops:
            crop_counts[c] = crop_counts.get(c, 0) + 1

        # Real image count: walk local_path and count
        n_imgs = 0
        local = info.get("local_path")
        if local and os.path.isdir(local):
            for root, _, files in os.walk(local):
                for f in files:
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        n_imgs += 1
                # cap walk for huge slugs to keep state build fast
                if n_imgs > 100000:
                    break
        downloaded_imgs += n_imgs
        if "real" in ann_h.lower() or "human" in ann_h.lower():
            real_slugs += 1
        if "AI-labeled" in ann_h:
            autolabel_slugs += 1

        state["datasets"].append({
            "slug": slug,
            "source": src,
            "n_imgs": n_imgs,
            "annotation": ann,
            "annotation_h": ann_h,
            "crops": crops,
            "description": info.get("description") or "",
            "never_train": slug in NEVER_TRAIN,
            "class_names": info.get("class_names") or [],
            "flag": flags.get(slug, {}).get("flag"),
            "flag_reason": flags.get(slug, {}).get("reason", ""),
            "has_local_data": bool(info.get("local_path")
                                   and os.path.isdir(info.get("local_path") or "")),
        })

    state["datasets"].sort(key=lambda d: -d["n_imgs"])
    state["totals"] = {
        "slugs": len(datasets),
        "real_bbox_slugs": real_slugs,
        "autolabel_slugs": autolabel_slugs,
        "downloaded_imgs": downloaded_imgs,
    }
    state["crop_counts"] = crop_counts
    state["source_counts"] = source_counts
    state["annotation_counts"] = annotation_counts

    # Latest pycocotools eval
    import glob
    for p in sorted(glob.glob(str(PYCOCO_GLOB / "*pycoco*summary.json")),
                    key=os.path.getmtime):
        try:
            with open(p) as f:
                d = json.load(f)
            label = Path(p).stem.replace("_pycoco_summary", "").replace("v3_0_29_", "")
            state["pyco_history"].append({
                "label": label,
                "mAP50_95": float(d.get("mAP50_95", 0)),
                "mAP50": float(d.get("mAP50", 0)),
                "mtime": os.path.getmtime(p),
            })
        except Exception:
            pass

    # Rich per-result metadata (training context + per-class AP)
    state["result_metas"] = []
    for p in sorted((PYCOCO_GLOB).glob("*pycoco*meta.json"),
                    key=lambda x: x.stat().st_mtime):
        try:
            state["result_metas"].append(json.loads(p.read_text()))
        except Exception:
            pass

    # Per-Job-D run summaries
    if JOBD_DIR.is_dir():
        for p in sorted(JOBD_DIR.glob("*.json")):
            try:
                with open(p) as f:
                    state["jobd_runs"].append(json.load(f))
            except Exception:
                pass

    return state


def get_state() -> dict:
    now = time.time()
    if _state_cache["data"] is None or (now - _state_cache["ts"]) > STATE_TTL:
        log.info("[state] rebuilding from disk")
        _state_cache["data"] = _build_state()
        _state_cache["ts"] = now
    return _state_cache["data"]


# ---------- image rendering ----------

def parse_yolo_labels(label_path: Path):
    out = []
    try:
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                cid = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
            except ValueError:
                continue
            out.append((cid, [cx, cy, bw, bh]))
    except Exception:
        pass
    return out


def find_label_for_image(img_path: Path, ds_root: Path) -> Optional[Path]:
    stem = img_path.stem
    if "images" in img_path.parts:
        cand = Path(str(img_path).replace("/images/", "/labels/")).with_suffix(".txt")
        if cand.exists():
            return cand
    same = img_path.with_suffix(".txt")
    if same.exists():
        return same
    for parent in img_path.parents:
        cand = parent / "labels" / (stem + ".txt")
        if cand.exists():
            return cand
        if parent == ds_root:
            break
    return None


def find_image_in_slug(slug: str, filename: str) -> Optional[tuple[Path, Path]]:
    """Return (img_path, slug_local_root) — searches the slug's local_path tree."""
    state = get_state()
    info = next((d for d in state["datasets"] if d["slug"] == slug), None)
    if info is None:
        return None
    try:
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
        local = reg["datasets"][slug].get("local_path")
    except Exception:
        return None
    if not local or not os.path.isdir(local):
        return None
    local_p = Path(local)

    # Disallow path traversal
    if "/" in filename or ".." in filename or filename.startswith("."):
        return None

    # Try common subpaths first
    candidates = list(local_p.rglob(filename))
    # Limit search depth for huge slugs
    if not candidates:
        return None
    return candidates[0], local_p


def render_with_bbox(img_path: Path, label_path: Optional[Path],
                     out_path: Path, slug: str, max_width: int = 600,
                     class_names: list[str] = ()) -> bool:
    """Render image with bboxes drawn, save JPEG."""
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return False
    h, w = img.shape[:2]

    if label_path is not None:
        # Color: real-bbox slug → green, autolabel → orange, never_train → red
        is_never_train = slug in NEVER_TRAIN
        if is_never_train:
            box_color = (0, 0, 220)  # red (BGR)
        else:
            # need annotation to decide green/orange
            try:
                with open(REGISTRY_PATH) as f:
                    reg = json.load(f)
                ann = reg["datasets"][slug].get("annotation") or ""
            except Exception:
                ann = ""
            if ann == "yolo_autolabel":
                box_color = (0, 140, 240)  # orange
            else:
                box_color = (0, 200, 0)    # green

        for cid, (cx, cy, bw, bh) in parse_yolo_labels(label_path):
            x1 = int(max(0, (cx - bw / 2) * w))
            y1 = int(max(0, (cy - bh / 2) * h))
            x2 = int(min(w, (cx + bw / 2) * w))
            y2 = int(min(h, (cy + bh / 2) * h))
            cv2.rectangle(img, (x1, y1), (x2, y2), box_color, max(2, w // 250))
            lbl_str = class_names[cid] if 0 <= cid < len(class_names) else f"cls{cid}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(img, lbl_str, (x1, max(15, y1 - 6)), font,
                        max(0.4, w / 1200), box_color, max(1, w // 600),
                        cv2.LINE_AA)

    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (max_width, int(h * scale)),
                          interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return True


# ---------- endpoints ----------

@app.get("/healthz")
def healthz():
    return {"ok": True, "repo": str(REPO), "ts": time.time()}


@app.get("/api/db_status")
def api_db_status():
    """MongoDB migration Phase 1 probe. Reports whether tools.db has a live
    Mongo connection or is serving from the JSON fallback. Never raises."""
    try:
        from . import db as _db
        info = _db.ping()
        info["backend"] = "mongo" if info.get("available") else "json-fallback"
        # Cross-check: does get_registry actually return data via the live path?
        reg = _db.get_registry()
        info["registry_datasets"] = len(reg.get("datasets", {}))
        return info
    except Exception as e:
        return {"available": False, "backend": "json-fallback",
                "error": f"db module error: {e}"}


@app.get("/api/domains")
def api_domains():
    """v3.0.82 multi-domain: list dataset-collection-agent domains + per-domain
    slug counts. Each domain is one collection agent (weed is the first; future
    pest/crop-disease agents appear here with no schema change). Never raises."""
    try:
        from . import db as _db
        domains = _db.get_domains()
        out = []
        for d in domains:
            dom_id = d.get("_id")
            out.append({
                "domain": dom_id,
                "display_name": d.get("display_name", dom_id),
                "icon": d.get("icon") or "",
                "icon_url": _project_icon_url(d.get("_id")),
                "taxonomy": d.get("taxonomy"),
                "status": d.get("status"),
                "target_metric": d.get("target_metric"),
                "n_slugs": len(_db.list_slugs(domain=dom_id)),
            })
        return {"available": _db.available(), "n_domains": len(out),
                "domains": out}
    except Exception as e:
        return {"available": False, "n_domains": 0, "domains": [],
                "error": f"db module error: {e}"}


# ---------- flag API: user-driven REQ-3 feedback loop ----------

def _load_flags() -> dict:
    if FLAGS_PATH.exists():
        try:
            return json.loads(FLAGS_PATH.read_text())
        except Exception:
            return {}
    return {}


def _save_flags(flags: dict) -> None:
    tmp = FLAGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(flags, indent=1))
    os.replace(tmp, FLAGS_PATH)


@app.get("/api/flags")
def api_flags():
    """Return the full flag state.
    {slug: {flag: "garbage"|"good"|"unsure", reason: str, ts: float}, ...}"""
    return _load_flags()


@app.post("/api/flag/{slug}")
def api_set_flag(slug: str, body: dict = Body(default=None)):
    """Mark a dataset slug. Persists to dataset_flags.json on cluster.
    mega_trainer.py reads this file at merge time and skips garbage slugs."""
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    if body is None:
        body = {}
    flag = (body.get("flag") or "").strip()
    reason = (body.get("reason") or "")[:500]
    if flag not in ("garbage", "good", "unsure", "clear"):
        raise HTTPException(400, "flag must be one of: garbage/good/unsure/clear")
    flags = _load_flags()
    if flag == "clear":
        flags.pop(slug, None)
        action = "cleared"
    else:
        flags[slug] = {
            "flag": flag,
            "reason": reason,
            "ts": time.time(),
            "ts_human": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        }
        action = f"set to {flag}"
    _save_flags(flags)
    log.info(f"[flag] {slug} {action}: {reason[:80]}")
    # invalidate state cache so next /api/state reflects the flag
    _state_cache["data"] = None
    return {"ok": True, "slug": slug, "action": action,
            "current": flags.get(slug)}


@app.get("/", response_class=HTMLResponse)
def root():
    """v3.0.100 — Agent Launcher (clean entry page).

    Big "Weed Detection" agent card + a "+" to create new domain agents.
    Pure presentation; links to /agent/weed (mission control) and /console
    (classic advanced view). NO backend logic touched. English-only UI.

    v3.0.107: data-driven — built-in Weed card + any domains created via the
    "+" (db.create_domain → COLL_DOMAINS) render automatically."""
    _extra = ""
    _weed_icon = "&#127806;"
    try:
        import html as _htmlmod
        _esc = _htmlmod.escape
        from . import db as _db
        for _d in (_db.get_domains() or []):
            _did = str(_d.get("_id") or "")
            if _did == "weed":
                _weed_icon = _project_icon_html(_d, "&#127806;")
            if not _did or _did == "weed":
                continue
            _nm = _esc(str(_d.get("display_name") or _did))
            _own = _esc(str(_d.get("owner") or ""))
            _fld = _esc(str(_d.get("research_field") or ""))
            _nag = len(_d.get("agents") or [])
            _desc = (f'{_fld} &middot; ' if _fld else '') + (
                f'{_nag} agent' + ('s' if _nag != 1 else '') if _nag
                else 'dataset workspace (no agents yet)')
            _badge = (f'<div class="badge" style="background:#1e293b;color:#93c5fd;'
                      f'border-color:#334155">owner: {_own}</div>' if _own else '')
            _extra += (
                f'<a class="agent" data-owner="{_own}" href="/agent/{_esc(_did)}">'
                f'<div class="ic">{_project_icon_html(_d)}</div><div class="nm">{_nm}</div>'
                f'<div class="ds">{_desc}</div>{_badge}</a>')
    except Exception:
        _extra = ""
    html = '''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Agent Launcher</title>
<style>
 *{box-sizing:border-box}
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:0;
   background:#f5f7fb;color:#0f1b2d;min-height:100vh}
 .top{background:#0b1220;padding:11px 18px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
 .top .brand2{color:#fff;font-weight:800;font-size:15px;letter-spacing:-.01em;margin-right:8px}
 .top .brand2 .dot{color:#34d399}
 .top a{display:inline-block;text-decoration:none;font-size:13px;padding:7px 12px;border-radius:9px;
   background:rgba(255,255,255,.06);color:#cdd9ef}
 .top a:hover{background:rgba(255,255,255,.13);color:#fff}
 .hero{padding:2.4rem 2rem 3rem;text-align:center;color:#fff;
   background:linear-gradient(120deg,#0b1220,#12203a 55%,#0e2b33)}
 .hero .eyebrow{font-size:11.5px;letter-spacing:2.5px;text-transform:uppercase;color:#6ee7b7;font-weight:700;margin-bottom:10px}
 .hero h1{font-size:32px;margin:0 0 10px;font-weight:800;letter-spacing:-.02em}
 .hero .tag{color:#c7d5ee;font-size:15px;max-width:600px;margin:0 auto;line-height:1.6}
 .wrap{max-width:1000px;margin:0 auto;padding:0 20px 40px}
 .toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:18px 0 22px;position:relative;z-index:2}
 .toolbar .spacer{flex:1}
 .ftab{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.14);color:#c7d0de;font-size:13px;font-weight:600;
   padding:8px 15px;border-radius:999px;cursor:pointer}
 .ftab.on{background:#059669;border-color:#059669;color:#fff}
 .agents{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:18px}
 .agent{background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.10);border-radius:16px;padding:22px;text-decoration:none;
   color:#e2e8f4;transition:.16s;display:block;box-shadow:0 6px 22px rgba(0,0,0,.34),inset 0 1px 0 rgba(255,255,255,.05);
   -webkit-backdrop-filter:blur(10px);backdrop-filter:blur(10px)}
 .agent:hover{transform:translateY(-3px);border-color:rgba(16,185,129,.4);box-shadow:0 18px 46px -14px rgba(0,0,0,.6),0 0 0 1px rgba(16,185,129,.14)}
 .agent .ic{font-size:34px;margin-bottom:12px}
 .agent .nm{font-size:18px;font-weight:750;margin-bottom:6px;letter-spacing:-.01em;color:#f2f6fc}
 .agent .ds{font-size:13px;color:#aab4c6;line-height:1.5}
 .agent .badge{display:inline-block;margin-top:14px;font-size:11px;padding:3px 11px;border-radius:999px;
   background:rgba(16,185,129,.16);color:#5eead4;border:1px solid rgba(16,185,129,.35);font-weight:700}
 .agent.add{border-style:dashed;border-color:rgba(255,255,255,.18);display:flex;flex-direction:column;align-items:center;
   justify-content:center;text-align:center;color:#aab4c6;cursor:pointer;background:rgba(255,255,255,.02);min-height:180px}
 .agent.add .plus{font-size:40px;line-height:1;margin-bottom:8px;color:#10b981}
 .agent.add:hover{border-color:rgba(16,185,129,.5);background:rgba(16,185,129,.06);color:#e2e8f4}
 #createPanel{display:none;margin-top:22px;background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.10);border-radius:16px;
   padding:22px;box-shadow:0 6px 22px rgba(0,0,0,.34);-webkit-backdrop-filter:blur(10px);backdrop-filter:blur(10px)}
 #createPanel h3{margin:0 0 6px;font-size:17px}
 #createPanel p.h{margin:0 0 14px;font-size:12.5px;color:#8a96ab}
 #createPanel label{display:block;font-size:12px;color:#c7d0de;margin:13px 0 5px;font-weight:600}
 #createPanel input,#createPanel select,#createPanel textarea{width:100%;padding:10px 12px;border-radius:10px;
   border:1px solid rgba(255,255,255,.16);background:rgba(255,255,255,.05);color:#eaf0f8;font-size:14px}
 .row2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
 .btn{margin-top:16px;width:100%;padding:12px;border:0;border-radius:10px;background:#059669;color:#fff;
   font-size:14px;font-weight:700;cursor:pointer}
 .note{font-size:12px;color:#8a96ab;margin-top:11px;text-align:center;line-height:1.5}
 .foot{margin-top:44px;color:#8a96ab;font-size:12px;text-align:center}
 .foot a{color:#8ecbff}
 /* v3.14 newcomer main line */
 .start{background:linear-gradient(135deg,rgba(16,185,129,.12),rgba(37,99,235,.10));
   border:1px solid rgba(16,185,129,.28);border-radius:16px;padding:16px 18px;margin:18px 0 6px}
 .sh-head{display:flex;align-items:center;justify-content:space-between;font-size:14.5px;color:#eaf3ff;margin-bottom:12px}
 .sh-x{background:transparent;border:0;color:#9fb0c7;font-size:20px;cursor:pointer;line-height:1;padding:0 4px}
 .steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
 .step{display:flex;gap:10px;align-items:flex-start}
 .step .n{flex:0 0 24px;height:24px;border-radius:50%;background:#059669;color:#fff;font-weight:700;
   font-size:12.5px;display:flex;align-items:center;justify-content:center;margin-top:1px}
 .step b{display:block;font-size:13.5px;color:#f2f6fc;margin-bottom:2px}
 .step span{font-size:12.5px;color:#aab4c6;line-height:1.5}
 .sh-cta{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}
 .sh-cta .go{background:#059669;color:#fff;font-weight:700;font-size:13px;padding:9px 16px;border-radius:10px;text-decoration:none}
 .sh-cta .go2{background:rgba(255,255,255,.07);color:#c7d3e8;font-weight:600;font-size:13px;
   padding:9px 16px;border-radius:10px;text-decoration:none;border:1px solid rgba(255,255,255,.16)}
 @media(max-width:640px){.hero{padding:1.7rem 1rem 2.4rem}.hero h1{font-size:25px}.wrap{padding:0 14px 30px}.toolbar{margin-top:14px}}
</style></head><body>
 <div class="top">
   <span class="brand2">Greater Robotics <span class="dot">Lab</span></span>
   <a href="/guide">&#128075; Guide</a><a href="/recordings">&#127909; Recordings</a><a href="/users">&#128100; Users</a><a href="/models">&#129504; Models</a><a href="/console">&#9881; Console</a><a href="/manual">&#128214; Docs</a>
 </div>
 <div class="hero">
   <div class="eyebrow">Greater Robotics Lab</div>
   <h1>Research Projects</h1>
   <div class="tag">A platform for any research field: create a <b>project</b>, upload datasets of any
     kind (images, video, sensor, &hellip;), and add <b>agents</b> to collect, filter, label, or train
     &mdash; any number, any mix, or none.</div>
 </div>
 <div class="wrap">
 <div class="start" id="startHere">
   <div class="sh-head"><b>&#128075; New here? It works in three steps</b>
     <button class="sh-x" onclick="shHide()" title="Hide this">&times;</button></div>
   <div class="steps">
     <div class="step"><span class="n">1</span><div><b>Open or create a project</b>
       <span>A project is your workspace. Pick one below, or make a new one for any research field.</span></div></div>
     <div class="step"><span class="n">2</span><div><b>Upload your data &amp; ask questions</b>
       <span>Drop in images, video or sensor files &mdash; then just ask in plain words. The AI writes the analysis code, runs it, and shows the charts.</span></div></div>
     <div class="step"><span class="n">3</span><div><b>Record, share, and train</b>
       <span>Record your screen or voice for a teammate, share a link, review labels, and train a model on the cluster.</span></div></div>
   </div>
   <div class="sh-cta"><a class="go" href="/guide">Read the 2-minute guide &rarr;</a>
     <a class="go2" href="/recordings">&#127909; Try recording</a></div>
 </div>
 <div class="toolbar">
   <button id="f-all" class="ftab on" onclick="filterProj('all')">All projects</button>
   <button id="f-mine" class="ftab" onclick="filterProj('mine')">My projects</button>
   <span class="spacer"></span>
 </div>
 <div class="agents">
   <a class="agent" data-owner="" href="/agent/weed">
     <div class="ic">__WEED_ICON__</div>
     <div class="nm">Weed Detection</div>
     <div class="ds">Harvests weed &amp; crop imagery, human-reviews labels, and trains detection
       models toward field-ready accuracy.</div>
     <div class="badge">&#9679; Active</div>
   </a>
   __EXTRA_AGENTS__
   <div class="agent add" onclick="var p=document.getElementById('createPanel');p.style.display='block';p.scrollIntoView({behavior:'smooth'})">
     <div class="plus">+</div>
     <div class="nm">New Project</div>
     <div class="ds">Create a project for any research domain &mdash; upload data, add agents later.</div>
   </div>
 </div>
 <div id="mine-empty" style="display:none;color:#64748b;font-size:13px;margin-top:16px;text-align:center">You don&rsquo;t own any projects yet &mdash; click <b>New Project</b> to start one.</div>
 <div id="createPanel">
   <h3>Create a new project</h3>
   <p class="h">A project is a research workspace (any field, any data type). Upload datasets and add agents (collect / filter / label / train) any time &mdash; or none at all.</p>

   <div style="background:rgba(16,185,129,.07);border:1px solid rgba(16,185,129,.22);border-radius:12px;padding:14px;margin-bottom:16px">
     <label style="font-weight:600">&#10024; Describe what you want &mdash; we&rsquo;ll propose a setup</label>
     <p class="h" style="margin:.25rem 0 .5rem">Plain language, e.g. &ldquo;collect drone images of coral reefs and train a model to spot bleaching&rdquo;. We suggest a project + agents you can build in one click or edit first.</p>
     <textarea id="intent" rows="3" placeholder="Describe your research data + goal in a sentence or two&hellip;" style="width:100%;box-sizing:border-box;padding:9px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px;font-family:inherit;resize:vertical"></textarea>
     <div style="margin-top:8px;display:flex;gap:8px;flex-wrap:wrap;align-items:center">
       <button class="btn" id="planBtn" onclick="suggestPlan()" style="width:auto;margin-top:0">&#10024; Suggest a setup</button>
       <button class="btn" id="micBtn" onclick="toggleVoice()" style="width:auto;margin-top:0;display:none;background:#eef2ff;color:#2563eb" title="Speak your description (English)">&#127908; Speak</button>
       <span class="h" id="planMsg"></span>
     </div>
     <div id="planOut" style="display:none;margin-top:12px;border-top:1px solid #dbeafe;padding-top:12px"></div>
   </div>

   <label>Project name</label>
   <input id="agName" placeholder="e.g. Crop Disease, Warehouse Robot, Coral Reef Survey">
   <label>Research field <span style="color:#94a3b8;font-weight:400">(free text, any domain)</span></label>
   <input id="agField" placeholder="e.g. agriculture, robotics, marine biology, materials science">
   <label>Data types this project will hold</label>
   <div style="display:flex;gap:14px;flex-wrap:wrap;margin:4px 0 12px;font-size:13px">
     <label style="font-weight:400"><input type="checkbox" class="agMod" value="image" checked> Image</label>
     <label style="font-weight:400"><input type="checkbox" class="agMod" value="video"> Video</label>
     <label style="font-weight:400"><input type="checkbox" class="agMod" value="sensor"> Sensor (GPS/IMU/LiDAR)</label>
     <label style="font-weight:400"><input type="checkbox" class="agMod" value="pointcloud"> Point cloud</label>
     <label style="font-weight:400"><input type="checkbox" class="agMod" value="audio"> Audio</label>
     <label style="font-weight:400"><input type="checkbox" class="agMod" value="text"> Text</label>
   </div>
   <button class="btn" id="createBtn" onclick="createAgent()">Create project</button>
   <div class="note" id="createNote">Creates an empty research workspace. Upload datasets right away, and add agents (collect / filter / label / train) whenever you want &mdash; any number, any mix, or none.</div>
 </div>
 <div class="foot">Lab server &middot; MongoDB &middot; cluster GPU compute &nbsp;|&nbsp; <a href="/console">Advanced console &rarr;</a></div>
 </div>
 <script>
  // v3.14: the "new here?" main line — dismissible, remembered per browser
  function shHide(){ var e=document.getElementById('startHere'); if(e)e.style.display='none';
    try{ localStorage.setItem('sh_hidden','1'); }catch(err){} }
  (function(){ try{ if(localStorage.getItem('sh_hidden')==='1'){ var e=document.getElementById('startHere'); if(e)e.style.display='none'; } }catch(err){} })();
  async function filterProj(mode){
    document.getElementById('f-all').className='ftab'+(mode==='all'?' on':'');
    document.getElementById('f-mine').className='ftab'+(mode==='mine'?' on':'');
    var me={};try{me=await (await fetch('/api/me',{credentials:'include'})).json();}catch(e){}
    var any=false;
    document.querySelectorAll('.agent').forEach(function(c){
      if(c.classList.contains('add'))return;
      if(mode==='all'){c.style.display='block';return;}
      var o=c.getAttribute('data-owner')||'';
      var mine=(o&&me&&o===me.user);c.style.display=mine?'block':'none';if(mine)any=true;
    });
    var e=document.getElementById('mine-empty');
    if(e)e.style.display=(mode==='mine'&&!any)?'block':'none';
  }
  function _esc(s){return String(s==null?'':s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];});}
  var LASTPLAN=null;
  // V3: voice input via the browser Web Speech API (English, on-device). Feature-
  // detected — the mic button only appears where the browser supports it.
  var _SR=window.SpeechRecognition||window.webkitSpeechRecognition, _rec=null, _listening=false;
  var _canRec=(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia&&window.MediaRecorder);
  (function(){ if(_SR||_canRec){var b=document.getElementById('micBtn'); if(b)b.style.display='inline-block';} })();
  function _say(t){ try{ if(window.speechSynthesis){var u=new SpeechSynthesisUtterance(t);u.lang='en-US';window.speechSynthesis.speak(u);} }catch(e){} }
  // v3.0.169: prefer self-hosted Whisper (record -> server transcribe, accurate);
  // fall back to the browser's live Web Speech.
  var _imr=null,_imrChunks=[],_imrOn=false;
  var _imrBase='',_imrSeq=0,_imrTimer=null,_imrBusy=false,_imrSent=0;
  async function toggleVoice(){
    var btn=document.getElementById('micBtn'), msg=document.getElementById('planMsg'), ta=document.getElementById('intent');
    // v3.1.7: PROGRESSIVE Whisper — every ~2.8s the audio-so-far goes to the
    // self-hosted Whisper and the text appears WHILE you speak (works on iPhone,
    // where the old browser live-caption API fought the recorder and died silently).
    if(!_canRec){ return toggleVoiceWS(); }
    if(_imrOn&&_imr){ _imr.stop(); return; }
    try{
      var stream=await navigator.mediaDevices.getUserMedia({audio:true});
      _imr=new MediaRecorder(stream); _imrChunks=[]; _imrBase=ta.value?ta.value.trim()+' ':'';_imrSeq++;var myGen=_imrSeq;_imrSent=0;_imrBusy=false;
      _imr.ondataavailable=function(e){if(e.data&&e.data.size)_imrChunks.push(e.data);};
      _imrTimer=setInterval(async function(){
        if(!_imrOn||_imrBusy||_imrChunks.length<=_imrSent)return;
        _imrBusy=true;var sent=_imrChunks.length;
        try{var d=await (await fetch('/api/voice/transcribe',{method:'POST',credentials:'include',headers:{'Content-Type':'application/octet-stream'},body:new Blob(_imrChunks.slice(0),{type:'audio/webm'})})).json();
          if(_imrOn&&myGen===_imrSeq&&d&&d.ok&&(d.text||'').trim()){ta.value=_imrBase+d.text.trim();_imrSent=sent;msg.textContent='\\ud83c\\udf99 listening\\u2026 live Whisper preview \\u2014 click Stop to finish';}
        }catch(e){}
        _imrBusy=false;
      },2800);
      _imr.onstart=function(){_imrOn=true;btn.innerHTML='\\u23f9 Stop';btn.style.background='#fee2e2';btn.style.color='#b91c1c';msg.textContent='\\ud83c\\udf99 recording\\u2026 words appear as Whisper hears you; click Stop to finish';};
      _imr.onstop=async function(){_imrOn=false;clearInterval(_imrTimer);btn.innerHTML='\\ud83c\\udf99 Speak';btn.style.background='#eef2ff';btn.style.color='#2563eb';msg.textContent='\\u23f3 final Whisper pass\\u2026';
        try{stream.getTracks().forEach(function(t){t.stop();});}catch(e){}
        try{var d=await (await fetch('/api/voice/transcribe',{method:'POST',credentials:'include',headers:{'Content-Type':'application/octet-stream'},body:new Blob(_imrChunks,{type:'audio/webm'})})).json();
          if(d&&d.ok&&(d.text||'').trim()){ta.value=_imrBase+d.text.trim();msg.innerHTML='\\u2705 transcribed \\u2014 review, then Suggest a setup';}
          else{msg.textContent='didn\\u2019t catch that \\u2014 try again';}}catch(e){msg.textContent='\\u274c '+e;}
      };
      _imr.start(1000);
    }catch(e){ toggleVoiceWS(); }
  }
  function toggleVoiceWS(){
    if(!_SR){return;}
    var btn=document.getElementById('micBtn'), msg=document.getElementById('planMsg'), ta=document.getElementById('intent');
    if(_listening&&_rec){ _rec.stop(); return; }
    _rec=new _SR(); _rec.lang='en-US'; _rec.interimResults=true; _rec.continuous=false;
    var base=ta.value?ta.value.trim()+' ':'', finalT='';
    _rec.onstart=function(){_listening=true;btn.innerHTML='\\u23f9 Stop';btn.style.background='#fee2e2';btn.style.color='#b91c1c';msg.textContent='\\ud83c\\udf99 listening\\u2026 speak your description';};
    _rec.onerror=function(e){msg.textContent='\\u274c mic: '+(e.error||'error')+(e.error==='not-allowed'?' (allow microphone access)':'');};
    _rec.onresult=function(ev){var interim='';for(var i=ev.resultIndex;i<ev.results.length;i++){var r=ev.results[i];if(r.isFinal)finalT+=r[0].transcript;else interim+=r[0].transcript;}ta.value=base+finalT+interim;};
    _rec.onend=function(){_listening=false;btn.innerHTML='\\ud83c\\udf99 Speak';btn.style.background='#eef2ff';btn.style.color='#2563eb';
      var said=(finalT||ta.value||'').trim();
      if(said){msg.innerHTML='\\u2705 heard \\u2014 review the text, then Suggest a setup';_say('I heard: '+said+'. Please review, then click suggest a setup.');}
      else{msg.textContent='didn\\u2019t catch that \\u2014 try again';}
    };
    try{_rec.start();}catch(e){msg.textContent='\\u274c '+e;}
  }
  async function suggestPlan(){
    var desc=(document.getElementById('intent').value||'').trim();
    var msg=document.getElementById('planMsg'), out=document.getElementById('planOut'), btn=document.getElementById('planBtn');
    if(!desc){msg.textContent='Type a sentence describing what you want.';return;}
    btn.disabled=true;msg.textContent='\\u23f3 thinking\\u2026';
    try{
      var d=await (await fetch('/api/agent/plan',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({description:desc})})).json();
      btn.disabled=false;
      if(!d||!d.ok){msg.textContent='\\u274c '+((d&&(d.detail||d.note))||'could not plan');return;}
      LASTPLAN=d.plan;
      msg.innerHTML=(d.source==='ai')?('\\u2705 proposed by '+_esc(d.model||'AI')):'\\u2728 suggested from keywords (no AI configured)';
      var p=d.plan;
      var qhtml=(d.questions||[]).map(function(q){return '<li>'+_esc(q)+'</li>';}).join('');
      var ahtml=(p.agents||[]).map(function(a){return '<span style="display:inline-block;background:#e0ecff;color:#1e40af;font-size:11px;font-weight:600;padding:2px 9px;border-radius:20px;margin:2px 2px 0 0">'+_esc(a.name||a.type)+'</span>';}).join(' ')||'none';
      out.style.display='block';
      out.innerHTML=
        (d.source!=='ai'?'<div class="h" style="color:#92740a;margin-bottom:8px">'+_esc(d.note||'')+'</div>':'')+
        '<div style="font-size:13px;line-height:1.7">'+
          '<b>Proposed project:</b> '+_esc(p.name)+'<br>'+
          '<b>Field:</b> '+(_esc(p.research_field)||'<span class="h">(you fill in)</span>')+'<br>'+
          '<b>Data types:</b> '+_esc((p.modality||[]).join(', '))+'<br>'+
          '<b>Agents:</b> '+ahtml+
        '</div>'+
        (qhtml?('<div style="margin-top:10px"><div class="h">A few things to refine (optional):</div><ul style="margin:.3rem 0 0;padding-left:1.1rem;font-size:12px;color:#475569">'+qhtml+'</ul></div>'):'')+
        '<div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap">'+
          '<button class="btn" style="width:auto;margin-top:0" onclick="buildFromPlan()">&#9889; Build it now</button>'+
          '<button class="btn" style="width:auto;margin-top:0;background:#eef2ff;color:#2563eb" onclick="prefillForm()">Edit in the form below</button>'+
        '</div>'+
        '<div class="note" id="buildNote"></div>';
    }catch(e){btn.disabled=false;msg.textContent='\\u274c '+e;}
  }
  function prefillForm(){
    if(!LASTPLAN)return;
    document.getElementById('agName').value=LASTPLAN.name||'';
    document.getElementById('agField').value=LASTPLAN.research_field||'';
    var mods=LASTPLAN.modality||['image'];
    document.querySelectorAll('.agMod').forEach(function(c){c.checked=mods.indexOf(c.value)>=0;});
    document.getElementById('agName').scrollIntoView({behavior:'smooth',block:'center'});
    document.getElementById('createNote').textContent='Pre-filled from your description \\u2014 tweak and click Create. (Add the suggested agents from the project page after.)';
  }
  async function buildFromPlan(){
    if(!LASTPLAN)return;
    var bn=document.getElementById('buildNote');
    bn.textContent='\\u23f3 creating project\\u2026';
    try{
      var cr=await (await fetch('/api/agent/create',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:LASTPLAN.name,modality:LASTPLAN.modality,research_field:LASTPLAN.research_field})})).json();
      if(!cr||!cr.ok){bn.textContent='\\u274c '+((cr&&cr.detail)||'create failed');return;}
      var dom=cr.domain, agents=LASTPLAN.agents||[], made=0;
      for(var i=0;i<agents.length;i++){
        bn.textContent='\\u23f3 adding agent '+(i+1)+'/'+agents.length+'\\u2026';
        try{var ar=await (await fetch('/api/project/agent/add',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({project:dom,type:agents[i].type,name:agents[i].name,model:agents[i].model||'auto'})})).json();if(ar&&ar.ok)made++;}catch(e){}
      }
      bn.textContent='\\u2705 built project + '+made+' agent(s). Opening\\u2026';
      setTimeout(function(){location.href='/agent/'+dom;},900);
    }catch(e){bn.textContent='\\u274c '+e;}
  }
  function createAgent(){
    var name=(document.getElementById('agName').value||'').trim();
    var note=document.getElementById('createNote'), btn=document.getElementById('createBtn');
    if(!name){note.textContent='Please enter a project name.';return;}
    var mods=Array.prototype.slice.call(document.querySelectorAll('.agMod:checked')).map(function(c){return c.value;});
    if(!mods.length){note.textContent='Pick at least one data type.';return;}
    btn.disabled=true;note.textContent='\\u23f3 Creating\\u2026';
    fetch('/api/agent/create',{method:'POST',credentials:'include',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({name:name,modality:mods,
        research_field:(document.getElementById('agField').value||'').trim()})})
     .then(function(r){return r.json().then(function(j){return {ok:r.ok,j:j};});})
     .then(function(res){
        if(res.ok&&res.j.ok){note.textContent='\\u2705 Created \"'+res.j.display_name+'\". Opening\\u2026';setTimeout(function(){location.href='/agent/'+res.j.domain;},800);}
        else{note.textContent='\\u274c '+((res.j&&res.j.detail)||'Create failed');btn.disabled=false;}
     })
     .catch(function(e){note.textContent='\\u274c Error: '+e;btn.disabled=false;});
  }
 </script>
</body></html>'''
    return HTMLResponse(html.replace("__EXTRA_AGENTS__", _extra)
                        .replace("__WEED_ICON__", _weed_icon))


@app.get("/agent/weed", response_class=HTMLResponse)
def agent_weed():
    """v3.0.100 — Mission Control for the Weed Detection agent.

    Clean overview: pipeline strip + the two agents (Collector / Trainer) +
    quick links to existing data / review / results pages + advanced console.
    Pure presentation linking to existing routes; NO backend logic touched.
    Live cluster status pulled from the existing /api/cluster_status. English.

    v3.0.158 — UNIFIED: weed now renders the SAME generic project page as every
    other project (Harry: drop the /agent/weed vs /agent/{id} split). The bespoke
    mission-control template below is superseded and kept dormant after the return."""
    return agent_generic("weed")
    return HTMLResponse('''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Weed Detection &mdash; Mission Control</title>
<style>
 *{box-sizing:border-box}
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:0;
   background:#f2f4f8;color:#1a1a1d;padding:0 0 48px}
 .top{background:#fff;border-bottom:1px solid #e3e7ef;padding:14px 22px;display:flex;align-items:center;
   gap:14px;flex-wrap:wrap}
 .top a.bc{color:#64748b;text-decoration:none;font-size:13px}
 .top a.bc:hover{color:#2563eb}
 .top h1{font-size:18px;margin:0;font-weight:700}
 .dot{margin-left:auto;font-size:12.5px;color:#475569;display:flex;align-items:center;gap:7px}
 .dot .c{width:9px;height:9px;border-radius:50%;background:#94a3b8}
 .dot .c.run{background:#16a34a;box-shadow:0 0 0 3px rgba(22,163,74,.18)}
 .wrap{max-width:1080px;margin:22px auto;padding:0 18px}
 .pipe{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:22px}
 .pipe .st{flex:1;min-width:120px;background:#fff;border:1px solid #e3e7ef;border-radius:10px;padding:12px 14px;
   text-align:center;font-size:13px;color:#475569;position:relative}
 .pipe .st b{display:block;font-size:14px;color:#0f172a;margin-top:3px}
 .grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;margin-bottom:22px}
 .agent{background:#fff;border:1px solid #e3e7ef;border-radius:14px;padding:20px 22px}
 .agent .hd{display:flex;align-items:center;gap:12px;margin-bottom:6px}
 .agent .hd .ic{font-size:28px}
 .agent .hd .t{font-size:16px;font-weight:700}
 .agent .hd .t small{display:block;font-weight:500;color:#64748b;font-size:12px}
 .agent .stat{font-size:13px;color:#475569;margin:10px 0 4px}
 .agent .stat b{color:#0f172a}
 .acts{display:flex;gap:9px;flex-wrap:wrap;margin-top:14px}
 .acts a,.acts button{flex:1;text-align:center;text-decoration:none;font-size:13px;font-weight:600;padding:9px 12px;
   border-radius:8px;background:#2563eb;color:#fff;white-space:nowrap;border:0;cursor:pointer;font-family:inherit}
 .acts a.sec{flex:0 0 auto;background:#eef2ff;color:#2563eb}
 .acts button:disabled{opacity:.55;cursor:default}
 #toast{display:none;margin:18px 0 0;padding:12px 15px;border-radius:9px;background:#0f172a;color:#e7eaf0;
   font-size:13px;line-height:1.5;word-break:break-word}
 .quick{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:13px}
 .quick a{background:#fff;border:1px solid #e3e7ef;border-radius:12px;padding:16px;text-decoration:none;
   color:inherit;transition:.12s}
 .quick a:hover{transform:translateY(-2px);box-shadow:0 8px 20px rgba(0,0,0,.07);border-color:#c7d2fe}
 .quick .ic{font-size:24px}
 .quick .nm{font-weight:600;margin:8px 0 3px;font-size:14.5px}
 .quick .ds{font-size:12.5px;color:#64748b;line-height:1.45}
 .sec-h{font-size:12px;text-transform:uppercase;letter-spacing:.6px;color:#94a3b8;margin:4px 0 11px}
</style></head><body>
 <div class="top">
   <a class="bc" href="/">&larr; Projects</a>
   <h1>&#127806; Weed Detection</h1>
   <div class="dot"><span class="c" id="cdot"></span><span id="ctxt">cluster: checking&hellip;</span></div>
 </div>
 <div class="wrap">
   <div class="pipe">
     <div class="st">1<b>Collect</b></div>
     <div class="st">2<b>Review &amp; Label</b></div>
     <div class="st">3<b>Filter</b></div>
     <div class="st">4<b>Train</b></div>
     <div class="st">5<b>Results</b></div>
   </div>

   <div class="sec-h">Agents</div>
   <div class="grid2">
     <div class="agent">
       <div class="hd"><span class="ic">&#129302;</span><span class="t">Agent 1 &middot; Collector<small>Brain harvester &mdash; finds &amp; pulls datasets</small></span></div>
       <div class="stat">Runs autonomous search + harvest on the cluster, then syncs results to this server.</div>
       <div class="acts"><button onclick="runAction(this,'harvest_full_round_e2e','Harvest','This launches a ~4h GPU harvest round on the cluster (find + pull new datasets, then auto-sync to this server). Continue?')">&#9654; Start harvest</button><a class="sec" href="/slugs">Datasets</a><a class="sec" href="/console">Configure</a></div>
     </div>
     <div class="agent">
       <div class="hd"><span class="ic">&#128640;</span><span class="t">Agent 2 &middot; Trainer<small>Trains detection on reviewed data</small></span></div>
       <div class="stat">Trains YOLO on human-verified data and evaluates against the held-out gold set.</div>
       <div class="acts"><button onclick="runAction(this,'clean_train_d','Training','This launches a GPU training job on the cluster (clean-subset training, evaluated on the held-out gold set). Continue?')">&#128640; Train</button><a class="sec" href="/rounds">Results</a><a class="sec" href="/console">Configure</a></div>
     </div>
   </div>

   <div id="toast"></div>

   <div class="sec-h">Upload a dataset (.zip)</div>
   <div style="background:#fff;border:1px dashed #cbd5e1;border-radius:12px;padding:16px">
     <div style="font-size:13px;color:#475569;margin-bottom:10px">Add data manually: a <b>.zip</b> of images (optionally with YOLO <code>labels/</code> + <code>data.yaml</code>) registers as a dataset for this agent and appears under Datasets. Future: automatic upload + open community contributions.</div>
     <input id="wds-name" type="text" placeholder="Dataset name (e.g. field-photos-2026-06)" style="width:100%;padding:9px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px;margin-bottom:8px">
     <input id="wds-file" type="file" accept=".zip,application/zip" style="font-size:13px;margin-bottom:10px;display:block">
     <button id="wds-up" onclick="uploadWeedDataset()" style="border:0;cursor:pointer;background:#2563eb;color:#fff;font-weight:600;font-size:13px;padding:10px 16px;border-radius:9px">&#11014; Upload dataset</button>
     <span id="wds-toast" style="margin-left:12px;font-size:13px"></span>
   </div>
   <div id="wul-wrap" style="margin-top:14px"></div>

   <div class="sec-h">Roboflow push</div>
   <div style="background:#fff;border:1px solid #e3e7ef;border-radius:12px;padding:16px">
     <div style="font-size:13px;color:#475569;margin-bottom:10px">The agent uploads collected datasets to Roboflow for human labeling. Set the <b>upper limit</b> — the most images the agent pushes per dataset (already-labeled images are pushed with their annotations too).</div>
     <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
       <label style="font-size:13px;color:#334">Agent push cap (images / dataset):</label>
       <input id="wcap" type="number" min="1" max="2000" style="width:100px;padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px">
       <button id="wcap-save" onclick="saveWeedCap()" style="border:0;cursor:pointer;background:#0e7c66;color:#fff;font-weight:600;font-size:13px;padding:9px 14px;border-radius:8px">Save</button>
       <span id="wcap-msg" style="font-size:13px;color:#475569"></span>
     </div>
     <div style="margin-top:12px;display:flex;gap:10px;flex-wrap:wrap">
       <a href="/labeling" style="text-decoration:none;background:#eef2ff;color:#2563eb;font-weight:600;font-size:13px;padding:9px 14px;border-radius:8px">Open Labeling Console</a>
       <a href="https://app.roboflow.com/a-test-of-will" target="_blank" style="text-decoration:none;background:#eef2ff;color:#2563eb;font-weight:600;font-size:13px;padding:9px 14px;border-radius:8px">Adjust labels in Roboflow &#8599;</a>
     </div>
   </div>

   <div class="sec-h">Workspace</div>
   <div class="quick">
     <a href="/classes"><div class="ic">&#127793;</div><div class="nm">Browse Data</div><div class="ds">All collected species &amp; classes, with thumbnails.</div></a>
     <a href="/slugs"><div class="ic">&#128451;</div><div class="nm">Datasets</div><div class="ds">Every harvested dataset, sample previews.</div></a>
     <a href="/labeling"><div class="ic">&#9989;</div><div class="nm">Review &amp; Label</div><div class="ds">Human-in-the-loop labeling queue.</div></a>
     <a href="/rounds"><div class="ic">&#128200;</div><div class="nm">Rounds &amp; Results</div><div class="ds">Harvest rounds and training metrics.</div></a>
     <a href="/users"><div class="ic">&#128100;</div><div class="nm">Users</div><div class="ds">Who signed in &amp; uploaded what.</div></a>
     <a href="/models"><div class="ic">&#129504;</div><div class="nm">Models</div><div class="ds">Pick the LLM/VLM per agent role.</div></a>
     <a href="/manual"><div class="ic">&#128214;</div><div class="nm">Manual</div><div class="ds">Architecture &amp; full pipeline docs.</div></a>
     <a href="/console"><div class="ic">&#9881;</div><div class="nm">Advanced Console</div><div class="ds">All raw controls &amp; cluster ops.</div></a>
   </div>
 </div>
 <script>
  fetch('/api/cluster_status').then(r=>r.json()).then(d=>{
    var jobs=(d&&(d.running!=null?d.running:(d.n_running!=null?d.n_running:(Array.isArray(d.jobs)?d.jobs.length:null))));
    var dot=document.getElementById('cdot'),txt=document.getElementById('ctxt');
    if(jobs&&jobs>0){dot.className='c run';txt.textContent='cluster: '+jobs+' job'+(jobs>1?'s':'')+' running';}
    else{dot.className='c';txt.textContent='cluster: idle';}
  }).catch(function(){document.getElementById('ctxt').textContent='cluster: status unavailable';});

  // v3.0.133 (RBAC): cluster (GPU) jobs are admin/granted-only. For members,
  // disable the Harvest/Train buttons and explain — they can still upload/browse.
  fetch('/api/me',{credentials:'include'}).then(r=>r.json()).then(function(me){
    if(me&&me.ok&&!me.can_use_cluster){
      document.querySelectorAll('button').forEach(function(b){
        var oc=b.getAttribute('onclick')||'';
        if(oc.indexOf('runAction')>=0){
          b.disabled=true;b.title='Cluster jobs are limited to administrators';
          b.style.opacity='0.5';b.style.cursor='not-allowed';
        }
      });
      var t=document.getElementById('toast');
      if(t){t.style.display='block';t.style.background='#fef9c3';t.style.color='#854d0e';
        var reqd=me.cluster_requested;
        t.innerHTML='\\u2139 Harvest \\u0026 Train run on the shared GPU cluster and are limited to administrators. You can still upload datasets, browse, and review. '
          +(reqd?'<b>Cluster access requested \\u2014 waiting for an admin.</b>'
                :'<button id="reqcl" style="border:0;cursor:pointer;background:#0e7c66;color:#fff;font-weight:600;font-size:12px;padding:6px 12px;border-radius:7px;margin-left:6px">Request cluster access</button>');
        var rb=document.getElementById('reqcl');
        if(rb)rb.onclick=function(){rb.disabled=true;rb.textContent='\\u2026';
          fetch('/api/cluster/request',{method:'POST',credentials:'include'}).then(function(r){return r.json();})
           .then(function(d){rb.outerHTML=(d&&d.ok)?'<b>'+(d.already?'You already have access.':'Request sent to admins.')+'</b>':'\\u274c failed';})
           .catch(function(e){rb.disabled=false;rb.textContent='Request cluster access';});};
      }
    }
  }).catch(function(){});

  function runAction(btn,name,label,confirmMsg){
    if(!confirm(confirmMsg))return;
    var t=document.getElementById('toast');
    t.style.display='block';t.textContent='\\u23f3 Submitting '+label+'\\u2026';
    btn.disabled=true;
    fetch('/api/cluster_action/'+name,{method:'POST',credentials:'include'})
     .then(function(r){return r.json();})
     .then(function(d){
        if(d&&d.ok){t.textContent='\\u2705 '+label+' submitted to cluster. '+(d.msg||d.stdout||'');}
        else{t.textContent='\\u274c '+label+' failed: '+((d&&(d.msg||d.stderr))||'unknown error');}
     })
     .catch(function(e){t.textContent='\\u274c '+label+' error: '+e;})
     .finally(function(){btn.disabled=false;});
  }
  async function uploadWeedDataset(){
   var nameEl=document.getElementById('wds-name'),fileEl=document.getElementById('wds-file'),
       t=document.getElementById('wds-toast'),btn=document.getElementById('wds-up');
   var name=(nameEl.value||'').trim();
   if(!name){t.textContent='\\u26a0 enter a dataset name';return;}
   if(!fileEl.files||!fileEl.files[0]){t.textContent='\\u26a0 choose a .zip file';return;}
   var f=fileEl.files[0];
   if(!/\\.zip$/i.test(f.name)){t.textContent='\\u26a0 must be a .zip file';return;}
   btn.disabled=true;t.textContent='\\u23f3 uploading '+(f.size/1048576).toFixed(1)+' MB\\u2026';
   try{
    var url='/api/dataset/upload?domain=weed&name='+encodeURIComponent(name);
    var r=await fetch(url,{method:'POST',credentials:'include',headers:{'Content-Type':'application/zip'},body:f});
    var d=await r.json();
    if(r.ok&&d&&d.ok){t.innerHTML='\\u2705 '+d.images+' images registered as <b>'+d.slug+'</b> \\u00b7 <a href="'+d.gallery_url+'" target="_blank">view</a>';nameEl.value='';fileEl.value='';loadWeedUploads();}
    else{t.textContent='\\u274c '+((d&&(d.detail||d.msg))||('HTTP '+r.status));}
   }catch(e){t.textContent='\\u274c '+e;}finally{btn.disabled=false;}
  }
  async function loadWeedUploads(){
   var w=document.getElementById('wul-wrap');if(!w)return;
   try{
    var me={}; try{ me=await (await fetch('/api/me',{credentials:'include'})).json(); }catch(e){}
    var d=await (await fetch('/api/dataset/uploads?domain=weed',{credentials:'include'})).json();
    var rows=(d&&d.uploads)||[];
    if(!rows.length){w.innerHTML='';return;}
    var h='<div style="font-size:12px;color:#94a3b8;margin-bottom:6px">Your uploads ('+rows.length+')</div><div style="border:1px solid #e3e7ef;border-radius:10px;overflow:hidden;background:#fff">';
    rows.forEach(function(u,i){
     h+='<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding:9px 12px;'+(i?'border-top:1px solid #eef1f6;':'')+'font-size:13px">'
       +'<span><a href="/gallery/'+encodeURIComponent(u.slug)+'" target="_blank" style="color:#2563eb;text-decoration:none;font-weight:600">'+(u.name||u.slug)+'</a> <span style="color:#94a3b8">\\u00b7 '+u.images+' imgs \\u00b7 by '+(u.uploaded_by||'?')+'</span></span>'
       // v3.9.3: Delete only for the uploader / admins (server enforces it too).
       +((me.is_admin||(me.user&&u.uploaded_by===me.user))
          ?('<button onclick="deleteWeedUpload(\\''+u.slug+'\\',this)" style="border:1px solid #fecaca;background:#fff;color:#dc2626;font-size:12px;padding:5px 10px;border-radius:7px;cursor:pointer">Delete</button>')
          :('<span title="Only the uploader or an admin can delete this dataset" style="font-size:11px;color:#94a3b8">read-only</span>'))+'</div>';
    });
    h+='</div>';w.innerHTML=h;
   }catch(e){w.innerHTML='';}
  }
  async function deleteWeedUpload(slug,btn){
   if(!confirm('Delete uploaded dataset '+slug+'? This removes its images and registration.'))return;
   btn.disabled=true;btn.textContent='\\u2026';
   try{
    var d=await (await fetch('/api/dataset/delete',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({slug:slug})})).json();
    if(d&&d.ok){loadWeedUploads();}else{btn.disabled=false;btn.textContent='Delete';alert((d&&(d.detail||d.msg))||'delete failed');}
   }catch(e){btn.disabled=false;btn.textContent='Delete';alert(''+e);}
  }
  loadWeedUploads();
  async function loadWeedCap(){
   try{var d=await (await fetch('/api/domain/push_cap?domain=weed',{credentials:'include'})).json();
    if(d&&d.ok){document.getElementById('wcap').value=d.cap;}}catch(e){}
  }
  async function saveWeedCap(){
   var el=document.getElementById('wcap'),m=document.getElementById('wcap-msg'),b=document.getElementById('wcap-save');
   var cap=parseInt(el.value,10);if(!cap||cap<1){m.textContent='\\u26a0 enter a number';return;}
   b.disabled=true;m.textContent='\\u23f3 saving\\u2026';
   try{var d=await (await fetch('/api/domain/push_cap',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'weed',cap:cap})})).json();
    if(d&&d.ok){el.value=d.cap;m.textContent='\\u2705 saved (cap '+d.cap+')';}else{m.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}
   }catch(e){m.textContent='\\u274c '+e;}finally{b.disabled=false;}
  }
  loadWeedCap();
 </script>
</body></html>''')


@app.post("/api/agent/create")
async def api_agent_create(request: Request):
    """v3.0.107: register a new collection-agent domain (Prof multi-domain
    design). Persists to COLL_DOMAINS via db.create_domain. Additive — does NOT
    touch the weed agent and does NOT yet wire the new domain's harvest pipeline."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    name = (str(body.get("name") or "")).strip()
    if not name:
        raise HTTPException(400, "name required")
    domain_id = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]
    if not domain_id:
        raise HTTPException(400, "name must contain letters or digits")
    try:
        queries = [q.strip() for q in str(body.get("queries") or "").split(",") if q.strip()]
        n = int(body.get("n_subagents") or 2)
    except Exception:
        queries, n = [], 2
    # v3.0.137: generalized agent fields (task / modality / model)
    task = str(body.get("task") or body.get("type") or "detection").strip().lower()
    model = str(body.get("model") or "auto").strip()
    mod_in = body.get("modality")
    if isinstance(mod_in, str):
        mod_in = [m.strip() for m in mod_in.split(",") if m.strip()]
    modality = [str(m).strip().lower() for m in (mod_in or ["image"])]
    research_field = str(body.get("research_field") or "").strip()[:80]
    from . import db as _db
    actor = _actor_from_request(request)
    res = _db.create_domain(domain_id, name, harvest_queries=queries, n_subagents=n,
                            task=task, modality=modality, model=model, owner=actor,
                            research_field=research_field)
    if res == "exists":
        raise HTTPException(409, f"agent '{domain_id}' already exists")
    if res is None:
        raise HTTPException(503, "database unavailable (Mongo down) — cannot create agent")
    try:
        _db.upsert_user(actor, auth_provider="basic")
    except Exception:
        pass
    return {"ok": True, "domain": domain_id, "display_name": name,
            "task": res.get("task"), "modality": res.get("modality"),
            "model": res.get("model")}


# ===========================================================================
# v3.0.154 — INTENT → PLAN (agent-builder V2). Describe what you want in plain
# language; we propose a project + a set of agents you can one-click build (or
# edit / drop into the manual form). We try our model gateway for a smart plan;
# if no LLM is reachable (the lab's normal state — no local ollama, no paid keys)
# we fall back to a transparent keyword heuristic, clearly LABELLED as such so we
# never pretend an AI was involved when it wasn't.
# ===========================================================================
_PLAN_MODALITY_KW = {
    "image": ["image", "photo", "picture", "camera", "vision", "rgb", "jpg", "png", "frame", "visual"],
    "video": ["video", "footage", "clip", "movie", "mp4", "stream"],
    "pointcloud": ["point cloud", "pointcloud", "lidar", "3d scan", "depth map"],
    "sensor": ["sensor", "gps", "imu", "telemetry", "accelerometer", "signal", "spectro"],
    "audio": ["audio", "sound", "speech", "voice", "acoustic", "wav"],
    "text": ["text", "document", "nlp", "language", "corpus", "article", "report"],
}
_PLAN_AGENT_KW = {
    "collector": ["collect", "gather", "scrape", "harvest", "find data", "download", "crawl", "acquire", "search for"],
    "labeler": ["label", "annotat", "tag", "ground truth", "mark up", "bounding box"],
    "filter": ["filter", "clean", "quality", "dedup", "prune", "curate", "remove bad"],
    "trainer": ["train", "model", "detect", "classif", "segment", "predict", "fine-tune", "yolo", "recogni"],
    "evaluator": ["evaluat", "benchmark", "metric", "test set", "accuracy", "validate", "report results"],
}
_PLAN_FIELDS = ["agriculture", "robotics", "marine", "medical", "material", "ecology",
                "astronomy", "manufacturing", "traffic", "wildlife", "geology",
                "chemistry", "biology", "physics", "remote sensing", "security"]


def _heuristic_plan(desc: str, answers: dict) -> dict:
    d = (str(desc) + " " + " ".join(str(v) for v in (answers or {}).values())).lower()
    mods = [m for m, kws in _PLAN_MODALITY_KW.items() if any(k in d for k in kws)] or ["image"]
    agents = [a for a, kws in _PLAN_AGENT_KW.items() if any(k in d for k in kws)]
    if not agents:
        agents = ["collector", "trainer"]   # sensible starter pipeline
    # keep a natural pipeline order
    order = ["collector", "filter", "labeler", "trainer", "evaluator", "custom"]
    agents = [a for a in order if a in agents]
    field = ""
    for f in _PLAN_FIELDS:
        if f.split()[0][:6] in d:
            field = f
            break
    words = re.findall(r"[A-Za-z0-9]+", str(desc))[:5]
    name = " ".join(words).title() if words else "New Project"
    plan_agents = [{"type": a, "model": "auto",
                    "name": _AGENT_TYPES[a].split("—")[0].strip()} for a in agents]
    return {"name": name[:60], "research_field": field, "modality": mods, "agents": plan_agents}


def _plan_questions() -> list:
    return [
        "What's the primary data type? (image / video / sensor / point cloud / audio / text)",
        "Will an agent collect the data automatically, or will you upload it yourself?",
        "What's the end goal? (e.g. object detection, classification, monitoring — or just a data library)",
    ]


def _sanitize_plan(p: dict) -> dict:
    """Coerce any plan (AI or heuristic) into a safe, buildable shape."""
    if not isinstance(p, dict):
        p = {}
    name = str(p.get("name") or "New Project").strip()[:60] or "New Project"
    field = str(p.get("research_field") or "").strip()[:80]
    mods = p.get("modality") or ["image"]
    if isinstance(mods, str):
        mods = [mods]
    mods = [str(m).strip().lower() for m in mods
            if str(m).strip().lower() in _MODALITY_EXT] or ["image"]
    out_agents = []
    for a in (p.get("agents") or []):
        if isinstance(a, str):
            a = {"type": a}
        t = str(a.get("type") or "").strip().lower()
        if t not in _AGENT_TYPES:
            continue
        out_agents.append({"type": t,
                           "model": str(a.get("model") or "auto").strip()[:60] or "auto",
                           "name": str(a.get("name") or _AGENT_TYPES[t].split("—")[0].strip())[:60]})
    return {"name": name, "research_field": field, "modality": mods, "agents": out_agents}


@app.post("/api/agent/plan")
async def api_agent_plan(request: Request):
    """Turn a free-text intent into a proposed project + agents. Tries the model
    gateway; degrades to a labelled keyword heuristic when no LLM is reachable."""
    _ = _actor_from_request(request)   # any authenticated identity
    try:
        body = await request.json()
    except Exception:
        body = {}
    desc = str(body.get("description") or "").strip()
    if not desc:
        raise HTTPException(400, "describe what you want to build (a sentence is enough)")
    if len(desc) > 4000:
        desc = desc[:4000]
    answers = body.get("answers") if isinstance(body.get("answers"), dict) else {}

    heur = _sanitize_plan(_heuristic_plan(desc, answers))
    questions = _plan_questions()

    # Try the gateway for a smarter plan (graceful — never blocks the response long).
    llm_error = None
    try:
        cfg = _read_model_config()
        # v3.0.160: the planner uses the lab's LOCAL small model (ollama qwen2.5:3b,
        # served on the always-on server) so planning is fast + actually works —
        # the cluster brain (gemma4) isn't reachable synchronously from the lab.
        # v3.0.182 (P2): resolved via the role router (interactive_plan, lab place),
        # graceful-degrade if unreachable. Override still honored via PLANNER_MODEL.
        from . import model_router as _mr, llm_providers as _llmp
        _pplan = _mr.resolve("interactive_plan", global_roles=(cfg.get("roles") or {}),
                             provider_status=_llmp.provider_status())
        planner = (os.environ.get("PLANNER_MODEL")
                   or (cfg.get("roles") or {}).get("planner")
                   or _pplan["model"])
        sys_p = ("You are a research-platform planner. Given a user's intent, propose ONE project "
                 "and the agents to build inside it. Agent types MUST be from: "
                 + ", ".join(_AGENT_TYPES) + ". "
                 "Respond with STRICT JSON only, no prose, shape: "
                 '{"questions":[up to 3 short clarifying questions],'
                 '"plan":{"name":str,"research_field":str,'
                 '"modality":[image|video|sensor|pointcloud|audio|text],'
                 '"agents":[{"type":one of the allowed,"model":"auto","name":str}]}}')
        usr = "Intent: " + desc
        if answers:
            usr += "\nClarifications: " + json.dumps(answers)[:1000]
        from . import llm_providers as _llm
        # 60s: tolerates a cold GPU model load (first call after idle) + the plan
        # generation on the lab's small local model. v3.0.176: run OFF the event
        # loop (to_thread) behind the single-flight lock so the site stays responsive.
        async with _LAB_INFER_SEM:
            r = await _asyncio.to_thread(_llm.chat, planner, usr, system=sys_p,
                                         max_tokens=512, timeout=60)
        if r.get("ok") and (r.get("text") or "").strip():
            m = re.search(r"\{.*\}", r["text"], re.S)
            if m:
                obj = json.loads(m.group(0))
                ai_plan = _sanitize_plan(obj.get("plan") or obj)
                if ai_plan.get("agents"):   # only trust the AI plan if it yielded agents
                    qs = [str(q)[:200] for q in (obj.get("questions") or [])][:3] or questions
                    return JSONResponse({"ok": True, "source": "ai", "model": planner,
                                         "questions": qs, "plan": ai_plan})
            llm_error = "model reply was not usable JSON"
        else:
            llm_error = r.get("error") or "no LLM configured/reachable"
    except Exception as e:
        llm_error = f"{type(e).__name__}: {str(e)[:160]}"

    return JSONResponse({"ok": True, "source": "heuristic", "questions": questions,
                         "plan": heur,
                         "note": "Suggested from keywords (no AI planner reachable). "
                                 "Edit anything before building.",
                         "llm_error": llm_error})


_ICON_MAX_CHARS = 16          # room for emoji sequences (ZWJ, skin tone, flags)
_DEFAULT_PROJECT_ICON = "&#128193;"   # folder, the card icon before icons were settable


def _clean_project_icon(raw) -> str:
    """A project icon is an emoji (or a short emoji sequence). '' resets to the
    default. Plain ASCII is refused, so the field cannot carry text or markup;
    every place that shows it still HTML-escapes it. Raises ValueError."""
    s = str(raw if raw is not None else "").strip()
    if not s:
        return ""
    if len(s) > _ICON_MAX_CHARS:
        raise ValueError("icon must be one emoji (at most %d characters)" % _ICON_MAX_CHARS)
    if any(ord(c) < 0x80 or c.isspace() for c in s):
        raise ValueError("icon must be an emoji, without letters, digits or spaces")
    return s


# A project's icon may also be a picture: a square JPEG, 256 x 256, in PROJECT_ICONS_DIR (default
# results/framework/project_icons/<project>.jpg), set by the owner or an admin (POST /api/agent/icon_image).
# Where there is one it is shown in a frame instead of the emoji: on the card at /, in the project page header,
# and in /api/domains as icon_url. Uploads are re-encoded: EXIF (a GPS position included) is dropped and the
# orientation applied.
_ICONS_DIR = Path(os.environ.get("PROJECT_ICONS_DIR") or str(REPO / "results" / "framework" / "project_icons"))
_ICON_IMG_PX = 256
_BTN_SMALL = ("border:1px solid #cbd5e1;background:#fff;color:#334;font-size:12px;padding:6px 11px;"
              "border-radius:7px;cursor:pointer")
_ICON_IMG_MAX_BYTES = 12 * 1024 * 1024


def _icon_id(domain_id) -> str:
    return re.sub(r"[^a-z0-9_]+", "", str(domain_id or "").lower())[:40]


def _project_icon_url(domain_id):
    """URL of the project's icon picture (with a version for caching), or None."""
    did = _icon_id(domain_id)
    fp = _ICONS_DIR / f"{did}.jpg"
    if not did or not fp.is_file():
        return None
    return f"/project_icon/{did}?v={int(fp.stat().st_mtime)}"


def _project_icon_html(dom, default: str = _DEFAULT_PROJECT_ICON, px: int = 56) -> str:
    """The project's icon picture in its frame, else its emoji (HTML-escaped), else `default` (already HTML)."""
    import html as _hm
    url = _project_icon_url((dom or {}).get("_id"))
    if url:
        return (f'<img class="picon" src="{_hm.escape(url)}" alt="" width="{px}" height="{px}" '
                f'style="width:{px}px;height:{px}px;object-fit:cover;vertical-align:middle;border-radius:{max(6, px // 5)}px;'
                f'border:2px solid #e2e8f0;box-shadow:0 0 0 1px rgba(15,23,42,.35),0 2px 8px rgba(0,0,0,.25);background:#0b1220">')
    try:
        ic = _clean_project_icon((dom or {}).get("icon"))
    except ValueError:
        ic = ""
    return _hm.escape(ic) if ic else default


def _can_manage_agent(actor: str, dom: dict) -> bool:
    """Owner of the agent, or any admin, may edit/delete it. The flagship 'weed'
    agent is admin-only (never owner-deletable)."""
    if _is_admin(actor):
        return True
    if not dom or dom.get("_id") == "weed":
        return False
    return bool(dom.get("owner") and dom.get("owner") == actor)


@app.post("/api/agent/delete")
async def api_agent_delete(request: Request):
    """Delete an agent (domain). Owner or admin only; 'weed' is protected."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    domain_id = re.sub(r"[^a-z0-9_]+", "", str(body.get("domain") or "").lower())[:40]
    if not domain_id:
        raise HTTPException(400, "domain required")
    if domain_id == "weed":
        raise HTTPException(403, "the weed agent cannot be deleted")
    from . import db as _db
    dom = _db.get_domain(domain_id)
    if not dom:
        raise HTTPException(404, f"no agent '{domain_id}'")
    actor = _actor_from_request(request)
    if not _can_manage_agent(actor, dom):
        raise HTTPException(403, "only the agent's owner or an admin can delete it")
    # v3.0.145: COMPREHENSIVE delete — cascade the agent's own datasets (files +
    # registry + Mongo + manual_uploads). The shared weed pool (no domain tag) is
    # never matched, so this only removes THIS agent's data.
    purged = []
    for ds in _datasets_for_domain(domain_id):
        purged.append(_purge_dataset(ds, actor=actor))
    ok = _db.delete_domain(domain_id, actor=actor)
    log.info(f"[agent] deleted {domain_id} (+{len(purged)} datasets) by {actor}")
    return JSONResponse({"ok": bool(ok), "domain": domain_id,
                         "datasets_removed": len(purged)})


@app.post("/api/agent/update")
async def api_agent_update(request: Request):
    """Edit an agent's config (display_name / task / modality / model / queries).
    Owner or admin only."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    domain_id = re.sub(r"[^a-z0-9_]+", "", str(body.get("domain") or "").lower())[:40]
    if not domain_id:
        raise HTTPException(400, "domain required")
    from . import db as _db
    dom = _db.get_domain(domain_id)
    if not dom:
        raise HTTPException(404, f"no agent '{domain_id}'")
    actor = _actor_from_request(request)
    if not _can_manage_agent(actor, dom):
        raise HTTPException(403, "only the agent's owner or an admin can edit it")
    fields = {}
    if "display_name" in body:
        fields["display_name"] = str(body["display_name"]).strip()[:80]
    if "task" in body:
        fields["task"] = str(body["task"]).strip().lower()
    if "model" in body:
        fields["model"] = str(body["model"]).strip()[:40]
    if "queries" in body:
        fields["harvest_queries"] = [q.strip() for q in str(body["queries"]).split(",") if q.strip()]
    if "modality" in body and isinstance(body["modality"], list):
        fields["modality"] = [str(m).strip().lower() for m in body["modality"]]
    if "icon" in body:
        try:
            fields["icon"] = _clean_project_icon(body["icon"])
        except ValueError as e:
            raise HTTPException(400, str(e))
    updated = _db.update_domain(domain_id, fields, actor=actor)
    if updated is None:
        raise HTTPException(503, "database unavailable")
    return JSONResponse({"ok": True, "domain": domain_id})


@app.get("/project_icon/{domain_id}")
def project_icon(domain_id: str):
    did = _icon_id(domain_id)
    fp = _ICONS_DIR / f"{did}.jpg"
    if not did or not fp.is_file():
        raise HTTPException(404, "no icon picture")
    return FileResponse(str(fp), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@app.post("/api/agent/icon_image")
async def api_agent_icon_image(request: Request):
    """Set or remove a project's icon picture. JSON body: domain, and image (a data URL or base64 JPEG, PNG or
    WebP) with an optional crop [x, y, w, h] as fractions of the picture (default: the centred square), or
    remove: true. The picture is cut square and stored at 256 x 256. Owner or admin only."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    domain_id = _icon_id(body.get("domain"))
    if not domain_id:
        raise HTTPException(400, "domain required")
    from . import db as _db
    dom = _db.get_domain(domain_id)
    if not dom:
        raise HTTPException(404, f"no project '{domain_id}'")
    actor = _actor_from_request(request)
    if not _can_manage_agent(actor, dom):
        raise HTTPException(403, "only the project's owner or an admin can change its icon")
    fp = _ICONS_DIR / f"{domain_id}.jpg"
    if body.get("remove"):
        fp.unlink(missing_ok=True)
        return JSONResponse({"ok": True, "domain": domain_id, "removed": True})
    img = body.get("image")
    if not img:
        raise HTTPException(400, "no picture given")
    import base64 as _b64
    import io as _io
    from PIL import Image as _PI, ImageOps as _PIO
    raw = str(img).split(",", 1)[1] if str(img).startswith("data:") else str(img)
    try:
        data = _b64.b64decode(raw, validate=False)
    except Exception:
        raise HTTPException(400, "the picture is not valid base64")
    if len(data) > _ICON_IMG_MAX_BYTES:
        raise HTTPException(413, "the picture is larger than 12 MB")
    try:
        im = _PI.open(_io.BytesIO(data))
        if im.format not in ("JPEG", "PNG", "WEBP", "MPO"):
            raise ValueError(im.format)
        im = _PIO.exif_transpose(im).convert("RGB")
    except Exception:
        raise HTTPException(400, "use a JPEG, PNG or WebP picture")
    W, H = im.size
    crop = body.get("crop")
    if crop:
        try:
            x, y, w, h = [float(v) for v in crop]
            if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 - x + 1e-9 and 0 < h <= 1 - y + 1e-9):
                raise ValueError
        except Exception:
            raise HTTPException(400, "crop must be [x, y, w, h], fractions of the picture inside it")
        box = (round(x * W), round(y * H), round((x + w) * W), round((y + h) * H))
    else:
        side = min(W, H)
        box = ((W - side) // 2, (H - side) // 2, (W - side) // 2 + side, (H - side) // 2 + side)
    im = _PIO.fit(im.crop(box), (_ICON_IMG_PX, _ICON_IMG_PX), method=_PI.LANCZOS)
    _ICONS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_suffix(".tmp")
    im.save(tmp, "JPEG", quality=90, optimize=True)
    os.replace(tmp, fp)
    return JSONResponse({"ok": True, "domain": domain_id, "url": _project_icon_url(domain_id)})


# v3.0.146 — agents are COMPONENTS inside a project (freely composed, 0..N).
_AGENT_TYPES = {
    "collector": "Collector — autonomously finds & pulls datasets",
    "filter": "Filter / QC — quality-scores & prunes data",
    "labeler": "Labeler — auto / assisted annotation",
    "trainer": "Trainer — trains models (supervised / self-sup / RL / hybrid)",
    "evaluator": "Evaluator — benchmarks & reports metrics",
    "custom": "Custom — a component you define later",
}


@app.get("/api/agent_types")
def api_agent_types():
    return JSONResponse({"ok": True, "types": _AGENT_TYPES})


@app.get("/api/project/agents")
def api_project_agents(project: str = ""):
    """List a project's agent components."""
    domain_id = re.sub(r"[^a-z0-9_]+", "", (project or "").lower())[:40]
    from . import db as _db
    d = _db.get_domain(domain_id)
    if not d:
        raise HTTPException(404, f"no project '{domain_id}'")
    return JSONResponse({"ok": True, "project": domain_id, "agents": d.get("agents") or []})


@app.post("/api/project/agent/add")
async def api_project_agent_add(request: Request):
    """Add an agent component to a project (owner or admin)."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    domain_id = re.sub(r"[^a-z0-9_]+", "", str(body.get("project") or body.get("domain") or "").lower())[:40]
    atype = str(body.get("type") or "").strip().lower()
    name = str(body.get("name") or "").strip()[:60]
    model = re.sub(r"[^A-Za-z0-9_.:@/-]", "", str(body.get("model") or "auto"))[:60] or "auto"
    if not domain_id:
        raise HTTPException(400, "project required")
    if atype not in _AGENT_TYPES:
        raise HTTPException(400, f"type must be one of {list(_AGENT_TYPES)}")
    from . import db as _db
    dom = _db.get_domain(domain_id)
    if not dom:
        raise HTTPException(404, f"no project '{domain_id}'")
    actor = _actor_from_request(request)
    if not _can_manage_agent(actor, dom):
        raise HTTPException(403, "only the project's owner or an admin can add agents")
    a = _db.add_project_agent(domain_id, atype, name or atype, actor=actor, model=model)
    if a is None:
        raise HTTPException(503, "database unavailable")
    return JSONResponse({"ok": True, "agent": a})


@app.post("/api/project/agent/remove")
async def api_project_agent_remove(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    domain_id = re.sub(r"[^a-z0-9_]+", "", str(body.get("project") or body.get("domain") or "").lower())[:40]
    agent_id = re.sub(r"[^a-f0-9]+", "", str(body.get("agent_id") or ""))[:16]
    if not domain_id or not agent_id:
        raise HTTPException(400, "project + agent_id required")
    from . import db as _db
    dom = _db.get_domain(domain_id)
    if not dom:
        raise HTTPException(404, f"no project '{domain_id}'")
    actor = _actor_from_request(request)
    if not _can_manage_agent(actor, dom):
        raise HTTPException(403, "only the project's owner or an admin can remove agents")
    ok = _db.remove_project_agent(domain_id, agent_id, actor=actor)
    return JSONResponse({"ok": bool(ok), "agent_id": agent_id})


# ===========================================================================
# v3.0.125 (Prof Zhang platform expansion, Z1) — MANUAL DATASET UPLOAD.
# Every domain/dataset gets a manual ZIP-upload interface (future: auto-upload
# + open to the community). The .zip is POSTed as the raw request body (no
# python-multipart dependency); query params carry domain + name.
#
# Durability note: the lab dataset_registry.json is a sync-DOWN mirror of the
# cluster (overwritten ≤30min). So a manual upload is recorded in BOTH the live
# registry (immediate visibility) AND results/framework/manual_uploads.json
# (lab-local, never synced); deploy/fix_local_paths.py re-injects the latter
# into the registry after every cluster pull so uploads survive.
# ===========================================================================
_UPLOAD_DIR = REPO / "uploads"
_MANUAL_UPLOADS_FILE = REPO / "results" / "framework" / "manual_uploads.json"
# v3.55: was 2 GB, which a single phone video clears. A 1.9 GB field clip
# sat 4% under the cap; the next one would have been refused with a 413 and
# nothing about the message would have told the student the limit was the
# problem rather than the content. Both upload paths stream to disk in 1 MB
# chunks (never whole-file in RAM), so the only real constraint is free
# space on the box, not memory.
_MAX_UPLOAD_BYTES = 32 * 1024 * 1024 * 1024  # 32 GB
_MAX_UPLOAD_FILES = 60000
_UPLOAD_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# v3.0.137: per-modality accepted file extensions so non-image agents (video /
# robot sensor / point cloud) can upload too — "nothing gets rejected".
_MODALITY_EXT = {
    "image": _UPLOAD_IMG_EXT,
    "video": {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"},
    "sensor": {".csv", ".tsv", ".json", ".jsonl", ".parquet", ".npy", ".npz",
               ".bag", ".mcap", ".txt", ".log", ".gpx", ".nmea"},
    "pointcloud": {".pcd", ".ply", ".las", ".laz", ".bin", ".npy"},
    "audio": {".wav", ".flac", ".mp3", ".ogg", ".m4a"},
    "text": {".txt", ".json", ".jsonl", ".csv", ".md"},
}
# sidecars always allowed alongside any modality (labels / metadata / config)
_UPLOAD_SIDECAR_EXT = {".txt", ".json", ".xml", ".yaml", ".yml", ".csv"}

# v3.0.184 (P3): which modalities the train/eval pipeline can ACTUALLY run today.
# Only image (Ultralytics YOLO vision) is wired. Everything else can be collected /
# uploaded / analyzed, but training is not yet implemented — we reject it HONESTLY
# with a 501 (rather than silently attempting YOLO on audio/sensor/pointcloud and
# failing confusingly). Add a modality here only when its trainer is real.
_TRAINABLE_MODALITIES = {"image"}


def _domain_modality(dd: dict) -> str:
    """First declared modality of a project (domain doc), defaulting to 'image'."""
    mods = (dd or {}).get("modality") or ["image"]
    m = str(mods[0]).strip().lower() if mods else "image"
    return m or "image"


def _require_trainable_modality(dd: dict, verb: str = "Training") -> str:
    """Return the project modality, or raise a clear 501 when its train/eval path
    is not implemented yet. Keeps non-vision projects honest instead of pretending."""
    m = _domain_modality(dd)
    if m not in _TRAINABLE_MODALITIES:
        raise HTTPException(501,
            f"{verb} for '{m}' data is not wired yet — only image (vision / YOLO) "
            f"{verb.lower()} is live today. This project's modality is '{m}'. You can "
            f"still collect, upload, and analyze {m} datasets.")
    return m


def _actor_from_request(request, trust_x_user: bool = True) -> str:
    """Best-effort uploader identity: the signed Google session user if present,
    else an X-User header, the Basic-auth user, or 'admin'.

    v3.61.0: `trust_x_user=False` skips the X-User header. The header is the
    client's own claim, so anyone holding the shared operator password could
    act in any person's name; the INC routes record R3 execution, autonomy
    grants and pauses in a person's name and ask for this stricter form."""
    try:
        su = _session_user(request)
        if su and su.get("uid"):
            return str(su["uid"])[:80]
    except Exception:
        pass
    try:
        ak = _check_api_key(request)
        if ak:
            return ("key:" + str(ak.get("label") or "api"))[:80]
    except Exception:
        pass
    try:
        xu = (request.headers.get("x-user") or "").strip() if trust_x_user else ""
        if xu:
            return xu[:80]
        h = request.headers.get("authorization", "")
        if h.startswith("Basic "):
            u = _base64.b64decode(h[6:]).decode("utf-8").partition(":")[0]
            # the shared admin Basic login (user '1') maps to 'admin'
            if u and u != _AUTH_USER:
                return ("user:" + u)[:80]
    except Exception:
        pass
    return "admin"


# ---- v3.0.133 (RBAC) — admin / cluster-access checks ----------------------- #
# Admins: the Basic-auth operator ("admin"), any email seeded in ~/.dash_admins
# (bootstrap, can't be locked out), or any user whose DB role is "admin".
# Cluster (GPU) jobs require admin OR a per-user can_use_cluster grant.
_ADMIN_FILE = os.path.expanduser("~/.dash_admins")
_admin_cache = {"mtime": -1.0, "set": set()}


def _admin_emails() -> set:
    try:
        mt = os.path.getmtime(_ADMIN_FILE)
    except Exception:
        return _admin_cache["set"]
    if mt == _admin_cache["mtime"]:
        return _admin_cache["set"]
    s = set()
    try:
        for line in open(_ADMIN_FILE):
            e = line.strip().lower()
            if e and not e.startswith("#"):
                s.add(e)
    except Exception:
        pass
    _admin_cache["set"] = s
    _admin_cache["mtime"] = mt
    return s


def _is_admin(actor: str) -> bool:
    if not actor:
        return False
    if actor == "admin":          # shared Basic-auth operator
        return True
    if actor.lower() in _admin_emails():
        return True
    try:
        from . import db as _dbu
        u = _dbu.get_user(actor)
        if u and u.get("role") == "admin":
            return True
    except Exception:
        pass
    return False


def _can_use_cluster(actor: str) -> bool:
    if _is_admin(actor):
        return True
    try:
        from . import db as _dbu
        u = _dbu.get_user(actor)
        return bool(u and u.get("can_use_cluster"))
    except Exception:
        return False


# ---- v3.0.134 — members can request cluster access; admins see + grant ------ #
_CLUSTER_REQ_FILE = REPO / "results" / "framework" / "cluster_requests.json"


def _read_cluster_requests() -> dict:
    try:
        if _CLUSTER_REQ_FILE.is_file():
            return json.load(open(_CLUSTER_REQ_FILE)) or {}
    except Exception:
        pass
    return {}


def _write_cluster_requests(d: dict) -> None:
    _CLUSTER_REQ_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(_CLUSTER_REQ_FILE) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, _CLUSTER_REQ_FILE)


@app.get("/api/me")
def api_me(request: Request):
    actor = _actor_from_request(request)
    reqs = _read_cluster_requests()
    is_admin = _is_admin(actor)
    return JSONResponse({"ok": True, "user": actor,
                         "is_admin": is_admin,
                         "can_use_cluster": _can_use_cluster(actor),
                         "cluster_requested": actor in reqs,
                         # admins see how many access requests are pending (red dot)
                         "pending_requests": (len(reqs) if is_admin else 0)})


@app.get("/api/user/llm_keys")
def api_user_llm_keys(request: Request):
    """v3.10 — which commercial providers THIS user has configured (booleans +
    the chosen model). The key itself is NEVER returned."""
    actor = _actor_from_request(request)
    return JSONResponse({"ok": True, "providers": _user_provider_status(actor)})


@app.post("/api/user/llm_key")
async def api_user_llm_key_set(request: Request):
    """v3.10 — save/update THIS user's own API key for a commercial provider.
    POST {provider, key, model?}. Key is encrypted at rest and never echoed."""
    actor = _actor_from_request(request)
    if not actor or actor == "?":
        raise HTTPException(401, "sign in to save a key")
    try:
        body = await request.json()
    except Exception:
        body = {}
    provider = str(body.get("provider") or "").strip().lower()
    if provider not in _BYOK_PROVIDERS:
        raise HTTPException(400, f"unknown provider (want one of {list(_BYOK_PROVIDERS)})")
    key = str(body.get("key") or "").strip()
    model = str(body.get("model") or "").strip()[:80]
    store = _read_user_llm_keys()
    rec = dict((store.get(actor) or {}).get(provider) or {})
    if key:  # empty key = keep existing, only update model
        if len(key) < 8 or len(key) > 400:
            raise HTTPException(400, "that doesn't look like an API key")
        rec["enc"] = _llm_enc(key)
    if model:
        rec["model"] = model
    if not rec.get("enc"):
        raise HTTPException(400, "no key on file — paste your API key")
    store.setdefault(actor, {})[provider] = rec
    _write_user_llm_keys(store)
    log.info(f"[byok] {actor} set key for {provider}")
    return JSONResponse({"ok": True, "provider": provider,
                         "configured": True,
                         "model": rec.get("model") or _BYOK_PROVIDERS[provider][1]})


@app.get("/api/user/llm_models")
def api_user_llm_models(request: Request, provider: str):
    """v3.14.4 — list the models THIS user's own key can actually use, so the UI
    offers a dropdown instead of asking them to type a model id."""
    actor = _actor_from_request(request)
    provider = (provider or "").strip().lower()
    if provider not in _BYOK_PROVIDERS:
        raise HTTPException(400, "unknown provider")
    keys = _user_keys_for_chat(actor, provider)
    if not keys:
        return {"ok": False, "error": "save your API key first", "models": []}
    from . import llm_providers as _llmp
    return _llmp.list_models(provider, keys=keys)


@app.post("/api/user/llm_key/test")
async def api_user_llm_key_test(request: Request):
    """v3.14.4 — verify a saved key really works: one tiny live call, timed.
    Returns {ok, model, ms, reply|error} — nothing is faked."""
    actor = _actor_from_request(request)
    try:
        body = await request.json()
    except Exception:
        body = {}
    provider = str(body.get("provider") or "").strip().lower()
    if provider not in _BYOK_PROVIDERS:
        raise HTTPException(400, "unknown provider")
    keys = _user_keys_for_chat(actor, provider)
    if not keys:
        return {"ok": False, "error": "save your API key first"}
    model = (str(body.get("model") or "").strip()
             or ((_read_user_llm_keys().get(actor, {}) or {}).get(provider, {}) or {}).get("model")
             or _BYOK_PROVIDERS[provider][1])
    from . import llm_providers as _llmp
    t0 = time.time()
    r = _llmp.chat(f"{provider}:{model}", "Reply with the single word: ready",
                   max_tokens=12, timeout=45, keys=keys)
    ms = int((time.time() - t0) * 1000)
    if r.get("ok"):
        return {"ok": True, "model": model, "ms": ms,
                "reply": (r.get("text") or "").strip()[:80]}
    return {"ok": False, "model": model, "ms": ms, "error": (r.get("error") or "call failed")[:240]}


@app.post("/api/user/llm_key/delete")
async def api_user_llm_key_del(request: Request):
    """v3.10 — remove THIS user's saved key for a provider."""
    actor = _actor_from_request(request)
    try:
        body = await request.json()
    except Exception:
        body = {}
    provider = str(body.get("provider") or "").strip().lower()
    store = _read_user_llm_keys()
    if actor in store and provider in store[actor]:
        store[actor].pop(provider, None)
        if not store[actor]:
            store.pop(actor, None)
        _write_user_llm_keys(store)
    return JSONResponse({"ok": True, "provider": provider, "configured": False})


# ===========================================================================
# v3.11 — RECORDINGS (Loom-style capture). Prof. Zhang's direction: record your
# screen / a session with strong AI / any interface (even a phone or the robot
# app), save it, get a shareable link. Borrowed pattern from the lab's
# greatroboticslab/humanoidrobotweb repo (getDisplayMedia -> MediaRecorder ->
# upload -> store the file + a metadata doc -> library -> playback -> share).
# Media files live on disk; metadata in a JSON index. Also stores pasted
# external AI share links (ChatGPT/Claude/Gemini) as reference entries.
# ===========================================================================
_RECORDINGS_DIR = REPO / "results" / "framework" / "recordings"
# how much of a stored conversation the library listing carries; the rest is
# fetched per entry when the reader expands it
_PREVIEW_EXCERPT = 2000
_RECORDINGS_INDEX = _RECORDINGS_DIR / "index.json"
_REC_EXT = {"video/webm": ".webm", "video/mp4": ".mp4", "audio/webm": ".webm",
            "audio/mp4": ".m4a", "audio/ogg": ".ogg", "audio/wav": ".wav",
            "audio/mpeg": ".mp3"}


def _read_recordings() -> dict:
    try:
        if _RECORDINGS_INDEX.is_file():
            return json.load(open(_RECORDINGS_INDEX)) or {}
    except Exception:
        pass
    return {}


def _write_recordings(d: dict) -> None:
    _RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = str(_RECORDINGS_INDEX) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, _RECORDINGS_INDEX)


def _rec_can_edit(actor: str, rec: dict) -> bool:
    return _is_admin(actor) or bool(rec.get("owner") and rec.get("owner") == actor)


def _rec_visibility(rec: dict) -> str:
    """private (default) or shared. Entries saved before v3.18 have no field and
    are treated as private — a recording never becomes more visible by upgrade."""
    return "shared" if (rec.get("visibility") == "shared") else "private"


def _rec_can_view(actor: str, rec: dict) -> bool:
    """v3.18 — the share URL is only a capability for recordings the owner has
    explicitly marked as shared. Before this, any signed-in member holding the id
    could open any recording."""
    if not actor or actor == "?":
        return False
    if _rec_can_edit(actor, rec):
        return True
    return _rec_visibility(rec) == "shared"


# v3.16 — fetch a PREVIEW of a shared AI conversation. Only public share pages of
# known assistants are fetched (allow-list), which also prevents the endpoint from
# being used to probe internal addresses (SSRF) with a user-supplied URL.
_LINK_FETCH_HOSTS = ("chatgpt.com", "chat.openai.com", "claude.ai", "gemini.google.com",
                     "aistudio.google.com", "g.co", "perplexity.ai", "www.perplexity.ai",
                     "poe.com", "copilot.microsoft.com")


def _fetch_link_preview(url: str) -> dict:
    """Best-effort: title + text excerpt from a public AI share page.
    Returns {ok, title, excerpt, chars, error}. Never raises."""
    try:
        import urllib.request as _ureq
        from urllib.parse import urlparse
        host = (urlparse(url).hostname or "").lower()
        if host not in _LINK_FETCH_HOSTS:
            return {"ok": False, "error": f"preview not fetched ({host or 'unknown host'} "
                                          "is not a known AI share site — the link is still saved)"}
        req = _ureq.Request(url, headers={
            "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"),
            "Accept-Language": "en-US,en;q=0.9"})
        with _ureq.urlopen(req, timeout=20) as r:
            raw = r.read(3_000_000).decode("utf-8", "replace")
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:120]}"}
    try:
        title = ""
        m = re.search(r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)', raw, re.I) \
            or re.search(r"<title[^>]*>(.*?)</title>", raw, re.I | re.S)
        if m:
            title = re.sub(r"\s+", " ", m.group(1)).strip()[:160]
        desc = ""
        m2 = re.search(r'<meta[^>]+(?:property|name)=["\'](?:og:description|description)["\']'
                       r'[^>]+content=["\']([^"\']+)', raw, re.I)
        if m2:
            desc = re.sub(r"\s+", " ", m2.group(1)).strip()[:400]
        # visible text (works when the page is server-rendered, e.g. ChatGPT shares)
        body = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", raw)
        body = re.sub(r"(?s)<[^>]+>", " ", body)
        body = re.sub(r"&(nbsp|amp|quot|#39|lt|gt);", " ", body)
        body = re.sub(r"\s+", " ", body).strip()
        # Many share pages (Gemini, Claude) render the conversation with JavaScript,
        # so a plain fetch returns only the app shell / sign-in scaffold. Storing that
        # as a "snapshot" would be misleading, so detect it and report a real failure.
        low = body.lower()
        shell = any(k in low for k in (
            "enable javascript", "requires javascript", "javascript is disabled",
            "direct access to google ai", "sign in to continue", "you need to sign in"))
        if len(body) < 400 or (shell and len(body) < 2500):
            return {"ok": False, "chars": len(body),
                    "error": ("that page builds its conversation with JavaScript, so only an empty "
                              "page shell came back (%d characters). The link is saved — use "
                              "“Paste the conversation text” to keep the content." % len(body))}
        excerpt = (desc + "  " if desc else "") + body[:4000]
        return {"ok": True, "title": title, "excerpt": excerpt.strip()[:4000],
                "chars": len(body)}
    except Exception as e:
        return {"ok": False, "error": f"parse failed: {type(e).__name__}"}


def _browser_capture_possible(url: str) -> bool:
    """Only allow-listed share hosts, and only if a browser engine is present."""
    try:
        from urllib.parse import urlparse
        if (urlparse(url).hostname or "").lower() not in _LINK_FETCH_HOSTS:
            return False
        from . import share_capture
        return share_capture.available()
    except Exception:
        return False


def _capture_link_in_browser(rid: str, url: str) -> None:
    """Background: render the share page and store the conversation it contains.

    Runs off the request because a browser render takes roughly 10 s. Only ever
    replaces a preview the user did not paste themselves.
    """
    try:
        from . import share_capture
        res = share_capture.render(url)
    except Exception as e:
        res = {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:120])}
    store = _read_recordings()
    rec = store.get(rid)
    if not rec or rec.get("preview_source") == "pasted":
        return                      # deleted, or the user supplied the text meanwhile
    text = (res.get("text") or "").strip()
    # a rendered page that produced almost nothing did not load; but a genuinely
    # short shared answer is legitimate, so this threshold is far below the one
    # used to detect an un-rendered shell from a plain HTTP fetch
    if res.get("ok") and len(text) >= 60:
        rec["preview"] = text[:200_000]
        rec["preview_source"] = "browser"
        rec["preview_error"] = None
        rec["capture_status"] = "done"
        rec["fetched_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        # only replace the placeholder title ("Gemini conversation"), never a
        # title the user typed themselves
        if not rec.get("title") or rec["title"].endswith(" conversation"):
            t = (res.get("title") or "").strip()
            if t and t != (res.get("page_title") or ""):
                rec["title"] = t[:140]
        log.info(f"[recordings] browser-captured {rid}: {len(text)} chars "
                 f"in {res.get('secs')}s")
    else:
        rec["capture_status"] = "failed"
        rec["preview_error"] = (
            "could not read that page even with a browser (%s) — open the share "
            "page, copy the conversation, and use “Paste the conversation text”"
            % (res.get("error") or ("only %d characters were visible" % len(text))))
        log.info(f"[recordings] browser capture failed for {rid}: {rec['preview_error'][:90]}")
    store[rid] = rec
    _write_recordings(store)


def _link_source(url: str) -> str:
    u = url.lower()
    for host, name in (("chatgpt.com", "ChatGPT"), ("chat.openai", "ChatGPT"),
                       ("claude.ai", "Claude"), ("gemini.google", "Gemini"),
                       ("aistudio.google", "Gemini"), ("bard.google", "Gemini"),
                       ("perplexity", "Perplexity"), ("poe.com", "Poe"),
                       ("copilot.microsoft", "Copilot")):
        if host in u:
            return name
    return "link"


def _serve_with_range(request: Request, path: Path, media_type: str):
    """Serve a media file with HTTP Range support so <video>/<audio> can seek."""
    from starlette.responses import StreamingResponse
    size = path.stat().st_size
    rng = request.headers.get("range") or request.headers.get("Range")
    base_hdr = {"Accept-Ranges": "bytes", "Cache-Control": "private, max-age=3600"}
    m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
    if not m:
        return FileResponse(str(path), media_type=media_type, headers=base_hdr)
    start = int(m.group(1)) if m.group(1) else 0
    end = int(m.group(2)) if m.group(2) else size - 1
    end = min(end, size - 1)
    start = min(start, end)
    length = end - start + 1

    def _iter():
        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk
    hdr = dict(base_hdr)
    hdr.update({"Content-Range": f"bytes {start}-{end}/{size}",
                "Content-Length": str(length)})
    return StreamingResponse(_iter(), status_code=206, media_type=media_type, headers=hdr)


@app.post("/api/recordings")
async def api_recordings_create(request: Request):
    """v3.11 — save an uploaded screen/voice recording (multipart: file, title?,
    kind?, note?, transcript?, duration?). Returns its id + media/view URLs."""
    actor = _actor_from_request(request)
    if not actor or actor == "?":
        raise HTTPException(401, "sign in to save recordings")
    form = await request.form()
    uf = form.get("file")
    if uf is None or not hasattr(uf, "read"):
        raise HTTPException(400, "no file")
    data = await uf.read()
    if not data:
        raise HTTPException(400, "empty recording")
    if len(data) > 500 * 1024 * 1024:
        raise HTTPException(413, "recording too large (500MB max)")
    mime = (getattr(uf, "content_type", None) or "video/webm").split(";")[0].strip()
    ext = _REC_EXT.get(mime, ".webm")
    rid = "rec_" + time.strftime("%Y%m%d%H%M%S") + "_" + _secrets.token_hex(4)
    _RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(_RECORDINGS_DIR / (rid + ext), "wb") as f:
        f.write(data)
    kind = str(form.get("kind") or ("voice" if mime.startswith("audio") else "screen"))[:20]
    # v3.13 (B): the ACTION TRACE recorded alongside the media — timestamped
    # clicks/keys/navigation captured inside our own pages while recording. This
    # is the structured half of "record the interface": a video shows WHAT
    # happened, the trace says WHICH control at WHICH second — the input an agent
    # would need to replay/assist later (prof: "agent function to help user click").
    trace = []
    try:
        _t = json.loads(str(form.get("trace") or "[]"))
        if isinstance(_t, list):
            for ev in _t[:2000]:
                if isinstance(ev, dict):
                    trace.append({"t": round(float(ev.get("t") or 0), 2),
                                  "type": str(ev.get("type") or "")[:16],
                                  "label": str(ev.get("label") or "")[:120],
                                  "sel": str(ev.get("sel") or "")[:160],
                                  "page": str(ev.get("page") or "")[:120]})
    except Exception:
        trace = []
    meta = {"id": rid, "owner": actor, "kind": kind, "mime": mime, "ext": ext,
            "size": len(data), "visibility": "private",   # v3.18 — opt in to sharing
            "title": (str(form.get("title") or "").strip()[:140]
                      or ("Recording " + time.strftime("%Y-%m-%d %H:%M"))),
            "note": str(form.get("note") or "").strip()[:2000],
            "transcript": str(form.get("transcript") or "").strip()[:20000],
            "duration": str(form.get("duration") or "")[:12],
            "trace": trace,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    # v3.13 (A3): auto-transcribe on save with the self-hosted Whisper (same model
    # the voice chat uses), like the lab repo's "Submitting & Transcribing…".
    if not meta["transcript"] and str(form.get("transcribe") or "1") not in ("0", "false"):
        try:
            _wm = _get_whisper()
            if _wm is not None:
                _p = str(_RECORDINGS_DIR / (rid + ext))

                def _do_tx():
                    segs, _i = _wm.transcribe(_p, beam_size=1)
                    return "".join(s.text for s in segs).strip()
                async with _LAB_INFER_SEM:
                    meta["transcript"] = (await _asyncio.to_thread(_do_tx))[:20000]
        except Exception as e:
            log.warning(f"[recordings] auto-transcribe failed for {rid}: {e}")
    store = _read_recordings()
    store[rid] = meta
    _write_recordings(store)
    log.info(f"[recordings] {actor} saved {rid} ({len(data)} bytes, {mime})")
    return {"ok": True, "id": rid, "media_url": f"/api/recordings/{rid}/media",
            "view_url": f"/r/{rid}"}


@app.post("/api/recordings/link")
async def api_recordings_link(request: Request):
    """v3.11 — save a pasted external AI share link (ChatGPT/Claude/Gemini) as a
    reference. We store the link + note; we do NOT scrape it (prof: manual is
    fine when agent-fetch is unreliable)."""
    actor = _actor_from_request(request)
    if not actor or actor == "?":
        raise HTTPException(401, "sign in first")
    try:
        body = await request.json()
    except Exception:
        body = {}
    url = str(body.get("url") or "").strip()[:2000]
    if not re.match(r"^https?://", url):
        raise HTTPException(400, "paste a valid http(s) link")
    pasted = str(body.get("text") or "").strip()[:200_000]
    rid = "lnk_" + time.strftime("%Y%m%d%H%M%S") + "_" + _secrets.token_hex(4)
    # try to capture a readable snapshot so the entry is useful later even if the
    # share link is revoked — honest about it when the page can't be read. Text the
    # user pasted always wins: it is the conversation itself, not a page scrape.
    prev = await _asyncio.to_thread(_fetch_link_preview, url)
    saved = pasted or (prev.get("excerpt") or "")[:4000]
    ok = bool(pasted) or bool(prev.get("ok"))
    meta = {"id": rid, "owner": actor, "kind": "link", "ext_link": url,
            "source": _link_source(url), "visibility": "private",
            "title": (str(body.get("title") or "").strip()[:140]
                      or (prev.get("title") or "").strip()[:140]
                      or (_link_source(url) + " conversation")),
            "note": str(body.get("note") or "").strip()[:2000],
            "preview": saved,
            "preview_source": ("pasted" if pasted else ("fetched" if prev.get("ok") else None)),
            "preview_error": (None if ok else prev.get("error")),
            "fetched_at": (time.strftime("%Y-%m-%d %H:%M:%S") if ok else None),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    # v3.19 — when a plain fetch only saw the page shell, open the page in a real
    # browser instead (JS-built conversations are invisible to a fetch). It takes
    # ~10 s, so it runs after the reply and the entry updates itself.
    escalate = (not ok) and _browser_capture_possible(url)
    if escalate:
        meta["capture_status"] = "capturing"
        meta["preview_error"] = ("reading the page in a browser — this takes a few "
                                 "seconds, the entry updates itself")
    store = _read_recordings()
    store[rid] = meta
    _write_recordings(store)
    if escalate:
        _threading.Thread(target=_capture_link_in_browser, args=(rid, url),
                          name="linkcapture", daemon=True).start()
    return {"ok": True, "id": rid, "preview_ok": ok,
            "title": meta["title"],
            "chars": len(pasted) if pasted else (prev.get("chars") or 0),
            "preview_source": meta["preview_source"],
            "capture_status": meta.get("capture_status"),
            "preview_error": meta["preview_error"]}


@app.get("/api/recordings")
def api_recordings_list(request: Request):
    """v3.11 — list the current user's recordings + links (admins see all)."""
    actor = _actor_from_request(request)
    admin = _is_admin(actor)
    fields = ("id", "owner", "title", "kind", "mime", "size", "duration",
              "transcript", "note", "ext_link", "source", "created_at", "trace",
              "preview", "preview_error", "preview_source", "fetched_at", "visibility",
              "capture_status")
    rows = [{k: r.get(k) for k in fields} for r in _read_recordings().values()
            if admin or r.get("owner") == actor]
    # a capture interrupted by a restart would otherwise leave the row spinning
    # forever; report it as failed once it is clearly too old to still be running
    for r in rows:
        if r.get("capture_status") == "capturing":
            try:
                age = time.time() - time.mktime(time.strptime(r.get("created_at") or "",
                                                              "%Y-%m-%d %H:%M:%S"))
            except Exception:
                age = 0
            if age > 300:
                r["capture_status"] = "failed"
                r["preview_error"] = ("reading the page did not finish (the server was "
                                      "restarted) — use “Paste the conversation text”, "
                                      "or save the link again to retry")
        # a stored conversation can be 200,000 characters; send an excerpt here and
        # let the row fetch the rest on demand (`/api/recordings/{id}/text`)
        pv = r.get("preview") or ""
        r["preview_chars"] = len(pv)
        if len(pv) > _PREVIEW_EXCERPT:
            r["preview"] = pv[:_PREVIEW_EXCERPT]
    rows.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return {"ok": True, "n": len(rows), "recordings": rows,
            "me": actor, "is_admin": admin}


@app.get("/api/recordings/{rid}/text")
def api_recordings_text(request: Request, rid: str):
    """v3.19.3 — the full stored conversation, fetched only when a row is expanded."""
    actor = _actor_from_request(request)
    if not re.match(r"^[A-Za-z0-9_]+$", rid):
        raise HTTPException(400, "bad id")
    rec = _read_recordings().get(rid)
    if not rec:
        raise HTTPException(404, "not found")
    if not _rec_can_view(actor, rec):
        raise HTTPException(403, "this entry is private to the person who saved it")
    txt = rec.get("preview") or ""
    return {"ok": True, "id": rid, "chars": len(txt), "text": txt,
            "source": rec.get("preview_source"), "fetched_at": rec.get("fetched_at")}


@app.get("/api/recordings/{rid}/media")
def api_recordings_media(request: Request, rid: str):
    """v3.11 — stream a saved recording (Range-enabled). Auth is enforced by the
    middleware; the unguessable id acts as a capability URL within the platform."""
    actor = _actor_from_request(request)
    if not re.match(r"^[A-Za-z0-9_]+$", rid):
        raise HTTPException(400, "bad id")
    rec = _read_recordings().get(rid)
    if not rec or rec.get("kind") == "link":
        raise HTTPException(404, "not found")
    if not _rec_can_view(actor, rec):
        raise HTTPException(403, "this recording is private to the person who made it")
    p = _RECORDINGS_DIR / (rid + rec.get("ext", ".webm"))
    if not p.is_file():
        raise HTTPException(404, "file missing")
    return _serve_with_range(request, p, rec.get("mime") or "video/webm")


@app.post("/api/recordings/{rid}/delete")
async def api_recordings_delete(request: Request, rid: str):
    """v3.11 — delete a recording (owner or admin only — same rule as datasets)."""
    actor = _actor_from_request(request)
    store = _read_recordings()
    rec = store.get(rid)
    if not rec:
        raise HTTPException(404, "not found")
    if not _rec_can_edit(actor, rec):
        raise HTTPException(403, "you can only delete recordings you made "
                                 f"(this one is {rec.get('owner') or 'unknown'}'s)")
    if rec.get("ext"):
        try:
            (_RECORDINGS_DIR / (rid + rec["ext"])).unlink(missing_ok=True)
        except Exception:
            pass
    store.pop(rid, None)
    _write_recordings(store)
    return {"ok": True, "id": rid}


@app.post("/api/recordings/{rid}/update")
async def api_recordings_update(request: Request, rid: str):
    """v3.11 — rename / edit the note of a recording (owner or admin)."""
    actor = _actor_from_request(request)
    try:
        body = await request.json()
    except Exception:
        body = {}
    store = _read_recordings()
    rec = store.get(rid)
    if not rec:
        raise HTTPException(404, "not found")
    if not _rec_can_edit(actor, rec):
        raise HTTPException(403, "not yours to edit")
    if "title" in body:
        rec["title"] = str(body["title"]).strip()[:140] or rec.get("title")
    if "note" in body:
        rec["note"] = str(body["note"]).strip()[:2000]
    if "visibility" in body:
        v = str(body["visibility"]).strip().lower()
        if v not in ("private", "shared"):
            raise HTTPException(400, "visibility must be 'private' or 'shared'")
        rec["visibility"] = v
        log.info(f"[recordings] {actor} set {rid} to {v}")
    if "text" in body:
        # attach (or replace) the conversation text on a link saved earlier, for
        # share pages whose content a plain fetch cannot read
        txt = str(body["text"]).strip()[:200_000]
        rec["preview"] = txt
        rec["preview_source"] = "pasted" if txt else None
        rec["preview_error"] = None if txt else rec.get("preview_error")
        rec["fetched_at"] = time.strftime("%Y-%m-%d %H:%M:%S") if txt else None
    store[rid] = rec
    _write_recordings(store)
    return {"ok": True, "id": rid, "title": rec.get("title"),
            "visibility": _rec_visibility(rec),
            "chars": len(rec.get("preview") or "")}


_RECORDINGS_PAGE = r'''<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Recordings</title><style>
 :root{--ink:#0f172a;--mut:#64748b;--line:#e3e7ef;--accent:#059669}
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;background:#f5f7fa;color:var(--ink)}
 .top{background:#0b1220;padding:10px 16px}.top a{display:inline-block;text-decoration:none;background:#1e293b;color:#93c5fd;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px;margin-right:8px}
 .hero{background:linear-gradient(135deg,#0f172a,#1e293b);color:#fff;padding:1.3rem 2rem}.hero h1{margin:0 0 .3rem;font-size:21px}.hero .sub{opacity:.85;font-size:13px}
 .wrap{padding:1.2rem 2rem;max-width:960px;margin:0 auto}
 .card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:16px}
 .card h3{margin:0 0 4px;font-size:15px}.card .hint{color:var(--mut);font-size:12.5px;margin-bottom:12px}
 .recbtns{display:flex;gap:10px;flex-wrap:wrap}
 .rb{border:1px solid var(--line);background:#fff;border-radius:12px;padding:12px 16px;font-size:14px;font-weight:600;color:var(--ink);cursor:pointer;display:inline-flex;align-items:center;gap:8px;transition:background .12s,border-color .12s,transform .1s}
 .rb:hover{background:#f0fdf4;border-color:#86efac;transform:translateY(-1px)}
 .rb .em{font-size:18px}
 .live{display:none;align-items:center;gap:14px;flex-wrap:wrap;margin-top:6px}
 .dot{width:12px;height:12px;border-radius:50%;background:#dc2626;animation:pulse 1s infinite}
 @keyframes pulse{50%{opacity:.35}}
 .stopb{border:0;background:#dc2626;color:#fff;font-weight:700;padding:9px 16px;border-radius:10px;cursor:pointer;font-size:14px}
 .prev{display:none;margin-top:12px}
 .prev video,.prev audio{width:100%;max-height:340px;border-radius:10px;background:#000}
 .saverow{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:10px}
 .saverow input{flex:1;min-width:180px;border:1px solid #cbd5e1;border-radius:9px;padding:9px 11px;font-size:14px}
 .save{border:0;background:var(--accent);color:#fff;font-weight:700;padding:9px 18px;border-radius:10px;cursor:pointer;font-size:14px}
 .disc{border:1px solid #e2e8f0;background:#fff;color:#64748b;font-weight:600;padding:9px 14px;border-radius:10px;cursor:pointer}
 .linkrow{display:flex;gap:8px;flex-wrap:wrap}
 .linkrow input{flex:1;min-width:220px;border:1px solid #cbd5e1;border-radius:9px;padding:9px 11px;font-size:14px}
 .addl{border:0;background:#2563eb;color:#fff;font-weight:700;padding:9px 16px;border-radius:10px;cursor:pointer}
 .item{border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:12px}
 .item .h{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
 .item .ti{font-weight:700;font-size:14px;border:1px solid transparent;border-radius:6px;padding:2px 6px;margin:-2px -6px;background:transparent}
 .item .ti:focus{border-color:#cbd5e1;background:#fff;outline:0}
 .kind{font-size:10px;font-weight:700;padding:2px 8px;border-radius:999px;background:#eef2ff;color:#4338ca;text-transform:uppercase;letter-spacing:.3px}
 .kind.voice{background:#fef9c3;color:#a16207}.kind.link{background:#dcfce7;color:#166534}.kind.screen{background:#e0e7ff;color:#4338ca}
 .meta{color:var(--mut);font-size:12px}
 .item video,.item audio{width:100%;max-height:300px;border-radius:9px;margin-top:10px;background:#000}
 .acts{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}
 .btn{border:1px solid var(--line);background:#fff;border-radius:8px;padding:6px 12px;font-size:12.5px;font-weight:600;color:#475569;cursor:pointer}
 .btn:hover{background:#f8fafc}.btn.del{color:#dc2626;border-color:#fecaca}
 .btn.copy.ok{background:#dcfce7;color:#166534;border-color:#86efac}
 .tx{margin-top:8px;font-size:12.5px;line-height:1.55;color:#cbd5e1;background:#111a2e;border:1px solid #1e293b;border-radius:8px;padding:10px 12px;max-height:220px;overflow:auto;white-space:pre-wrap;word-break:break-word}
 .empty{color:var(--mut);font-size:13px;text-align:center;padding:20px;border:1px dashed var(--line);border-radius:12px}
 a.ext{color:#2563eb;font-weight:600;text-decoration:none}
 /* Loom-style floating recorder bar (stays visible while you work elsewhere) */
 .fbar{position:fixed;left:50%;transform:translateX(-50%);bottom:22px;z-index:99998;display:none;
   align-items:center;gap:14px;background:rgba(10,15,26,.95);border:1px solid rgba(255,255,255,.16);
   border-radius:999px;padding:10px 16px;box-shadow:0 18px 44px rgba(0,0,0,.55);
   -webkit-backdrop-filter:blur(12px);backdrop-filter:blur(12px)}
 .fbar.on{display:flex}
 .fbar .fdot{width:11px;height:11px;border-radius:50%;background:#ef4444;animation:pulse 1s infinite}
 .fbar .flabel{font-size:13px;font-weight:600;color:#e2e8f4}
 .fbar .ftime{font-family:ui-monospace,Menlo,monospace;font-size:13px;color:#34d399}
 .fbar .fstop{border:0;background:#dc2626;color:#fff;font-weight:700;padding:7px 14px;border-radius:999px;cursor:pointer;font-size:13px}
 .fbar .fsteps{font-size:11.5px;color:#94a3b8}
 .live video{width:100%;max-width:340px;border-radius:10px;background:#000;margin-top:8px}
 @media(max-width:640px){.wrap{padding:1rem}.hero{padding:1rem}
   .fbar{box-sizing:border-box;left:12px;right:12px;width:auto;max-width:none;transform:none;
     border-radius:14px;justify-content:space-between;gap:8px;padding:10px 12px}
   .fbar .flabel{font-size:12px}.fbar .fsteps{display:none}}
</style></head><body>
<div class="top"><a href="/">&larr; Projects</a><a href="/guide">Guide</a></div>
<div class="hero"><h1>&#127909; Recordings</h1><div class="sub">Record your screen or voice &mdash; a session with strong AI, a demo, any interface &mdash; save it, and share a link. Nothing is uploaded until you press Save.</div></div>
<div class="wrap">
 <div class="card">
  <h3>New recording</h3>
  <div class="hint"><b>One click starts it.</b> Your browser then asks what to share &mdash; pick
   <b>Entire Screen</b> to record everything, including apps outside the browser. A timer and a
   <b>Stop</b> button stay on screen. While recording, links here open in a new tab so this page keeps
   the recording running. Nothing is uploaded until you press Save. On phones use Camera or Voice.<br>
   <b>To narrate, use “Record screen + my voice”</b> &mdash; plain screen capture records only the sound
   the shared screen or tab plays, never your microphone (that is how the browser works, not a setting).
   The page tells you which sounds it is capturing once recording starts.</div>
  <div class="recbtns" id="recbtns">
   <button class="rb" onclick="startHere('screenmic')" style="border-color:#34d399"><span class="em">&#128421;</span>+&#127908; Record screen + my voice</button>
   <button class="rb" onclick="startHere('screen')"><span class="em">&#128421;</span> Screen only (no microphone)</button>
   <button class="rb" onclick="startHere('video')"><span class="em">&#127909;</span> Record video (camera)</button>
   <button class="rb" onclick="startHere('voice')"><span class="em">&#127908;</span> Voice only</button>
   <button class="rb" onclick="document.getElementById('upfile').click()"><span class="em">&#11014;</span> Upload a recording</button>
   <input id="upfile" type="file" accept="video/*,audio/*" style="display:none" onchange="uploadExisting(this)">
  </div>
  <label class="hint" id="popModeLbl" style="display:flex;align-items:center;gap:8px;margin-top:10px;cursor:pointer">
   <input type="checkbox" id="popMode" onchange="savePopMode()" style="width:16px;height:16px;flex:0 0 auto">
   <span>Advanced: run the recorder in a <b>separate small window</b> instead &mdash; it keeps recording even
    if you navigate away in this tab, but you must click <b>Start</b> once more in that window.</span>
  </label>
  <div class="hint" id="iosHint" style="display:none;margin-top:10px;border-left:3px solid #34d399;padding-left:10px">
   <b>On iPhone / iPad:</b> web pages cannot capture the screen (an Apple restriction — no browser or
   extension can, only iOS itself). Use <b>Control Centre &rarr; Screen Recording</b>, then come back and press
   <b>&#11014; Upload a recording</b> — it is stored, transcribed and gets a share link just like an in-app
   recording. <b>Camera</b> and <b>Voice</b> recording work directly here.
  </div>
  <div id="upmsg" class="hint" style="display:none;margin-top:8px"></div>
  <div class="live" id="live"><span class="dot"></span><b id="elapsed">00:00</b><span class="meta" id="livekind"></span><button class="stopb" onclick="stopRec()">&#9209; Stop</button>
   <video id="camprev" muted autoplay playsinline style="display:none"></video></div>
  <div class="prev" id="prev"></div>
  <div class="saverow" id="saverow" style="display:none">
   <input id="recTitle" placeholder="Title this recording (optional)">
   <button class="save" onclick="saveRec()" id="saveBtn">Save</button>
   <button class="disc" onclick="discardRec()">Discard</button>
  </div>
 </div>
 <div class="card">
  <h3>&#128279; Keep a ChatGPT / Claude / Gemini conversation with this project</h3>
  <div class="hint"><b>What is this for?</b> When you solve something with an outside AI &mdash; it fixed your
   code, explained a result, suggested an approach &mdash; that conversation is part of how the work was done.
   Save its link here so it stays with the project: you (or your advisor) can reopen it later to see
   <i>where an idea came from</i>, and teammates can read it instead of repeating the same questions.<br>
   <b>How:</b> in ChatGPT/Claude/Gemini click <b>Share</b> &rarr; <b>Copy link</b> &rarr; paste it below.<br>
   <b>What we store:</b> the link, plus a <b>text snapshot of that public share page</b> when we can read it,
   so the content survives even if the link is later revoked. We read only the page the link points to
   &mdash; never your AI account, and never anything private.<br>
   <b>Note:</b> some share pages (often Gemini and Claude) build the conversation in your browser with
   JavaScript, so a server fetch sees an empty page. When that happens we say so instead of saving a blank
   snapshot &mdash; then just select the conversation, copy it, and paste it below to keep the full text.</div>
  <div class="linkrow"><input id="linkUrl" placeholder="https://chatgpt.com/share/..."><input id="linkTitle" placeholder="What was it about? (optional)" style="flex:0 0 220px"><button class="addl" onclick="addLink()">Save link</button></div>
  <div style="margin-top:10px">
   <button class="btn" onclick="toggleLinkText()" id="ltTog" style="font-size:12px">&#9998; Paste the conversation text (optional)</button>
   <div id="ltWrap" style="display:none;margin-top:8px">
    <textarea id="linkText" rows="6" placeholder="Select the conversation on the share page, copy it, and paste it here. This is stored exactly as pasted, and is what teammates will read."
      style="width:100%;padding:10px;border-radius:10px"></textarea>
    <div class="hint" style="margin-top:6px">Pasted text always wins over what we could fetch &mdash; it is the
     conversation itself rather than a page scrape.</div>
   </div>
  </div>
 </div>
 <div class="card">
  <h3>Your library</h3>
  <div id="lib"><div class="empty">loading&hellip;</div></div>
 </div>
</div>
<div class="fbar" id="fbar">
 <span class="fdot"></span><span class="flabel" id="fkind">Recording</span>
 <span class="ftime" id="ftime">00:00</span>
 <span class="fsteps" id="fsteps"></span>
 <button class="fstop" onclick="stopRec()">&#9632; Stop</button>
</div>
<script>
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];});}
function fmtSize(n){ n=+n||0; if(n<1024)return n+' B'; if(n<1048576)return (n/1024).toFixed(0)+' KB'; return (n/1048576).toFixed(1)+' MB'; }
var _stream=null,_rec=null,_chunks=[],_blob=null,_kind='screen',_t0=0,_timer=null;
// screen capture builds a stream from several sources; keep the originals so they
// can all be stopped, and remember which audio actually made it in
var _srcStreams=[],_actx=null,_hasMic=false,_hasSys=false,_micDenied=false;
function pickMime(video){
  var c = video ? ['video/webm;codecs=vp9,opus','video/webm;codecs=vp8,opus','video/webm','video/mp4']
                : ['audio/webm;codecs=opus','audio/webm','audio/mp4'];
  for(var i=0;i<c.length;i++){ if(window.MediaRecorder && MediaRecorder.isTypeSupported(c[i])) return c[i]; }
  return '';
}
// v3.15.1 — on iOS no browser can capture the screen (Apple restriction), so tell
// the user what DOES work there instead of failing silently.
(function(){
  var canScreen = !!(navigator.mediaDevices && navigator.mediaDevices.getDisplayMedia);
  if(!canScreen){
    var h=document.getElementById('iosHint'); if(h)h.style.display='block';
    ['screen','screenmic'].forEach(function(m){
      document.querySelectorAll('.rb').forEach(function(b){
        if(new RegExp(m==='screen'?'Record screen':'Screen \\+ mic').test(b.textContent)){
          b.style.opacity='.45'; b.title='Screen capture is not available in this browser (iOS restriction) — use Upload a recording';
        }});
    });
  }
})();
// upload a recording made elsewhere (e.g. the iPhone screen recorder)
async function uploadExisting(inp){
  var f=inp.files&&inp.files[0]; if(!f)return;
  var msg=document.getElementById('upmsg'); msg.style.display='block';
  msg.textContent='uploading “'+f.name+'” ('+Math.round(f.size/1048576*10)/10+' MB) — transcribing after upload…';
  var fd=new FormData();
  fd.append('file', f, f.name);
  fd.append('title', f.name.replace(/\.[^.]+$/,''));
  fd.append('kind', (f.type||'').indexOf('audio')===0 ? 'voice' : 'screen');
  try{
    var r=await fetch('/api/recordings',{method:'POST',credentials:'include',body:fd});
    var d=await r.json();
    if(r.ok&&d.ok){ msg.innerHTML='✅ saved — <a class="ext" href="/r/'+d.id+'">open share page</a>'; loadLibrary(); }
    else { msg.textContent='❌ '+((d&&(d.detail||d.error))||('HTTP '+r.status)); }
  }catch(e){ msg.textContent='❌ '+e.message; }
  inp.value='';
}
// v3.17 — ONE CLICK starts recording on this page. A usability test showed the
// previous flow (open a small window, find it, click Start there) stalled people
// who did not notice the second window: two clicks and a window to hunt for.
// Recording in the page keeps the browser's own permission prompt as the only
// step after the click. The separate window is still available as an option for
// people who need to navigate this tab while recording.
function savePopMode(){
  try{ localStorage.setItem('grl_popmode', document.getElementById('popMode').checked?'1':'0'); }catch(e){}
}
(function(){ try{ if(localStorage.getItem('grl_popmode')==='1')
  document.getElementById('popMode').checked=true; }catch(e){} })();
function startHere(mode){
  var cb=document.getElementById('popMode');
  if(cb && cb.checked) return openRecorder(mode);
  return startRec(mode);
}
// While recording in the page, unloading this document stops the capture. Send
// link clicks to a new tab instead, so browsing the platform cannot kill a
// recording in progress, and guard the tab against accidental closing.
function _recNavGuard(e){
  var a=e.target && e.target.closest ? e.target.closest('a[href]') : null;
  if(!a) return;
  var href=a.getAttribute('href')||'';
  if(!href || href.charAt(0)==='#' || /^(javascript:|mailto:|tel:|blob:)/i.test(href)) return;
  if(a.target==='_blank' || a.hasAttribute('download')) return;
  e.preventDefault(); e.stopPropagation();
  try{ window.open(a.href,'_blank','noopener'); }catch(err){ location.href=a.href; }
}
function _recBeforeUnload(e){ e.preventDefault(); e.returnValue=''; return ''; }
// Publish the same state the popup publishes, so the global floating bar (injected
// on every page) shows this in-page recording too, its Stop works from any tab, and
// clicks made in other tabs still land in the action trace.
var _PCH=null; try{ _PCH=new BroadcastChannel('grl_rec'); }catch(e){}
var _t0ms=0,_label='';
function pubState(o){
  try{ localStorage.setItem('grl_rec', JSON.stringify(o)); }catch(e){}
  if(_PCH){ try{ _PCH.postMessage({type:'state'}); }catch(e){} }
}
function pubLive(){ if(_rec) pubState({active:true,kind:_label,t0:_t0ms,steps:_trace.length}); }
window.addEventListener('storage',function(e){ if(e.key==='grl_rec_stop' && _rec) stopRec(); });
if(_PCH) _PCH.onmessage=function(e){
  var d=e.data||{};
  if(d.type==='stopRequest' && _rec) return stopRec();
  // traces broadcast by OTHER pages (this page records its own clicks locally)
  if(d.type==='trace' && _rec && d.ev && d.ev.page!==location.pathname) _trace.push(d.ev);
};
function keepPageAlive(on){
  if(on){ document.addEventListener('click',_recNavGuard,true);
          window.addEventListener('beforeunload',_recBeforeUnload); }
  else  { document.removeEventListener('click',_recNavGuard,true);
          window.removeEventListener('beforeunload',_recBeforeUnload); }
}
// v3.15 — open the recorder in its own window so it survives navigation in the
// main window. Falls back to in-page recording if the popup is blocked.
function openRecorder(mode){
  var w=520,h=210;
  var y=(screen.height-h-80), x=(screen.width-w-40);
  var win=window.open('/recorder?mode='+encodeURIComponent(mode),'grl_recorder',
    'width='+w+',height='+h+',left='+x+',top='+y+',menubar=no,toolbar=no,location=no,status=no,resizable=yes');
  if(!win){ alert('Your browser blocked the recorder window — allow pop-ups for this site, or use the in-page recorder.');
    return startRec(mode); }
  try{ win.focus(); }catch(e){}
}
window.addEventListener('message',function(e){ if(e.data&&e.data.grlSaved) loadLibrary(); });
async function startRec(mode){
  if(_rec){ return; }
  _kind = mode==='voice' ? 'voice' : (mode==='video' ? 'video' : 'screen');
  _hasMic=false; _hasSys=false; _micDenied=false; _srcStreams=[];
  try{
    if(mode==='voice'){
      _stream = await navigator.mediaDevices.getUserMedia({audio:true});
    } else if(mode==='video'){
      // camera + mic, with a live preview (works on phones too)
      _stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'}, audio:true});
      var cp=document.getElementById('camprev'); if(cp){ cp.srcObject=_stream; cp.style.display='block'; }
    } else {
      if(!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia){ alert('Screen recording is not supported in this browser. Try Chrome/Edge on desktop, or use "Record video (camera)" / Voice on a phone.'); return; }
      var disp = await navigator.mediaDevices.getDisplayMedia({video:true, audio:true});
      var mic = null;
      if(mode==='screenmic'){
        try{ mic = await navigator.mediaDevices.getUserMedia(
               {audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true}}); }
        catch(e){ _micDenied = true; }
      }
      // MediaRecorder encodes only the FIRST audio track of a stream, so simply
      // adding the microphone next to the shared-audio track silently dropped the
      // voice. Mix both sources into a single track with Web Audio instead.
      var sysT = disp.getAudioTracks(), micT = mic ? mic.getAudioTracks() : [], aTrack = null;
      if(sysT.length && micT.length){
        try{
          _actx = new (window.AudioContext||window.webkitAudioContext)();
          var dest = _actx.createMediaStreamDestination();
          _actx.createMediaStreamSource(new MediaStream(sysT)).connect(dest);
          _actx.createMediaStreamSource(new MediaStream(micT)).connect(dest);
          aTrack = dest.stream.getAudioTracks()[0];
        }catch(e){ aTrack = micT[0]; }   // mixing unavailable — keep the voice
      } else if(micT.length){ aTrack = micT[0]; }
      else if(sysT.length){ aTrack = sysT[0]; }
      _srcStreams = [disp, mic];
      _hasMic = !!micT.length; _hasSys = !!sysT.length;
      _stream = new MediaStream(aTrack ? [disp.getVideoTracks()[0], aTrack]
                                       : [disp.getVideoTracks()[0]]);
      // stop if the user ends screen-share from the browser chrome
      var vt=disp.getVideoTracks()[0]; if(vt) vt.onended=function(){ stopRec(); };
    }
  }catch(e){
    // dismissing the browser's own picker is a normal choice, not a failure —
    // an alert there reads as "this is broken"
    var nm=(e&&e.name)||'';
    var msg=document.getElementById('upmsg');
    if(nm==='NotAllowedError'||nm==='AbortError'){
      if(msg){ msg.style.display='block';
        msg.innerHTML='Recording was not started (you closed the share dialog, or the browser blocked it). '
          +'Press a record button to try again — in the dialog choose <b>Entire Screen</b>, a window, or a tab, then <b>Share</b>.'; }
    } else if(msg){
      msg.style.display='block';
      msg.textContent='Could not start recording: '+(e.message||nm||'unknown error');
    } else { alert('Could not start: '+(e.message||nm)); }
    return;
  }
  var video = mode!=='voice';
  traceStart();
  var mt = pickMime(video);
  _chunks=[]; _blob=null;
  _rec = mt ? new MediaRecorder(_stream,{mimeType:mt}) : new MediaRecorder(_stream);
  _rec.ondataavailable=function(e){ if(e.data&&e.data.size) _chunks.push(e.data); };
  _rec.onstop=function(){
    _blob = new Blob(_chunks,{type:(_rec.mimeType||mt||(video?'video/webm':'audio/webm'))});
    showPreview(video);
  };
  _rec.start();
  // name what is actually being captured, so a missing voice track is visible
  // immediately rather than discovered when the recording is played back
  var label = mode==='voice' ? 'voice' : (mode==='video' ? 'camera'
      : (mode==='screenmic'
           ? (_hasMic ? (_hasSys ? 'screen + your voice + screen audio' : 'screen + your voice')
                      : 'screen — MICROPHONE BLOCKED')
           : (_hasSys ? 'screen + screen audio (no microphone)' : 'screen only (no sound)')));
  var note=document.getElementById('upmsg');
  if(note){
    if(mode==='screenmic' && !_hasMic){
      note.style.display='block';
      note.innerHTML='&#9888; <b>Your microphone was not captured</b> ('
        +(_micDenied?'the browser blocked it':'no microphone track was returned')
        +'), so your voice will not be in this recording. Stop, allow the microphone for this site '
        +'(padlock icon in the address bar &rarr; Microphone &rarr; Allow), and start again.';
    } else if(mode==='screen'){
      note.style.display='block';
      note.innerHTML='Recording the screen'+(_hasSys?' and the audio the shared screen/tab plays':'')
        +'. <b>Your microphone is not included</b> — to narrate, stop and use '
        +'<b>&#128421;+&#127908; Screen + mic</b> instead.';
    } else if(mode==='screenmic'){
      note.style.display='block';
      note.innerHTML='&#127908; Recording your voice'+(_hasSys?' mixed with the audio the shared screen/tab plays':'')+'.';
    }
  }
  document.getElementById('recbtns').style.display='none';
  document.getElementById('live').style.display='flex';
  document.getElementById('livekind').textContent = label;
  document.getElementById('fkind').textContent = 'Recording '+label;
  document.getElementById('prev').style.display='none';
  document.getElementById('saverow').style.display='none';
  keepPageAlive(true);   // this document owns the capture — do not let it unload
  _t0=performance.now(); _t0ms=Date.now(); _label=label;
  pubLive();             // the global floating bar renders from this state
  tick();
  _timer=setInterval(tick,500);
}
function tick(){ var s=Math.floor((performance.now()-_t0)/1000); var m=Math.floor(s/60); var ss=s%60;
  var txt=(m<10?'0':'')+m+':'+(ss<10?'0':'')+ss;
  var el=document.getElementById('elapsed'); if(el)el.textContent=txt;
  var ft=document.getElementById('ftime'); if(ft)ft.textContent=txt;
  var fs=document.getElementById('fsteps'); if(fs)fs.textContent=_trace.length?(_trace.length+' step(s)'):'';
  pubLive(); }
function stopRec(){
  if(_timer){ clearInterval(_timer); _timer=null; }
  keepPageAlive(false);
  pubState({active:false});
  traceStop();
  try{ if(_rec && _rec.state!=='inactive') _rec.stop(); }catch(e){}
  try{ if(_stream) _stream.getTracks().forEach(function(t){ t.stop(); }); }catch(e){}
  // the mixed track is not the capture itself — stop the sources it was built from
  try{ _srcStreams.forEach(function(s){ if(s) s.getTracks().forEach(function(t){ t.stop(); }); }); }catch(e){}
  try{ if(_actx){ _actx.close(); _actx=null; } }catch(e){}
  _srcStreams=[];
  var cp=document.getElementById('camprev'); if(cp){ cp.srcObject=null; cp.style.display='none'; }
  document.getElementById('live').style.display='none';
  document.getElementById('fbar').classList.remove('on');
  document.getElementById('recbtns').style.display='flex';
}
// ---- ACTION TRACE (B): capture what the user does INSIDE our pages while
// recording — timestamped clicks/keys/navigation. The video shows what happened;
// the trace says which control at which second (the input an agent needs later).
var _trace=[],_traceOn=false,_traceHandlers=null;
function _elLabel(el){
  if(!el)return '';
  var t=(el.innerText||el.value||el.getAttribute&&(el.getAttribute('aria-label')||el.getAttribute('title')||el.getAttribute('placeholder'))||'').trim();
  return t.replace(/\s+/g,' ').slice(0,80);
}
function _elSel(el){
  if(!el||!el.tagName)return '';
  var s=el.tagName.toLowerCase();
  if(el.id)s+='#'+el.id;
  else if(el.className&&typeof el.className==='string'&&el.className.trim())s+='.'+el.className.trim().split(/\s+/).slice(0,2).join('.');
  return s.slice(0,150);
}
function traceStart(){
  _trace=[]; _traceOn=true;
  var onClick=function(e){ if(!_traceOn)return;
    var el=e.target&&e.target.closest?(e.target.closest('button,a,input,select,textarea,[onclick],.rb,.toolbtn')||e.target):e.target;
    _trace.push({t:(performance.now()-_t0)/1000,type:'click',label:_elLabel(el),sel:_elSel(el),page:location.pathname}); };
  var onKey=function(e){ if(!_traceOn)return;
    if(e.key==='Enter'||e.key==='Escape'||(e.metaKey||e.ctrlKey))
      _trace.push({t:(performance.now()-_t0)/1000,type:'key',label:(e.ctrlKey?'Ctrl+':'')+(e.metaKey?'Cmd+':'')+e.key,sel:_elSel(e.target),page:location.pathname}); };
  document.addEventListener('click',onClick,true);
  document.addEventListener('keydown',onKey,true);
  _traceHandlers={c:onClick,k:onKey};
}
function traceStop(){ _traceOn=false;
  if(_traceHandlers){ document.removeEventListener('click',_traceHandlers.c,true);
    document.removeEventListener('keydown',_traceHandlers.k,true); _traceHandlers=null; } }
function showPreview(video){
  var p=document.getElementById('prev'); p.style.display='block';
  var url=URL.createObjectURL(_blob);
  p.innerHTML = video ? ('<video src="'+url+'" controls playsinline></video>') : ('<audio src="'+url+'" controls></audio>');
  document.getElementById('saverow').style.display='flex';
  _recDur = document.getElementById('elapsed').textContent;
  _recVideo = video;
}
var _recDur='', _recVideo=true;
function discardRec(){ _blob=null; document.getElementById('prev').innerHTML=''; document.getElementById('prev').style.display='none'; document.getElementById('saverow').style.display='none'; document.getElementById('recTitle').value=''; _rec=null; }
async function saveRec(){
  if(!_blob){ alert('Nothing to save yet.'); return; }
  var btn=document.getElementById('saveBtn'); btn.disabled=true; btn.textContent='Saving & transcribing…';
  var ext = (_blob.type.indexOf('mp4')>=0)?'mp4':(_recVideo?'webm':(_blob.type.indexOf('ogg')>=0?'ogg':'webm'));
  var fd=new FormData();
  fd.append('file', _blob, 'recording.'+ext);
  fd.append('title', document.getElementById('recTitle').value||'');
  fd.append('kind', _kind||(_recVideo?'screen':'voice'));
  fd.append('duration', _recDur||'');
  fd.append('trace', JSON.stringify(_trace||[]));
  try{
    var r=await fetch('/api/recordings',{method:'POST',credentials:'include',body:fd});
    var d=await r.json();
    if(r.ok && d.ok){ discardRec(); _rec=null; loadLibrary();
      // say plainly that it worked — the panel simply disappearing left people
      // unsure whether anything had been stored
      var m=document.getElementById('upmsg');
      if(m){ m.style.display='block';
        m.innerHTML='&#9989; <b>Saved.</b> It is in <b>Your library</b> below. '
          +'<a class="ext" href="/r/'+d.id+'" target="_blank" rel="noopener">Open its share page &#8599;</a>'; }
    }
    else { alert((d&&(d.detail||d.error))||'save failed'); }
  }catch(e){ alert('save error: '+e.message); }
  btn.disabled=false; btn.textContent='Save';
}
function toggleLinkText(){
  var w=document.getElementById('ltWrap'), on=w.style.display==='none';
  w.style.display=on?'block':'none';
  document.getElementById('ltTog').innerHTML=(on?'✕ Hide the text box':'✎ Paste the conversation text (optional)');
  if(on) document.getElementById('linkText').focus();
}
async function addLink(){
  var u=document.getElementById('linkUrl').value.trim(); if(!u){ document.getElementById('linkUrl').focus(); return; }
  var t=document.getElementById('linkTitle').value.trim();
  var x=document.getElementById('linkText').value.trim();
  var btn=document.querySelector('.addl'); if(btn){ btn.disabled=true; btn.textContent='Saving…'; }
  try{ var r=await fetch('/api/recordings/link',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:u,title:t,text:x})});
    var d=await r.json();
    if(r.ok&&d.ok){ document.getElementById('linkUrl').value=''; document.getElementById('linkTitle').value='';
      document.getElementById('linkText').value=''; loadLibrary();
      if(!d.preview_ok) alert('Link saved, but the page content could not be read:\n\n'+(d.preview_error||'unknown reason')+'\n\nTip: open the share page, select the conversation, copy it, and use “Paste the conversation text”.');
    }
    else alert((d&&(d.detail||d.error))||'could not add link');
  }catch(e){ alert(''+e); }
  if(btn){ btn.disabled=false; btn.textContent='Save link'; }
}
// grow the box to its full height, pulling the rest of the text if the listing
// only carried an excerpt
async function expandTx(id, needsFetch, btn){
  var box=document.getElementById('tx_'+id), span=document.getElementById('txt_'+id);
  if(!box) return;
  if(box.dataset.open==='1'){
    box.style.maxHeight='220px'; box.dataset.open='';
    btn.innerHTML='&#11021; Expand'; box.scrollTop=0; return;
  }
  if(needsFetch && box.dataset.full!=='1'){
    btn.disabled=true; btn.textContent='Loading…';
    try{ var r=await fetch('/api/recordings/'+id+'/text',{credentials:'include'});
      var d=await r.json();
      if(r.ok&&d.ok){ span.textContent=d.text; box.dataset.full='1'; }
      else { btn.disabled=false; btn.textContent='could not load'; return; }
    }catch(e){ btn.disabled=false; btn.textContent='could not load'; return; }
    btn.disabled=false;
  }
  box.style.maxHeight='none'; box.dataset.open='1';
  btn.innerHTML='&#11014; Collapse';
}
async function addText(id){
  var t=prompt('Paste the conversation text for this link (it will be stored exactly as pasted):','');
  if(t===null) return; t=t.trim(); if(!t) return;
  try{ var r=await fetch('/api/recordings/'+id+'/update',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:t})});
    var d=await r.json(); if(r.ok&&d.ok) loadLibrary(); else alert((d&&(d.detail||d.error))||'could not save the text');
  }catch(e){ alert(''+e); }
}
async function setVis(id,to,quiet){
  if(to==='shared' && !quiet && !confirm('Make this recording shareable?\n\nAnyone signed in to this platform who has '
      +'the link will be able to watch and download it. You can switch it back to Private at any time.')) return;
  try{ var r=await fetch('/api/recordings/'+id+'/update',{method:'POST',credentials:'include',
        headers:{'Content-Type':'application/json'},body:JSON.stringify({visibility:to})});
    var d=await r.json(); if(r.ok&&d.ok) loadLibrary(); else alert((d&&(d.detail||d.error))||'could not change this');
  }catch(e){ alert(''+e); }
}
function copyShare(id,btn,vis){
  if(vis!=='shared'){
    if(!confirm('This recording is Private — the link will not open for anyone else.\n\n'
      +'Switch it to Shared and copy the link?')) return;
    return setVis(id,'shared',true).then(function(){ copyShare(id,btn,'shared'); });
  }
  var url=location.origin+'/r/'+id;
  var done=function(){ btn.textContent='Copied!'; btn.classList.add('ok'); setTimeout(function(){ btn.textContent='Copy share link'; btn.classList.remove('ok'); },1500); };
  if(navigator.clipboard&&navigator.clipboard.writeText){ navigator.clipboard.writeText(url).then(done,function(){ prompt('Copy this link:',url); }); }
  else { prompt('Copy this link:',url); }
}
async function delRec(id){ if(!confirm('Delete this recording?'))return;
  try{ var r=await fetch('/api/recordings/'+id+'/delete',{method:'POST',credentials:'include'}); var d=await r.json();
    if(r.ok&&d.ok) loadLibrary(); else alert((d&&(d.detail||d.error))||'delete failed'); }catch(e){ alert(''+e); } }
async function renameRec(id,el){ var t=el.textContent.trim();
  try{ await fetch('/api/recordings/'+id+'/update',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:t})}); }catch(e){} }
// while any entry is being read by the browser, refresh the library until it is
// done — bounded so a stuck capture cannot poll forever
var _pollT=null,_pollN=0;
function _pollCapture(){
  if(_pollT) return;
  _pollN=0;
  _pollT=setInterval(function(){
    _pollN++;
    if(_pollN>20){ clearInterval(_pollT); _pollT=null; return; }
    loadLibrary(true);
  },4000);
}
function _pollStop(){ if(_pollT){ clearInterval(_pollT); _pollT=null; } }
function libItem(r){
  var media='';
  if(r.kind==='link'){
    // entries saved before the shell-detection fix can hold a few dozen characters of
    // sign-in scaffold; show them as unreadable rather than as a snapshot. This only
    // applies to those old HTTP-fetched entries — a browser capture or pasted text is
    // real content however short, and a brief conversation IS brief.
    if(r.preview && !r.preview_source && r.preview.length<400){
      r.preview_error = r.preview_error || 'that page builds its conversation with JavaScript, so only an empty page shell was captured ('+r.preview.length+' characters) — use “Paste the conversation text” to keep the content.';
      r.preview = '';
    }
    var lbl = r.preview_source==='pasted' ? 'Conversation text (pasted by you)'
            : (r.preview_source==='browser' ? 'Conversation read from the share page'
                                            : 'Saved snapshot of the share page');
    var pv, addBtn='';
    if(r.capture_status==='capturing'){
      // a browser is opening the page right now — the row refreshes itself
      _pollCapture();
      pv = '<div class="meta" style="margin-top:6px">&#8987; <b>Reading the conversation in a browser…</b>'
         + ' about 10 seconds — the text appears here on its own.</div>';
    } else {
      if(r.preview){
        // show the conversation itself, scrollable, with the rest one click away —
        // a fixed 600-character cut left no way to read what had been captured
        var total = r.preview_chars || r.preview.length;
        var more  = total > r.preview.length;
        pv = '<div class="tx" id="tx_'+r.id+'"><b>'+lbl+'</b> ('+(r.fetched_at||'')+', '+total+' chars):<br>'
           + '<span id="txt_'+r.id+'">'+esc(r.preview)+'</span></div>'
           + '<div style="margin-top:6px;display:flex;gap:8px;flex-wrap:wrap">'
           + '<button class="btn" style="font-size:12px" onclick="expandTx(\''+r.id+'\','+(more?'true':'false')+',this)">'
           + (more ? '&#128214; Read all '+total+' characters' : '&#11021; Expand') + '</button>'
           + '<a class="btn" style="font-size:12px;text-decoration:none" href="/r/'+r.id+'" target="_blank" rel="noopener">Open as a page &#8599;</a>'
           + '</div>';
      } else {
        pv = r.preview_error ? ('<div class="meta" style="margin-top:6px">&#9888; '+esc(r.preview_error)+'</div>') : '';
      }
      addBtn = '<button class="btn" onclick="addText(\''+r.id+'\')" style="margin-top:6px;font-size:12px">'+(r.preview?'&#9998; Replace the saved text':'&#9998; Paste the conversation text')+'</button>';
    }
    media = '<div style="margin-top:8px"><a class="ext" href="'+esc(r.ext_link)+'" target="_blank" rel="noopener">'+esc(r.ext_link)+' &#8599;</a></div>'+pv+addBtn;
  } else if(((r.mime||'').indexOf('audio')>=0 && r.kind!=='video') || r.kind==='voice'){
    media = '<audio src="/api/recordings/'+r.id+'/media" controls preload="metadata"></audio>';
  } else {
    media = '<video src="/api/recordings/'+r.id+'/media" controls preload="metadata" playsinline></video>';
  }
  var badge='<span class="kind '+esc(r.kind||'screen')+'">'+esc(r.source||r.kind||'screen')+'</span>';
  var sub=[]; if(r.duration)sub.push(esc(r.duration)); if(r.size)sub.push(fmtSize(r.size)); sub.push(esc(r.created_at||''));
  // who can open this one — stated on every row, because "I have the link" used to
  // be enough for any signed-in member to watch someone else's recording
  var vis = (r.visibility==='shared') ? 'shared' : 'private';
  var visBtn = '<button class="btn" onclick="setVis(\''+r.id+'\',\''+(vis==='shared'?'private':'shared')+'\')" '
    + 'title="Click to change who can open this" style="'
    + (vis==='shared' ? 'border-color:#f59e0b;color:#fbbf24' : 'border-color:#34d399;color:#34d399')+'">'
    + (vis==='shared' ? '&#128279; Shared — anyone signed in with the link'
                      : '&#128274; Private — only you')+'</button>';
  var share = r.kind==='link' ? '' : '<button class="btn copy" onclick="copyShare(\''+r.id+'\',this,\''+vis+'\')">Copy share link</button>';
  var tx = r.transcript ? ('<div class="tx"><b>Transcript:</b> '+esc(r.transcript)+'</div>') : '';
  var steps = (r.trace&&r.trace.length) ? ('<div class="meta" style="margin-top:6px">&#128279; '+r.trace.length+' action step(s) recorded &middot; <a class="ext" href="/r/'+r.id+'">view timeline &rarr;</a></div>') : '';
  var note = r.note ? ('<div class="meta" style="margin-top:6px">'+esc(r.note)+'</div>') : '';
  return '<div class="item"><div class="h"><span class="ti" contenteditable="true" onblur="renameRec(\''+r.id+'\',this)">'+esc(r.title||'Recording')+'</span>'+badge+'</div>'
    +'<div class="meta">'+sub.join(' &middot; ')+'</div>'+media+steps+tx+note
    +'<div class="acts">'+visBtn+share+'<button class="btn del" onclick="delRec(\''+r.id+'\')">Delete</button></div></div>';
}
async function loadLibrary(fromPoll){
  var box=document.getElementById('lib');
  try{ var r=await fetch('/api/recordings',{credentials:'include'}); var d=await r.json();
    var rows=(d&&d.recordings)||[];
    if(!rows.length){ _pollStop(); box.innerHTML='<div class="empty">No recordings yet. Record your screen or voice above &mdash; or paste an AI share link.</div>'; return; }
    // stop polling once nothing is still being read
    if(!rows.some(function(x){ return x.capture_status==='capturing'; })) _pollStop();
    box.innerHTML=rows.map(libItem).join('');
  }catch(e){ if(!fromPoll) box.innerHTML='<div class="empty">could not load</div>'; }
}
loadLibrary();
</script></body></html>'''


_RECORDER_POPUP = r'''<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Recorder</title><style>
 *{box-sizing:border-box}
 body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
   background:#0b1220;color:#e2e8f4;display:flex;align-items:center;justify-content:center;
   height:100vh;padding:14px}
 .box{width:100%;text-align:center}
 .row{display:flex;align-items:center;justify-content:center;gap:12px;flex-wrap:wrap}
 .dot{width:12px;height:12px;border-radius:50%;background:#ef4444;animation:pulse 1s infinite}
 @keyframes pulse{50%{opacity:.3}}
 .kind{font-weight:700;font-size:14px}
 .time{font-family:ui-monospace,Menlo,monospace;font-size:20px;color:#34d399;font-weight:700}
 .steps{font-size:12px;color:#94a3b8}
 button{border:0;border-radius:10px;padding:10px 18px;font-size:14px;font-weight:700;cursor:pointer}
 .start{background:#10b981;color:#fff}
 .stop{background:#dc2626;color:#fff}
 .hint{font-size:11.5px;color:#94a3b8;margin-top:10px;line-height:1.5}
 .ok{color:#6ee7b7;font-weight:700}
 .err{color:#fca5a5;font-size:12px;margin-top:8px}
 input{width:100%;margin-top:10px;padding:8px 10px;border-radius:8px;border:1px solid #334155;
   background:#111c30;color:#e2e8f4;font-size:13px}
</style></head><body>
<div class="box" id="box">
 <div class="row"><span class="kind" id="kind">Ready</span></div>
 <div class="hint" id="hint">Click start — then go back to the main window and work normally.
   This little window keeps recording and stays visible.</div>
 <div class="row" style="margin-top:12px"><button class="start" id="go">&#9679; Start recording</button></div>
 <div class="err" id="err"></div>
</div>
<script>
var MODE=new URLSearchParams(location.search).get('mode')||'screen';
var LABEL={screen:'screen (no microphone)',screenmic:'screen + your voice',video:'camera',voice:'voice'}[MODE]||MODE;
var rec=null,stream=null,chunks=[],t0=0,timer=null,trace=[],blob=null,recVideo=(MODE!=='voice');
var srcStreams=[],actx=null;   // screen capture is assembled from several sources
var CH=null; try{ CH=new BroadcastChannel('grl_rec'); }catch(e){}
document.getElementById('kind').textContent='Record '+LABEL;
function state(o){ try{ localStorage.setItem('grl_rec', JSON.stringify(o)); }catch(e){}
  if(CH) try{ CH.postMessage({type:'state',data:o}); }catch(e){} }
function mimeFor(v){var c=v?['video/webm;codecs=vp9,opus','video/webm;codecs=vp8,opus','video/webm','video/mp4']
  :['audio/webm;codecs=opus','audio/webm','audio/mp4'];
  for(var i=0;i<c.length;i++){if(window.MediaRecorder&&MediaRecorder.isTypeSupported(c[i]))return c[i];}return '';}
function fmt(s){var m=Math.floor(s/60),x=s%60;return (m<10?'0':'')+m+':'+(x<10?'0':'')+x;}
// collect trace events broadcast by ANY page in the main window
if(CH) CH.onmessage=function(e){ var m=e.data||{};
  if(m.type==='trace'&&t0){ trace.push(m.ev); }
  if(m.type==='stopRequest'){ stopRec(); } };
window.addEventListener('storage',function(e){ if(e.key==='grl_rec_stop'&&t0) stopRec(); });
document.getElementById('go').onclick=async function(){
  var err=document.getElementById('err'); err.textContent='';
  try{
    if(MODE==='voice'){ stream=await navigator.mediaDevices.getUserMedia({audio:true}); }
    else if(MODE==='video'){ stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'},audio:true}); }
    else{
      if(!navigator.mediaDevices||!navigator.mediaDevices.getDisplayMedia){
        err.innerHTML='This browser cannot capture the screen.<br>On <b>iPhone/iPad</b> no browser or extension can '
          +'(Apple only allows it from iOS itself): use <b>Control Centre &rarr; Screen Recording</b>, then '
          +'<b>Upload a recording</b> on the Recordings page.<br>On a computer use <b>Chrome, Edge or Safari</b>. '
          +'<b>Camera</b> and <b>Voice</b> recording work here.';
        return; }
      var disp=await navigator.mediaDevices.getDisplayMedia({video:true,audio:true});
      var mic=null;
      if(MODE==='screenmic'){ try{ mic=await navigator.mediaDevices.getUserMedia(
        {audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true}}); }catch(e2){} }
      // MediaRecorder encodes only the first audio track, so the microphone must be
      // mixed with the shared audio rather than appended beside it
      var sysT=disp.getAudioTracks(), micT=mic?mic.getAudioTracks():[], aTrack=null;
      if(sysT.length && micT.length){
        try{ actx=new (window.AudioContext||window.webkitAudioContext)();
             var dest=actx.createMediaStreamDestination();
             actx.createMediaStreamSource(new MediaStream(sysT)).connect(dest);
             actx.createMediaStreamSource(new MediaStream(micT)).connect(dest);
             aTrack=dest.stream.getAudioTracks()[0];
        }catch(e3){ aTrack=micT[0]; }
      } else if(micT.length){ aTrack=micT[0]; } else if(sysT.length){ aTrack=sysT[0]; }
      srcStreams=[disp,mic];
      if(MODE==='screenmic' && !micT.length){
        err.innerHTML='&#9888; Microphone not captured — your voice will NOT be recorded. '
          +'Allow the microphone for this site and start again.';
      }
      stream=new MediaStream(aTrack?[disp.getVideoTracks()[0],aTrack]:[disp.getVideoTracks()[0]]);
      var vt=disp.getVideoTracks()[0]; if(vt) vt.onended=function(){ stopRec(); };
    }
  }catch(e){ err.textContent='Could not start: '+e.message; return; }
  var mt=mimeFor(recVideo); chunks=[];
  rec = mt? new MediaRecorder(stream,{mimeType:mt}) : new MediaRecorder(stream);
  rec.ondataavailable=function(e){ if(e.data&&e.data.size) chunks.push(e.data); };
  rec.onstop=function(){ blob=new Blob(chunks,{type:(rec.mimeType||mt||(recVideo?'video/webm':'audio/webm'))}); showSave(); };
  rec.start(); t0=Date.now();
  state({active:true,t0:t0,kind:LABEL});
  document.getElementById('box').innerHTML=
    '<div class="row"><span class="dot"></span><span class="kind">Recording '+LABEL+'</span>'
    +'<span class="time" id="tm">00:00</span><span class="steps" id="st"></span></div>'
    +'<div class="row" style="margin-top:12px"><button class="stop" onclick="stopRec()">&#9632; Stop &amp; save</button></div>'
    +'<div class="hint">Switch to the main window and work normally — recording continues.</div>';
  timer=setInterval(function(){ var s=Math.floor((Date.now()-t0)/1000);
    var tm=document.getElementById('tm'); if(tm)tm.textContent=fmt(s);
    var st=document.getElementById('st'); if(st)st.textContent=trace.length?(trace.length+' step(s)'):'';
    state({active:true,t0:t0,kind:LABEL,steps:trace.length});
  },500);
};
function stopRec(){
  if(timer){clearInterval(timer);timer=null;}
  try{ if(rec&&rec.state!=='inactive') rec.stop(); }catch(e){}
  try{ if(stream) stream.getTracks().forEach(function(t){t.stop();}); }catch(e){}
  try{ srcStreams.forEach(function(s){ if(s) s.getTracks().forEach(function(t){t.stop();}); }); }catch(e){}
  try{ if(actx){ actx.close(); actx=null; } }catch(e){}
  srcStreams=[];
  state({active:false});
}
function showSave(){
  var secs=Math.floor((Date.now()-t0)/1000);
  document.getElementById('box').innerHTML=
    '<div class="kind">Recorded '+fmt(secs)+' &middot; '+LABEL+'</div>'
    +'<input id="ti" placeholder="Title (optional)">'
    +'<div class="row" style="margin-top:10px"><button class="start" id="sv">Save</button>'
    +'<button class="stop" onclick="window.close()">Discard</button></div>'
    +'<div class="hint" id="msg">Saving also transcribes it automatically.</div>';
  document.getElementById('sv').onclick=async function(){
    var b=this; b.disabled=true; b.textContent='Saving…';
    var msg=document.getElementById('msg'); msg.textContent='uploading + transcribing…';
    var ext=(blob.type.indexOf('mp4')>=0)?'mp4':(recVideo?'webm':'webm');
    var fd=new FormData();
    fd.append('file',blob,'recording.'+ext);
    fd.append('title',(document.getElementById('ti').value||''));
    fd.append('kind',(MODE==='voice'?'voice':(MODE==='video'?'video':'screen')));
    fd.append('duration',fmt(secs));
    fd.append('trace',JSON.stringify(trace||[]));
    try{
      var r=await fetch('/api/recordings',{method:'POST',credentials:'include',body:fd});
      var d=await r.json();
      if(r.ok&&d.ok){ msg.innerHTML='<span class="ok">&#10003; Saved.</span> '
          +'<a href="/r/'+d.id+'" target="_blank" style="color:#93c5fd">open share page</a>';
        b.textContent='Saved'; try{ if(window.opener&&!window.opener.closed) window.opener.postMessage({grlSaved:d.id},'*'); }catch(e){}
        setTimeout(function(){ window.close(); },2500); }
      else { msg.textContent='save failed: '+((d&&(d.detail||d.error))||r.status); b.disabled=false; b.textContent='Save'; }
    }catch(e){ msg.textContent='save error: '+e.message; b.disabled=false; b.textContent='Save'; }
  };
}
window.addEventListener('beforeunload',function(){ state({active:false}); });
</script></body></html>'''


@app.get("/recorder", response_class=HTMLResponse)
def recorder_popup():
    """v3.15 — the recorder lives in its OWN small window so it survives page
    navigation in the main window (a web page cannot keep recording once it is
    unloaded). The popup owns the MediaRecorder, shows the red dot / timer / Stop,
    collects action-trace events broadcast by any page, and uploads on stop."""
    return HTMLResponse(_RECORDER_POPUP,
                        headers={"Cache-Control": "no-store, max-age=0"})


@app.get("/recordings", response_class=HTMLResponse)
def recordings_page():
    """v3.11 — Loom-style recording library + recorder."""
    return HTMLResponse(_RECORDINGS_PAGE, headers={"Cache-Control": "no-store, max-age=0"})


@app.get("/r/{rid}", response_class=HTMLResponse)
def recording_share_page(request: Request, rid: str):
    """v3.11 — share/view page for one recording (auth-gated capability URL)."""
    if not re.match(r"^[A-Za-z0-9_]+$", rid):
        raise HTTPException(400, "bad id")
    rec = _read_recordings().get(rid)
    if not rec:
        raise HTTPException(404, "recording not found")
    if not _rec_can_view(_actor_from_request(request), rec):
        return HTMLResponse(
            '<div style="min-height:100vh;display:flex;align-items:center;justify-content:center;'
            'background:#070b14;color:#e2e8f4;font:15px/1.6 -apple-system,BlinkMacSystemFont,sans-serif">'
            '<div style="max-width:420px;text-align:center;padding:28px">'
            '<div style="font-size:38px">&#128274;</div>'
            '<h1 style="font-size:19px;margin:10px 0 8px">This recording is private</h1>'
            '<p style="color:#94a3b8;margin:0">Only the person who made it can open it. Ask them to switch '
            'it to <b>Shared</b> on their Recordings page, then this link will work.</p></div></div>',
            status_code=403)

    def h(s):
        return (str(s or "").replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;").replace('"', "&quot;"))
    title = h(rec.get("title") or "Recording")
    if rec.get("kind") == "link":
        _pv = rec.get("preview") or ""
        if _pv and rec.get("preview_source") != "pasted" and len(_pv) < 400:
            _pv = ""   # pre-fix entry holding only sign-in scaffold, not a real snapshot
        _pv_lbl = ("Conversation text saved" if rec.get("preview_source") == "pasted"
                   else "Snapshot of the share page saved")
        _pv_html = (f'<div class="tx"><b>{_pv_lbl} {h(rec.get("fetched_at"))}</b><br>'
                    f'{h(_pv)}</div>' if _pv else
                    (f'<p class="note">Only the link is stored — {h(rec.get("preview_error"))}</p>'
                     if rec.get("preview_error") else ""))
        body = (f'<p class="sub">Shared {h(rec.get("source") or "AI")} conversation:</p>'
                f'<p><a class="ext" href="{h(rec.get("ext_link"))}" target="_blank" '
                f'rel="noopener">{h(rec.get("ext_link"))} &#8599;</a></p>{_pv_html}')
    else:
        is_audio = (rec.get("mime") or "").startswith("audio") or rec.get("kind") == "voice"
        tag = "audio" if is_audio else "video"
        extra = "" if is_audio else ' playsinline'
        body = (f'<{tag} id="med" src="/api/recordings/{rid}/media" controls preload="metadata"'
                f'{extra} style="width:100%;max-height:70vh;border-radius:12px;background:#000"></{tag}>')
    # v3.13 (B): the recorded ACTION TRACE as a clickable timeline — each step
    # seeks the media to that moment. Video shows what happened; the trace says
    # which control, when.
    _tr = rec.get("trace") or []
    if _tr:
        _rows = "".join(
            f'<div class="ev" data-t="{e.get("t", 0)}">'
            f'<span class="tt">{int(float(e.get("t") or 0)) // 60:02d}:'
            f'{int(float(e.get("t") or 0)) % 60:02d}</span>'
            f'<span class="ty">{h(e.get("type"))}</span>'
            f'<span class="lb">{h(e.get("label"))}</span></div>'
            for e in _tr[:400])
        body += (f'<div class="trace"><b>Action trace</b> '
                 f'<span class="sub">{len(_tr)} step(s) recorded inside the platform — '
                 f'click one to jump the video there</span>{_rows}</div>'
                 '<script>document.querySelectorAll(".ev").forEach(function(el){'
                 'el.onclick=function(){var m=document.getElementById("med");'
                 'if(m){m.currentTime=parseFloat(el.dataset.t)||0;m.play();}};});</script>')
    tx = (f'<div class="tx"><b>Transcript</b><br>{h(rec.get("transcript"))}</div>'
          if rec.get("transcript") else "")
    note = f'<p class="note">{h(rec.get("note"))}</p>' if rec.get("note") else ""
    meta = " · ".join([x for x in [h(rec.get("duration")), h(rec.get("created_at")),
                                   f"by {h(rec.get('owner'))}"] if x])
    page = f'''<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>
 body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;background:#0b1220;color:#e2e8f0}}
 .bar{{padding:10px 16px}}.bar a{{color:#93c5fd;text-decoration:none;font-weight:600;font-size:13px}}
 .wrap{{max-width:900px;margin:0 auto;padding:1.5rem 1.2rem}}
 h1{{font-size:20px;margin:0 0 4px}} .sub,.meta,.note{{color:#94a3b8;font-size:13px}} .meta{{margin:0 0 16px}}
 .ext{{color:#93c5fd;word-break:break-all}}
 .tx{{margin-top:16px;background:#111a2e;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;font-size:13px;color:#cbd5e1;max-height:400px;overflow:auto;white-space:pre-wrap;word-break:break-word}}
 .note{{margin-top:12px}}
 .trace{{margin-top:16px;background:#111a2e;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;max-height:340px;overflow:auto}}
 .trace b{{font-size:13px}} .trace .sub{{color:#94a3b8;font-size:12px;margin-left:6px}}
 .ev{{display:flex;gap:10px;align-items:baseline;padding:6px 8px;border-radius:8px;cursor:pointer;font-size:12.5px}}
 .ev:hover{{background:rgba(16,185,129,.14)}}
 .ev .tt{{color:#34d399;font-family:ui-monospace,Menlo,monospace;flex:0 0 46px}}
 .ev .ty{{color:#93c5fd;flex:0 0 62px}} .ev .lb{{color:#cbd5e1}}
</style></head><body>
<div class="bar"><a href="/recordings">&larr; Recordings</a></div>
<div class="wrap"><h1>{title}</h1><div class="meta">{meta}</div>{body}{note}{tx}</div>
</body></html>'''
    return HTMLResponse(page, headers={"Cache-Control": "no-store, max-age=0"})


@app.post("/api/cluster/request")
async def api_cluster_request(request: Request):
    """A signed-in member asks an admin for cluster (GPU) access."""
    actor = _actor_from_request(request)
    if _can_use_cluster(actor):
        return JSONResponse({"ok": True, "already": True,
                             "msg": "You already have cluster access."})
    try:   # ensure the requester is in the users table so admins see them in /users
        from . import db as _dbu
        _dbu.upsert_user(actor, auth_provider="basic")
    except Exception:
        pass
    reqs = _read_cluster_requests()
    reqs[actor] = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        _write_cluster_requests(reqs)
    except Exception as e:
        raise HTTPException(500, f"could not record request: {e}")
    log.info(f"[cluster] access requested by {actor}")
    return JSONResponse({"ok": True, "msg": "Request sent to administrators."})


# ===========================================================================
# v3.0.138 — Model registry: pick which LLM/VLM each agent role uses (local
# Ollama or DeepSeek/GLM/OpenAI/Anthropic API or a cluster vLLM endpoint).
# Flexible switching done right (see llm_providers.py + docs/PLATFORM_ROADMAP).
# ===========================================================================
_MODEL_CONFIG_FILE = REPO / "results" / "framework" / "model_config.json"
_MODEL_ROLES = {
    "brain": "Agent reasoning / harvest decisions",
    "curation": "Dataset quality judging",
    "labeling_vlm": "VLM captioning / label assist",
    # v3.0.189: the big OPEN model on the cluster for the async dataset AI-review
    # ("Re-review with a big model"). Prof direction: smartest open model, cluster,
    # async. Read by _analysis_cluster_model (bare ollama name).
    "analysis_cluster": "Dataset AI-review (big model, cluster, async)",
}
# v3.0.182: align with models actually deployed on the cluster (gemma4 brain,
# qwen2.5:7b, minicpm-v VLM) — the old gemma2/llava were never deployed, so the
# router would display models that can't answer. See reference_cluster_deployed_models.
# v3.0.189: analysis_cluster default = glm-4.7-flash (30B, deployed+verified on cluster).
_DEFAULT_MODELS = {"brain": "ollama:gemma4", "curation": "ollama:qwen2.5:7b",
                   "labeling_vlm": "ollama:minicpm-v",
                   "analysis_cluster": "ollama:glm-4.7-flash"}
_SUGGESTED_MODELS = [
    "ollama:gemma2:9b", "ollama:qwen2.5:7b", "ollama:llava",
    "deepseek:deepseek-chat", "deepseek:deepseek-reasoner",
    "glm:glm-4-flash", "glm:glm-4.6",
    "openai:gpt-4o-mini", "anthropic:claude-3-5-sonnet-20241022",
    "vllm@http://NODE:8000/v1:deepseek-ai/DeepSeek-V3",
]


def _read_model_config() -> dict:
    cfg = {"roles": dict(_DEFAULT_MODELS)}
    try:
        if _MODEL_CONFIG_FILE.is_file():
            saved = json.load(open(_MODEL_CONFIG_FILE)) or {}
            cfg["roles"].update(saved.get("roles") or {})
    except Exception:
        pass
    return cfg


def _write_model_config(cfg: dict) -> None:
    _MODEL_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(_MODEL_CONFIG_FILE) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, _MODEL_CONFIG_FILE)


# ===========================================================================
# v3.0.156 — MODEL CATALOG. The agent/training model dropdowns are populated
# ONLY from models actually deployed on our cluster (per Harry). New big LLMs
# appear ONLY after a deploy job pulls + verifies them (see /api/models/deploy +
# run_deploy_model.sh). Seed = GROUND TRUTH from the cluster ollama store
# (/ocean/.../byler/ollama/models, verified 2026-06-28): the qwen brains we ran
# first, gemma4 (current brain), deepseek-r1, and the vision-language models —
# plus the YOLO11 training family. Stored as ollama:<tag> so the gateway routes.
# NOTE: deepseek-v4-pro / glm-5.2 etc. are Ollama *cloud* models (cannot be
# self-hosted on our GPUs); the realistic self-hostable "latest strong" picks are
# glm-4.7-flash (30B) and deepseek-v3:671b (huge) — deploy them via /api/models/deploy.
# ===========================================================================
_MODEL_CATALOG_FILE = REPO / "results" / "framework" / "model_catalog.json"
_SEED_CATALOG = {
    # --- training (Ultralytics, run on cluster GPU) ---
    "yolo11n": {"label": "YOLO11-n (fast)", "kind": "vision", "backend": "ultralytics",
                "note": "runs on cluster GPU (verified in training)"},
    "yolo11s": {"label": "YOLO11-s", "kind": "vision", "backend": "ultralytics",
                "note": "runs on cluster GPU"},
    "yolo11m": {"label": "YOLO11-m", "kind": "vision", "backend": "ultralytics",
                "note": "runs on cluster GPU"},
    "yolo11l": {"label": "YOLO11-l (accurate)", "kind": "vision", "backend": "ultralytics",
                "note": "runs on cluster GPU"},
    # --- text LLM brains (ollama, deployed on cluster) ---
    "ollama:gemma4": {"label": "Gemma4 (current brain)", "kind": "llm", "backend": "ollama",
                      "note": "deployed on cluster — harvest brain + on-demand gateway"},
    "ollama:gemma4:e2b": {"label": "Gemma4 e2b", "kind": "llm", "backend": "ollama",
                          "note": "deployed on cluster"},
    "ollama:qwen3:14b": {"label": "Qwen3 14B", "kind": "llm", "backend": "ollama",
                         "note": "deployed on cluster (earlier brain)"},
    "ollama:qwen2.5:7b": {"label": "Qwen2.5 7B", "kind": "llm", "backend": "ollama",
                          "note": "deployed on cluster (first brain family)"},
    "ollama:deepseek-r1:7b": {"label": "DeepSeek-R1 7B (reasoning)", "kind": "llm",
                              "backend": "ollama", "note": "deployed on cluster"},
    # --- vision-language models (ollama, deployed on cluster) ---
    "ollama:llama3.2-vision:11b": {"label": "Llama3.2-Vision 11B (VLM)", "kind": "vlm",
                                   "backend": "ollama", "note": "deployed on cluster"},
    "ollama:minicpm-v": {"label": "MiniCPM-V (VLM)", "kind": "vlm", "backend": "ollama",
                         "note": "deployed on cluster"},
    "ollama:moondream": {"label": "Moondream (small VLM)", "kind": "vlm", "backend": "ollama",
                         "note": "deployed on cluster"},
}


def _read_catalog() -> dict:
    cat = {}
    try:
        if _MODEL_CATALOG_FILE.is_file():
            cat = json.load(open(_MODEL_CATALOG_FILE)) or {}
    except Exception:
        cat = {}
    # Always ensure every genuinely-deployed seed model is present (merge missing
    # keys). This both seeds first-run AND migrates older catalogs that predate a
    # seed expansion — without clobbering models added via /api/models/deploy.
    changed = False
    for k, v in _SEED_CATALOG.items():
        if k not in cat:
            cat[k] = dict(v, status="available", verified_at="seed")
            changed = True
    if changed:
        try:
            _write_catalog(cat)
        except Exception:
            pass
    return cat


def _write_catalog(cat: dict) -> None:
    _MODEL_CATALOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(_MODEL_CATALOG_FILE) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cat, f, indent=2)
    os.replace(tmp, _MODEL_CATALOG_FILE)


def _catalog_add(model_id: str, fields: dict) -> None:
    cat = _read_catalog()
    cat[model_id] = {**cat.get(model_id, {}), **fields,
                     "status": "available",
                     "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _write_catalog(cat)


@app.get("/api/models/catalog")
def api_models_catalog(kind: str = "", include: str = ""):
    """Models actually deployed/run on our cluster — the source for every model
    dropdown. Only status=available models are returned (deploying/failed are
    hidden) unless include=all (admin view on /models). kind= 'vision'|'llm'|'vlm'."""
    cat = _read_catalog()
    show_all = include == "all"
    items = []
    for mid, m in cat.items():
        status = m.get("status", "available")
        if not show_all and status != "available":
            continue   # hide deploying/failed from the selectable dropdowns
        if kind and m.get("kind") != kind:
            continue
        items.append({"id": mid, "label": m.get("label") or mid,
                      "kind": m.get("kind"), "backend": m.get("backend"),
                      "status": status, "note": m.get("note", ""),
                      "verified_at": m.get("verified_at")})
    items.sort(key=lambda x: (x["kind"] or "", x["id"]))
    return JSONResponse({"ok": True, "models": items})


@app.get("/api/models")
def api_models():
    try:
        from . import llm_providers as _llm
        providers = _llm.provider_status()
    except Exception as e:
        providers = {"error": str(e)}
    cfg = _read_model_config()
    roles = {r: {"model": cfg["roles"].get(r, _DEFAULT_MODELS.get(r, "")),
                 "desc": _MODEL_ROLES[r]} for r in _MODEL_ROLES}
    # v3.0.182 (P2): the role router — role -> (model, where), resolved with the
    # live provider status so the UI can show what would ACTUALLY answer + why.
    router = {}
    try:
        from . import model_router as _mr
        for _row in _mr.role_table():
            _res = _mr.resolve(_row["role"], global_roles=(cfg.get("roles") or {}),
                               provider_status=providers)
            router[_row["role"]] = {**_row, "resolved": _res["model"],
                                    "source": _res["source"], "reachable": _res["reachable"]}
    except Exception as e:
        router = {"error": str(e)}
    return JSONResponse({"ok": True, "roles": roles, "providers": providers,
                         "suggested": _SUGGESTED_MODELS, "router": router})


@app.post("/api/models/role")
async def api_set_model_role(request: Request):
    if not _is_admin(_actor_from_request(request)):
        raise HTTPException(403, "Administrators only.")
    try:
        body = await request.json()
    except Exception:
        body = {}
    role = str(body.get("role") or "")
    model = str(body.get("model") or "").strip()
    if role not in _MODEL_ROLES:
        raise HTTPException(400, f"role must be one of {list(_MODEL_ROLES)}")
    if not model or ":" not in model:
        raise HTTPException(400, "model must look like provider:name")
    cfg = _read_model_config()
    cfg["roles"][role] = model
    _write_model_config(cfg)
    log.info(f"[models] {role} -> {model} by {_actor_from_request(request)}")
    return JSONResponse({"ok": True, "role": role, "model": model})


@app.post("/api/models/test")
def api_test_model(request: Request, payload: dict = Body(default={})):
    # v3.0.178: sync def → FastAPI thread-pools it, so the blocking _llm.chat
    # (lab GPU) doesn't stall the event loop / hang the site for others.
    if not _is_admin(_actor_from_request(request)):
        raise HTTPException(403, "Administrators only.")
    body = payload if isinstance(payload, dict) else {}
    model = str(body.get("model") or "").strip()
    prompt = str(body.get("prompt") or "Reply with exactly: OK")
    if not model or ":" not in model:
        raise HTTPException(400, "model must look like provider:name")
    try:
        from . import llm_providers as _llm
        res = _llm.chat(model, prompt, max_tokens=64, timeout=45)
    except Exception as e:
        res = {"ok": False, "error": str(e), "model": model}
    return JSONResponse(res)


# ===========================================================================
# v3.0.142 (roadmap #3) — generic TRAINING submission. Stage an uploaded dataset
# lab→cluster, then submit the whitelisted generic Ultralytics template. On-demand
# (the job runs only while queued), same pattern as harvest. Cluster-gated.
# ===========================================================================
def _stage_dataset_to_cluster(slug: str) -> dict:
    """rsync an uploaded dataset (lab uploads/<slug>) to the cluster shared FS so a
    GPU job can read it. Returns {ok, dest, error}."""
    import subprocess as _sp
    local = _UPLOAD_DIR / slug
    if not local.is_dir():
        return {"ok": False, "error": f"no local dataset at uploads/{slug}"}
    if not _CLUSTER_SSH:
        return {"ok": False, "error": "cluster not configured"}
    rel = f"uploads/{slug}"
    _slurm(["mkdir", "-p", rel], timeout=30)   # login node, shared FS
    data_host = os.environ.get("CLUSTER_DATA_SSH", "byler@data.bridges2.psc.edu")
    rsh = "ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30"
    dest = f"{data_host}:{_CLUSTER_REPO}/{rel}/"
    try:
        r = _sp.run(["rsync", "-az", "-e", rsh, str(local) + "/", dest],
                    env=os.environ.copy(), capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            return {"ok": False, "error": "rsync: " + (r.stderr or "")[-200:]}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return {"ok": True, "dest": f"{_CLUSTER_REPO}/{rel}"}


@app.post("/api/train/submit")
async def api_train_submit(request: Request):
    actor = _actor_from_request(request)
    if not _can_use_cluster(actor):
        raise HTTPException(403, "Cluster (GPU) jobs are restricted to admins / granted users.")
    try:
        body = await request.json()
    except Exception:
        body = {}
    domain = _norm_domain(body.get("domain") or "weed")
    slug = str(body.get("slug") or "").strip()
    if not re.match(r'^[A-Za-z0-9_.-]+$', slug):
        raise HTTPException(400, "bad/missing dataset slug")
    from . import db as _db
    dd = _db.get_domain(domain) or {}
    _require_trainable_modality(dd, "Training")   # v3.0.184 (P3): honest non-vision gate
    task = str(body.get("task") or dd.get("task") or "detection")
    ultra = {"detection": "detect", "segmentation": "segment",
             "classification": "classify"}.get(task, task)
    if ultra not in ("detect", "segment", "classify"):
        raise HTTPException(400, "task must be detection / classification / segmentation")
    model = str(body.get("model") or dd.get("model") or "auto")
    if not model.endswith(".pt"):
        model = "auto"   # let the template pick the right yolo11n-* per task
    # v3.0.153: model picker now comes from the cluster catalog. The dropdown
    # value is a catalog id ("yolo11s") or a bare size ("s"); both → a concrete
    # YOLO11 weight for the task. Only vision/ultralytics ids are trainable here.
    msize = str(body.get("model_size") or body.get("model") or "auto").strip().lower()
    _m = re.match(r'^(?:yolo11)?([nslmx])(?:\.pt)?$', msize)
    if _m:
        _suf = {"classify": "-cls", "segment": "-seg"}.get(ultra, "")
        model = f"yolo11{_m.group(1)}{_suf}.pt"
    # v3.0.148: learning paradigm. Only supervised is wired today; the others are
    # honestly rejected (scaffolded) rather than silently running supervised.
    paradigm = str(body.get("paradigm") or "supervised").strip().lower()
    if paradigm not in ("supervised", ""):
        raise HTTPException(501, f"{paradigm} training is scaffolded, not yet runnable — "
                                 f"only supervised training is live right now.")
    try:
        epochs = max(1, min(int(body.get("epochs") or 20), 300))
    except (TypeError, ValueError):
        epochs = 20
    # v3.0.177: stage (rsync lab→cluster) + sbatch is slow (~40-150s) → run it in
    # the background and return a submit_id immediately so the button never hangs.
    def _do():
        st = _stage_dataset_to_cluster(slug)
        if not st.get("ok"):
            return {"ok": False, "error": "data staging to cluster failed: " + st.get("error", "")}
        data_path = st["dest"] + "/images" if ultra == "classify" else st["dest"] + "/data.yaml"
        _slurm(["bash", "-lc",
                "git fetch origin >/dev/null 2>&1; "
                "git checkout origin/main -- weed_llm_benchmark/run_train_generic.sh 2>/dev/null; "
                "cp -f weed_llm_benchmark/run_train_generic.sh run_train_generic.sh 2>/dev/null; true"],
               timeout=60)
        jobtag = "j" + time.strftime("%m%d%H%M%S")
        export = ",".join(["ALL", f"TRAIN_TASK={ultra}", f"TRAIN_MODEL={model}",
                           f"TRAIN_EPOCHS={epochs}", f"TRAIN_DATA={data_path}",
                           f"TRAIN_DOMAIN={domain}", f"TRAIN_JOBTAG={jobtag}"])
        r = _slurm(["sbatch", f"--export={export}", "run_train_generic.sh"], timeout=25)
        ok = bool(r["ok"]) and "Submitted batch job" in (r.get("stdout") or "")
        result = {"ok": ok, "domain": domain, "task": ultra, "model": model,
                  "epochs": epochs, "data": data_path, "jobtag": jobtag,
                  "msg": (r.get("stdout") or r.get("stderr") or "").strip()}
        _log_action("train_generic", result)
        try:  # v3.0.186 (P4): record the train step on the domain's current round
            from . import db as _dbr
            _dbr.record_round_step(domain, "train", "running" if ok else "failed",
                                   detail={"model": model, "epochs": epochs, "slug": slug},
                                   job=jobtag, actor=actor)
        except Exception:
            pass
        return result
    sid = await _start_bg_submit("train", _do)
    return JSONResponse({"ok": True, "pending": True, "submit_id": sid,
                         "poll": f"/api/submit/status?id={sid}"})


@app.post("/api/eval/submit")
async def api_eval_submit(request: Request):
    """v3.0.175 — the EVALUATOR agent: run Ultralytics model.val() of a model on a
    dataset's val/test split and report metrics. Model 'auto' = this domain's most
    recent trained best.pt, else a base weight (baseline). Cluster-gated + general."""
    actor = _actor_from_request(request)
    if not _can_use_cluster(actor):
        raise HTTPException(403, "Cluster (GPU) jobs are restricted to admins / granted users.")
    try:
        body = await request.json()
    except Exception:
        body = {}
    domain = _norm_domain(body.get("domain") or "weed")
    slug = str(body.get("slug") or "").strip()
    if not re.match(r'^[A-Za-z0-9_.-]+$', slug):
        raise HTTPException(400, "bad/missing dataset slug")
    from . import db as _db
    dd = _db.get_domain(domain) or {}
    _require_trainable_modality(dd, "Evaluation")   # v3.0.184 (P3): honest non-vision gate
    task = str(body.get("task") or dd.get("task") or "detection")
    ultra = {"detection": "detect", "segmentation": "segment",
             "classification": "classify"}.get(task, task)
    if ultra not in ("detect", "segment", "classify"):
        raise HTTPException(400, "task must be detection / classification / segmentation")
    model = str(body.get("model") or "auto")
    msize = str(body.get("model_size") or body.get("model") or "").strip().lower()
    _m = re.match(r'^(?:yolo11)?([nslmx])(?:\.pt)?$', msize)
    if _m:
        _suf = {"classify": "-cls", "segment": "-seg"}.get(ultra, "")
        model = f"yolo11{_m.group(1)}{_suf}.pt"
    elif not model.endswith(".pt"):
        model = "auto"
    # v3.0.177: background the slow stage+sbatch; return a submit_id to poll.
    def _do():
        st = _stage_dataset_to_cluster(slug)
        if not st.get("ok"):
            return {"ok": False, "error": "data staging to cluster failed: " + st.get("error", "")}
        data_path = st["dest"] + "/images" if ultra == "classify" else st["dest"] + "/data.yaml"
        _slurm(["bash", "-lc",
                "git fetch origin >/dev/null 2>&1; "
                "git checkout origin/main -- weed_llm_benchmark/run_eval_generic.sh 2>/dev/null; "
                "cp -f weed_llm_benchmark/run_eval_generic.sh run_eval_generic.sh 2>/dev/null; true"],
               timeout=60)
        jobtag = "e" + time.strftime("%m%d%H%M%S")
        export = ",".join(["ALL", f"EVAL_TASK={ultra}", f"EVAL_MODEL={model}",
                           f"EVAL_DATA={data_path}", f"EVAL_DOMAIN={domain}",
                           f"EVAL_JOBTAG={jobtag}"])
        r = _slurm(["sbatch", f"--export={export}", "run_eval_generic.sh"], timeout=25)
        ok = bool(r["ok"]) and "Submitted batch job" in (r.get("stdout") or "")
        result = {"ok": ok, "domain": domain, "task": ultra, "model": model,
                  "data": data_path, "jobtag": jobtag,
                  "msg": (r.get("stdout") or r.get("stderr") or "").strip()}
        _log_action("eval_generic", result)
        try:  # v3.0.186 (P4): record the eval step on the domain's current round
            from . import db as _dbr
            _dbr.record_round_step(domain, "eval", "running" if ok else "failed",
                                   detail={"model": model, "slug": slug}, job=jobtag,
                                   actor=actor)
        except Exception:
            pass
        return result
    sid = await _start_bg_submit("eval", _do)
    return JSONResponse({"ok": True, "pending": True, "submit_id": sid,
                         "poll": f"/api/submit/status?id={sid}"})


@app.get("/api/eval/result")
def api_eval_result(request: Request, domain: str, jobtag: str):
    """v3.0.190 (P4 part 2): poll a finished eval job's metrics (written by
    run_eval_generic.sh to results/framework/eval_results/<domain>_<jobtag>.json)
    and, when present, record the round's `eval` step as DONE + its metrics — the
    compounding feedback the next collect can read. status ∈ pending | done."""
    actor = _actor_from_request(request)
    dom = _norm_domain(domain)
    if not re.match(r"^[A-Za-z0-9_.-]+$", jobtag):
        raise HTTPException(400, "bad jobtag")
    r = _slurm(["bash", "-lc",
                f"cat results/framework/eval_results/{dom}_{jobtag}.json 2>/dev/null"], timeout=20)
    txt = (r.get("stdout") or "").strip()
    if not txt:
        return JSONResponse({"status": "pending"})
    try:
        d = json.loads(txt)
    except Exception:
        return JSONResponse({"status": "pending"})
    metrics = d.get("metrics") or {}
    try:
        from . import db as _dbr
        _dbr.record_round_step(dom, "eval", "done", metrics=metrics, job=jobtag,
                               detail={"model": d.get("model")}, actor=actor)
    except Exception:
        pass
    return JSONResponse({"status": "done", "metrics": metrics, "model": d.get("model")})


@app.get("/api/train/result")
def api_train_result(request: Request, domain: str, jobtag: str):
    """v3.0.192: poll a finished TRAIN job's metrics (run_train_generic.sh writes
    results/framework/train_results/<domain>_<jobtag>.json) and record the round's
    `train` step DONE + metrics. Mirrors /api/eval/result. status ∈ pending | done."""
    actor = _actor_from_request(request)
    dom = _norm_domain(domain)
    if not re.match(r"^[A-Za-z0-9_.-]+$", jobtag):
        raise HTTPException(400, "bad jobtag")
    r = _slurm(["bash", "-lc",
                f"cat results/framework/train_results/{dom}_{jobtag}.json 2>/dev/null"], timeout=20)
    txt = (r.get("stdout") or "").strip()
    if not txt:
        return JSONResponse({"status": "pending"})
    try:
        d = json.loads(txt)
    except Exception:
        return JSONResponse({"status": "pending"})
    metrics = d.get("metrics") or {}
    try:
        from . import db as _dbr
        _dbr.record_round_step(dom, "train", "done", metrics=metrics, job=jobtag,
                               detail={"model": d.get("model")}, actor=actor)
    except Exception:
        pass
    return JSONResponse({"status": "done", "metrics": metrics, "model": d.get("model")})


@app.get("/api/submit/status")
def api_submit_status(request: Request, id: str):
    """Poll an async train/eval submit. status ∈ pending | done | failed."""
    _ = _actor_from_request(request)
    with _BG_JOBS_LOCK:
        st = _BG_JOBS.get(id)
    return JSONResponse(st or {"status": "unknown"})


# ===========================================================================
# v3.0.143 — self-hosted model GATEWAY (on-demand). An authenticated caller (our
# own API key / session) submits a prompt; the lab server queues a cluster job
# that runs OUR model and writes the answer to a file the server polls. No paid
# API, no persistent server — the user's exact architecture.
# ===========================================================================
@app.post("/api/llm/infer")
def api_llm_infer(request: Request, payload: dict = Body(default={})):
    """Submit an on-demand inference job. Returns a jobtag to poll. v3.0.178: sync
    def (thread-pooled) so the blocking _slurm/SSH doesn't stall the event loop."""
    actor = _actor_from_request(request)   # any authenticated identity (incl. api key)
    body = payload if isinstance(payload, dict) else {}
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(400, "prompt required")
    if len(prompt) > 8000:
        raise HTTPException(400, "prompt too long (max 8000 chars)")
    model = re.sub(r"[^A-Za-z0-9_.:-]", "", str(body.get("model") or "gemma4"))[:60] or "gemma4"
    import base64 as _b64
    pb64 = _b64.b64encode(prompt.encode()).decode()
    jobtag = "i" + time.strftime("%m%d%H%M%S") + _secrets.token_hex(2)
    # write the prompt to the cluster + ensure the job script is present
    stage = ("mkdir -p results/framework/llm_infer; "
             f"echo {pb64} | base64 -d > results/framework/llm_infer/{jobtag}.prompt; "
             "git fetch origin >/dev/null 2>&1; "
             "git checkout origin/main -- weed_llm_benchmark/run_llm_infer.sh 2>/dev/null; "
             "cp -f weed_llm_benchmark/run_llm_infer.sh run_llm_infer.sh 2>/dev/null; true")
    _slurm(["bash", "-lc", stage], timeout=60)
    export = ",".join(["ALL", f"LLM_MODEL={model}", f"LLM_JOBTAG={jobtag}"])
    r = _slurm(["sbatch", f"--export={export}", "run_llm_infer.sh"], timeout=25)
    ok = bool(r["ok"]) and "Submitted batch job" in (r.get("stdout") or "")
    jobid = (r.get("stdout") or "").split()[-1] if ok else None
    log.info(f"[llm_infer] {jobtag} model={model} by {actor} ok={ok}")
    return JSONResponse({"ok": ok, "jobtag": jobtag, "job_id": jobid, "model": model,
                         "msg": (r.get("stdout") or r.get("stderr") or "").strip(),
                         "poll": f"/api/llm/infer/result?jobtag={jobtag}"})


@app.get("/api/llm/infer/result")
def api_llm_infer_result(jobtag: str):
    if not re.match(r"^[A-Za-z0-9]+$", jobtag):
        raise HTTPException(400, "bad jobtag")
    r = _slurm(["bash", "-lc",
                f"cat results/framework/llm_infer/{jobtag}.json 2>/dev/null"], timeout=20)
    txt = (r.get("stdout") or "").strip()
    if txt:
        try:
            d = json.loads(txt)
            return JSONResponse({"status": "done" if d.get("ok") else "failed",
                                 "text": d.get("text"), "error": d.get("error"),
                                 "model": d.get("model")})
        except Exception:
            pass
    return JSONResponse({"status": "pending"})


# ===========================================================================
# v3.0.153 — DEPLOY a new model onto the cluster so it enters the catalog.
# Admin-only. Submits run_deploy_model.sh (ollama pull + verify-generate). The
# model is parked in the catalog as status="deploying" (hidden from dropdowns)
# and only flips to "available" once the result poll sees a successful generate.
# This is the gate: DeepSeek-V4 / latest GLM appear ONLY after a real cluster run.
# ===========================================================================
@app.post("/api/models/deploy")
def api_models_deploy(request: Request, payload: dict = Body(default={})):
    # v3.0.178: sync def (thread-pooled) → blocking _slurm doesn't stall the loop.
    if not _is_admin(_actor_from_request(request)):
        raise HTTPException(403, "admin only — deploying a model uses cluster GPU")
    body = payload if isinstance(payload, dict) else {}
    model = re.sub(r"[^A-Za-z0-9_.:-]", "", str(body.get("model") or "")).strip()[:60]
    if not model:
        raise HTTPException(400, "model tag required (a LOCAL ollama tag, e.g. glm-4.7-flash, "
                                 "deepseek-v3:671b). NOTE: *:cloud tags (deepseek-v4-pro, glm-5.2) "
                                 "are Ollama-cloud only and cannot be self-hosted here.")
    if model.endswith(":cloud") or model in ("deepseek-v4-pro", "deepseek-v4-flash", "glm-5.2", "glm-5"):
        raise HTTPException(400, f"'{model}' is an Ollama *cloud* model (served by Ollama's cloud, not "
                                 "downloadable). We self-host only. Pick a local tag, e.g. "
                                 "glm-4.7-flash (30B) or deepseek-v3:671b.")
    label = str(body.get("label") or model)[:60]
    kind = str(body.get("kind") or "llm").strip().lower()
    if kind not in ("llm", "vlm", "vision"):
        kind = "llm"
    cat_id = f"ollama:{model}"
    # v3.0.156: hardware selection so big models can request H100 / multi-GPU.
    gres = str(body.get("gres") or "").strip()
    if gres and not re.match(r"^gpu:(h100-80|v100-32|v100-16|l40s-48):[1-8]$", gres):
        raise HTTPException(400, "bad gres — use e.g. gpu:h100-80:1, gpu:l40s-48:1, gpu:v100-32:1")
    mem = str(body.get("mem") or "").strip()
    if mem and not re.match(r"^[0-9]{1,4}G$", mem):
        raise HTTPException(400, "bad mem — use e.g. 64G")
    tlim = str(body.get("time") or "").strip()
    if tlim and not re.match(r"^[0-9]{1,2}:[0-5][0-9]:[0-5][0-9]$", tlim):
        raise HTTPException(400, "bad time — use HH:MM:SS, e.g. 03:00:00")
    partition = str(body.get("partition") or "").strip()
    if partition and partition not in ("GPU", "GPU-shared"):
        raise HTTPException(400, "bad partition — use GPU (full node) or GPU-shared")
    jobtag = "d" + time.strftime("%m%d%H%M%S") + _secrets.token_hex(2)
    stage = ("mkdir -p results/framework/model_deploy; "
             "git fetch origin >/dev/null 2>&1; "
             "git checkout origin/main -- weed_llm_benchmark/run_deploy_model.sh 2>/dev/null; "
             "cp -f weed_llm_benchmark/run_deploy_model.sh run_deploy_model.sh 2>/dev/null; true")
    _slurm(["bash", "-lc", stage], timeout=60)
    export = ",".join(["ALL", f"DEPLOY_MODEL={model}", f"DEPLOY_JOBTAG={jobtag}"])
    sbatch_cli = ["sbatch", f"--export={export}"]
    if gres:
        sbatch_cli.append(f"--gres={gres}")
    if mem:
        sbatch_cli.append(f"--mem={mem}")
    if tlim:
        sbatch_cli.append(f"--time={tlim}")
    if partition:
        sbatch_cli.append(f"--partition={partition}")
    sbatch_cli.append("run_deploy_model.sh")
    r = _slurm(sbatch_cli, timeout=25)
    ok = bool(r["ok"]) and "Submitted batch job" in (r.get("stdout") or "")
    jobid = (r.get("stdout") or "").split()[-1] if ok else None
    if ok:
        # park in catalog as deploying (hidden from dropdowns until verified)
        cat = _read_catalog()
        cat[cat_id] = {**cat.get(cat_id, {}), "label": label, "kind": kind,
                       "backend": "ollama", "status": "deploying",
                       "jobtag": jobtag, "job_id": jobid, "gres": gres or "default",
                       "note": "deploying on cluster — pulling + verifying"}
        _write_catalog(cat)
    log.info(f"[deploy_model] {jobtag} model={model} gres={gres or 'default'} ok={ok} "
             f"by {_actor_from_request(request)}")
    return JSONResponse({"ok": ok, "jobtag": jobtag, "job_id": jobid, "model": cat_id,
                         "msg": (r.get("stdout") or r.get("stderr") or "").strip(),
                         "poll": f"/api/models/deploy/result?jobtag={jobtag}&model={cat_id}"})


@app.get("/api/models/deploy/result")
def api_models_deploy_result(jobtag: str, model: str = ""):
    if not re.match(r"^[A-Za-z0-9]+$", jobtag):
        raise HTTPException(400, "bad jobtag")
    r = _slurm(["bash", "-lc",
                f"cat results/framework/model_deploy/{jobtag}.json 2>/dev/null"], timeout=20)
    txt = (r.get("stdout") or "").strip()
    if not txt:
        return JSONResponse({"status": "pending"})
    try:
        d = json.loads(txt)
    except Exception:
        return JSONResponse({"status": "pending"})
    mid = model or d.get("model")
    if d.get("ok"):
        # verified → make it selectable
        if mid:
            _catalog_add(mid, {"label": _read_catalog().get(mid, {}).get("label") or mid,
                               "kind": _read_catalog().get(mid, {}).get("kind") or "llm",
                               "backend": "ollama",
                               "note": "deployed + verified on cluster"})
        return JSONResponse({"status": "done", "model": mid, "sample": d.get("sample")})
    # failed → mark failed (stays out of dropdowns)
    if mid:
        cat = _read_catalog()
        if mid in cat:
            cat[mid]["status"] = "failed"
            cat[mid]["note"] = (d.get("error") or "verify-generate failed")[:160]
            _write_catalog(cat)
    return JSONResponse({"status": "failed", "model": mid, "error": d.get("error")})


@app.get("/models", response_class=HTMLResponse)
def models_page():
    """v3.0.138 — choose the model/provider per agent role (admins edit, all view)."""
    html = '''<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Models</title><style>
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;background:#f5f7fa;color:#1a1a1d}
 .top{background:#0b1220;padding:10px 16px}.top a{display:inline-block;text-decoration:none;background:#1e293b;color:#93c5fd;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px}
 .hero{background:linear-gradient(135deg,#0f172a,#1e293b);color:#fff;padding:1.3rem 2rem}.hero h1{margin:0 0 .3rem}.hero .sub{opacity:.85;font-size:13px;line-height:1.5}
 .wrap{padding:1.2rem 2rem;max-width:920px;margin:0 auto}
 .card{background:#fff;border:1px solid #e3e7ef;border-radius:12px;padding:16px 18px;margin-bottom:14px}
 .card h3{margin:0 0 2px;font-size:15px}.card .d{color:#64748b;font-size:12px;margin-bottom:10px}
 input,select{padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px}
 input{width:340px;max-width:100%}
 button{border:0;cursor:pointer;background:#0e7c66;color:#fff;font-weight:600;font-size:13px;padding:8px 14px;border-radius:8px}
 button.sec{background:#eef2ff;color:#2563eb}
 .prov{display:flex;gap:8px;flex-wrap:wrap;margin:.4rem 0}
 .pill{font-size:11px;font-weight:700;padding:3px 9px;border-radius:20px}
 .pill.on{background:#dcfce7;color:#166534}.pill.off{background:#f1f5f9;color:#64748b}
 .msg{font-size:12px;color:#475569;margin-left:8px}
 code{background:#f1f5f9;padding:1px 5px;border-radius:4px;font-size:12px}
</style></head><body>
<div class="top"><a href="/">&larr; Projects</a></div>
<div class="hero"><h1>&#129504; Models</h1><div class="sub">Which model each agent role uses. Mix local (Ollama) and APIs (DeepSeek / GLM / OpenAI / Anthropic) or a cluster vLLM endpoint &mdash; switch any time. Model id = <code>provider:name</code>.</div></div>
<div class="wrap">
 <div class="card" id="mykeys"><h3>&#128273; Your own AI accounts (bring your own key)</h3>
   <div class="d">Use <b>GPT / Claude / Gemini</b> in the analysis chat on <b>your own account</b>. Your key is
   <b>encrypted on this server, used only for your requests, and never shown again</b>. Whichever model you
   pick, it writes the analysis code and <b>the code still runs in our sandbox on your data</b>.
   Get a key: OpenAI &rarr; platform.openai.com &middot; Anthropic &rarr; console.anthropic.com &middot;
   Google &rarr; aistudio.google.com (free tier).</div>
   <div id="mkList">loading&hellip;</div>
   <div class="d" style="margin-top:8px">Then open any dataset &rarr; <b>Analyze</b> &rarr; pick the model in the
   <b>&#129302;</b> menu next to the question box.</div>
 </div>
 <div class="card"><h3>Providers</h3><div class="d">Green = ready to use now. Server-wide keys live in <code>~/.llm_keys</code>; personal keys are set above. Ollama = a local model server.</div><div class="prov" id="prov">loading…</div></div>
 <div id="roles"></div>
 <div class="card"><h3>Test a model</h3><div class="d">Send a tiny prompt to verify a model id works (admin).</div>
   <input id="tm" placeholder="e.g. deepseek:deepseek-chat or ollama:gemma2"> <button onclick="testModel()">Test</button>
   <div class="msg" id="tmsg"></div></div>
 <div class="card"><h3>On-demand cluster inference (our model, no paid key)</h3><div class="d">Submit a prompt &rarr; the server queues a cluster GPU job that runs our own model (ollama, default <code>gemma4</code>) &rarr; answer comes back. This is the self-hosted gateway; first response waits for the GPU queue + model load.</div>
   <input id="ip" placeholder="prompt, e.g. Say hello in one word" style="width:340px;max-width:100%"> <button onclick="clusterInfer()">Run on cluster</button>
   <div class="msg" id="imsg"></div></div>
 <div class="card"><h3>Cluster model catalog</h3><div class="d">These are the models that have actually run / been deployed on our cluster. <b>This is the exact list students pick from</b> when building an agent or training a model &mdash; nothing shows here until it really runs on our GPUs.</div>
   <div id="catlist">loading&hellip;</div>
   <div id="deploybox" style="display:none;margin-top:12px;border-top:1px solid #eef2f7;padding-top:12px">
     <div class="d" style="margin-bottom:6px"><b>Deploy a new model</b> (admin). Pulls an Ollama-library tag onto a cluster GPU and verifies it generates. On success it joins the catalog &mdash; this is how <code>deepseek-v4</code> / latest <code>glm</code> become selectable. Big models need the GPU queue; the job can take a while.</div>
     <input id="dm" placeholder="ollama tag, e.g. deepseek-v4 or glm4" style="width:260px"> <input id="dl" placeholder="display label (optional)" style="width:200px"> <button onclick="deployModel()">Deploy</button>
     <div class="msg" id="dmsg"></div>
   </div>
 </div>
 <div class="card" style="background:#fffbeb;border-color:#fde68a"><h3>How we serve models (self-hosted, no paid keys)</h3><div class="d" style="color:#92400e">Our plan: don&rsquo;t buy external API keys. We deploy our OWN models on the cluster <b>on-demand</b> (a batch job, same pattern as the harvest/Gemma agent &mdash; the cluster is never always-on). This server (Unie) is the always-on broker: it holds our OWN api key, other machines call the server, and the server submits a queued cluster job to run the model and returns the result. In this page that maps to a <code>cluster:&lt;model&gt;</code> / <code>vllm@&lt;url&gt;:&lt;model&gt;</code> id. Bridges-2 has H100-80GB nodes that can host DeepSeek-V3/V4 &amp; GLM-4.6 for such jobs. Paid APIs (DeepSeek/GLM/OpenAI/Anthropic) remain available as an option but are not required.</div></div>
</div>
<script>
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
var ME={is_admin:false},DATA={};
// v3.14.3 — personal (bring-your-own) commercial keys, manageable from this page
// as well as from the analysis chat, so the setting is findable.
var MK=[['openai','OpenAI · GPT'],['anthropic','Anthropic · Claude'],['gemini','Google · Gemini']];
async function mkLoad(){
  var box=document.getElementById('mkList'); if(!box)return;
  try{
    var d=await (await fetch('/api/user/llm_keys',{credentials:'include'})).json();
    var pv=(d&&d.providers)||{};
    box.innerHTML=MK.map(function(pr){var k=pr[0],i=pv[k]||{};
      return '<div style="border:1px solid #e3e7ef;border-radius:10px;padding:10px 12px;margin-bottom:8px">'
        +'<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px">'
        +'<b style="font-size:13.5px">'+pr[1]+'</b>'
        +'<span style="font-size:11px;font-weight:700;padding:2px 9px;border-radius:999px;'
        +(i.configured?'background:#dcfce7;color:#166534':'background:#f1f5f9;color:#64748b')+'">'
        +(i.configured?'configured':'not set')+'</span></div>'
        +'<input id="mk_'+k+'" type="password" autocomplete="off" placeholder="'+(i.configured?'key saved — paste a new one to replace':'paste your API key')+'" style="width:100%">'
        +'<div style="display:flex;gap:8px;margin-top:6px;flex-wrap:wrap;align-items:center">'
        +'<select id="mm_'+k+'" style="min-width:230px">'
          +(i.model?('<option value="'+esc(i.model)+'">'+esc(i.model)+'</option>'):'<option value="">(default model)</option>')
        +'</select>'
        +'<button onclick="mkList(\\''+k+'\\')" title="Ask the provider which models your account can use">&#8635; Load my models</button>'
        +'<button onclick="mkSave(\\''+k+'\\')">Save</button>'
        +(i.configured?('<button onclick="mkTest(\\''+k+'\\')" style="color:#059669;font-weight:700">&#10003; Test</button>'):'')
        +(i.configured?('<button onclick="mkDel(\\''+k+'\\')" style="color:#dc2626">Remove</button>'):'')
        +'<span id="ms_'+k+'" style="font-size:12px;color:#64748b"></span>'
        +'</div></div>';}).join('');
  }catch(e){ box.innerHTML='<span style="color:#b45309">could not load key status</span>'; }
}
// ask the provider which models this account can use → fill the dropdown
async function mkList(k){
  var msg=document.getElementById('ms_'+k), sel=document.getElementById('mm_'+k);
  msg.textContent='asking '+k+'…'; msg.style.color='#64748b';
  try{
    var d=await (await fetch('/api/user/llm_models?provider='+k,{credentials:'include'})).json();
    if(!d.ok){ msg.textContent='✗ '+(d.error||'could not list models'); msg.style.color='#dc2626'; return; }
    var cur=sel.value;
    sel.innerHTML=(d.models||[]).map(function(m){
      return '<option value="'+esc(m.id)+'"'+(m.id===cur?' selected':'')+'>'+esc(m.label||m.id)+'</option>';}).join('')
      ||'<option value="">(none returned)</option>';
    msg.textContent='✓ '+(d.models||[]).length+' models available — pick one, then Save';
    msg.style.color='#059669';
  }catch(e){ msg.textContent='✗ '+e; msg.style.color='#dc2626'; }
}
// really call the provider once and report what happened
async function mkTest(k){
  var msg=document.getElementById('ms_'+k), sel=document.getElementById('mm_'+k);
  msg.textContent='testing…'; msg.style.color='#64748b';
  try{
    var r=await fetch('/api/user/llm_key/test',{method:'POST',credentials:'include',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({provider:k,model:sel.value||''})});
    var d=await r.json();
    if(d.ok){ msg.textContent='✓ works — '+d.model+' replied in '+d.ms+' ms'; msg.style.color='#059669'; }
    else { msg.textContent='✗ '+(d.error||'failed'); msg.style.color='#dc2626'; }
  }catch(e){ msg.textContent='✗ '+e; msg.style.color='#dc2626'; }
}
async function mkSave(k){
  var key=(document.getElementById('mk_'+k).value||'').trim();
  var mdl=(document.getElementById('mm_'+k).value||'').trim();
  if(!key&&!mdl){ alert('Paste your API key first.'); return; }
  var r=await fetch('/api/user/llm_key',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({provider:k,key:key,model:mdl})});
  var d=await r.json();
  if(r.ok&&d.ok) mkLoad(); else alert((d&&(d.detail||d.error))||'save failed');
}
async function mkDel(k){
  if(!confirm('Remove your saved '+k+' key?'))return;
  await fetch('/api/user/llm_key/delete',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({provider:k})});
  mkLoad();
}
async function load(){
 mkLoad();
 try{ME=await (await fetch('/api/me',{credentials:'include'})).json();}catch(e){}
 DATA=await (await fetch('/api/models',{credentials:'include'})).json();
 var pv=document.getElementById('prov');pv.innerHTML='';
 var P=DATA.providers||{};
 Object.keys(P).forEach(function(k){var p=P[k];if(p&&typeof p==='object'){
   pv.innerHTML+='<span class="pill '+(p.configured?'on':'off')+'">'+esc(k)+(p.configured?' \\u2713':' \\u2014 '+esc(p.needs||''))+'</span>';}});
 var rs=document.getElementById('roles');rs.innerHTML='';
 var sug=(DATA.suggested||[]).map(function(s){return '<option value="'+esc(s)+'">'+esc(s)+'</option>';}).join('');
 Object.keys(DATA.roles||{}).forEach(function(role){
  var r=DATA.roles[role];
  var ctl=ME.is_admin
    ? '<input id="in_'+role+'" value="'+esc(r.model)+'" list="sug"> <button onclick="saveRole(\\''+role+'\\')">Save</button> <button class="sec" onclick="testRole(\\''+role+'\\')">Test</button> <span class="msg" id="m_'+role+'"></span>'
    : '<code>'+esc(r.model)+'</code>';
  rs.innerHTML+='<div class="card"><h3>'+esc(role)+'</h3><div class="d">'+esc(r.desc)+'</div>'+ctl+'</div>';
 });
 rs.innerHTML+='<datalist id="sug">'+sug+'</datalist>';
 loadCatalog();
 if(ME.is_admin){var db=document.getElementById('deploybox');if(db)db.style.display='block';}
}
async function loadCatalog(){
 var el=document.getElementById('catlist');if(!el)return;
 try{var cat=(await (await fetch('/api/models/catalog?include=all',{credentials:'include'})).json()).models||[];
  if(!cat.length){el.innerHTML='<span class="d">none yet</span>';return;}
  el.innerHTML='<div class="prov">'+cat.map(function(m){
    var st=m.status||'available';
    var cls=(st==='available')?'on':'off';
    var tag=(st==='deploying')?' \\u23f3 deploying':(st==='failed')?' \\u274c failed':'';
    return '<span class="pill '+cls+'" title="'+esc(m.note||'')+'">'+esc(m.label)+' \\u00b7 '+esc(m.kind||'')+tag+'</span>';
  }).join('')+'</div>';
 }catch(e){el.textContent='\\u274c '+e;}
}
async function deployModel(){
 var m=document.getElementById('dm').value.trim(),lab=document.getElementById('dl').value.trim(),el=document.getElementById('dmsg');
 if(!m){el.textContent='enter an ollama tag';return;}
 if(!confirm('Deploy "'+m+'" on a cluster GPU? This submits a batch job (pull + verify) and may take a while.'))return;
 el.textContent='\\u23f3 submitting deploy job\\u2026';
 try{
  var d=await (await fetch('/api/models/deploy',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:m,label:lab})})).json();
  if(!d||!d.ok){el.textContent='\\u274c '+((d&&(d.detail||d.msg))||'submit failed');return;}
  el.textContent='\\u23f3 queued (job '+(d.job_id||'?')+') \\u2014 pulling + verifying on GPU\\u2026';
  var tag=d.jobtag,mid=d.model,tries=0;
  var iv=setInterval(async function(){
   tries++;
   try{var rr=await (await fetch('/api/models/deploy/result?jobtag='+encodeURIComponent(tag)+'&model='+encodeURIComponent(mid),{credentials:'include'})).json();
    if(rr.status==='done'){clearInterval(iv);el.innerHTML='\\u2705 deployed + verified \\u2014 now selectable. sample: '+esc((rr.sample||'').slice(0,80));loadCatalog();}
    else if(rr.status==='failed'){clearInterval(iv);el.textContent='\\u274c failed: '+esc(rr.error||'verify failed');}
    else{el.textContent='\\u23f3 deploying\\u2026 ('+tries+') \\u2014 big models take time in the GPU queue';}
   }catch(e){}
   if(tries>180){clearInterval(iv);el.textContent='\\u23f3 still deploying \\u2014 check back later (poll /api/models/deploy/result?jobtag='+tag+')';}
  },10000);
 }catch(e){el.textContent='\\u274c '+e;}
}
async function saveRole(role){
 var m=document.getElementById('in_'+role).value.trim(),el=document.getElementById('m_'+role);
 el.textContent='\\u23f3';
 try{var d=await (await fetch('/api/models/role',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({role:role,model:m})})).json();
  el.textContent=d&&d.ok?'\\u2705 saved':'\\u274c '+((d&&(d.detail||d.msg))||'failed');}catch(e){el.textContent='\\u274c '+e;}
}
async function testRole(role){var m=document.getElementById('in_'+role).value.trim();_test(m,document.getElementById('m_'+role));}
async function testModel(){_test(document.getElementById('tm').value.trim(),document.getElementById('tmsg'));}
async function clusterInfer(){
 var p=document.getElementById('ip').value.trim(),el=document.getElementById('imsg');
 if(!p){el.textContent='enter a prompt';return;}
 el.textContent='\\u23f3 submitting cluster job\\u2026';
 try{
  var d=await (await fetch('/api/llm/infer',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:p})})).json();
  if(!d||!d.ok){el.textContent='\\u274c '+((d&&(d.detail||d.msg))||'submit failed');return;}
  el.textContent='\\u23f3 queued (job '+(d.job_id||'?')+') \\u2014 waiting for GPU + model load\\u2026';
  var tag=d.jobtag,tries=0;
  var iv=setInterval(async function(){
   tries++;
   try{var rr=await (await fetch('/api/llm/infer/result?jobtag='+encodeURIComponent(tag),{credentials:'include'})).json();
    if(rr.status==='done'){clearInterval(iv);el.innerHTML='\\u2705 '+esc((rr.text||'').slice(0,400));}
    else if(rr.status==='failed'){clearInterval(iv);el.textContent='\\u274c '+esc(rr.error||'failed');}
    else{el.textContent='\\u23f3 running\\u2026 ('+tries+')';}
   }catch(e){}
   if(tries>120){clearInterval(iv);el.textContent='\\u23f3 still running \\u2014 check back (poll /api/llm/infer/result?jobtag='+tag+')';}
  },10000);
 }catch(e){el.textContent='\\u274c '+e;}
}
async function _test(model,el){
 if(!model){el.textContent='enter a model id';return;}el.textContent='\\u23f3 testing\\u2026';
 try{var d=await (await fetch('/api/models/test',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:model})})).json();
  el.textContent=d&&d.ok?('\\u2705 '+esc((d.text||'').slice(0,80))):'\\u274c '+esc(d&&(d.error||d.detail||'failed'));}catch(e){el.textContent='\\u274c '+e;}
}
load();
</script></body></html>'''
    return HTMLResponse(html)


def _read_manual_uploads() -> dict:
    try:
        if _MANUAL_UPLOADS_FILE.is_file():
            return json.load(open(_MANUAL_UPLOADS_FILE)) or {}
    except Exception:
        pass
    return {}


def _append_manual_upload(slug: str, fields: dict) -> None:
    data = _read_manual_uploads()
    data[slug] = fields
    _MANUAL_UPLOADS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(_MANUAL_UPLOADS_FILE) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp, _MANUAL_UPLOADS_FILE)


def _registry_current_round() -> int:
    try:
        with open(REGISTRY_PATH) as f:
            return int(json.load(f).get("current_round", 1) or 1)
    except Exception:
        return 1


def _extract_anno_classes(root: Path):
    """v3.0.139 (roadmap #2): scan an extracted dataset for COCO or Pascal-VOC
    annotations and return (sorted class names, format). YOLO has no class names
    in the labels themselves (needs data.yaml), so this covers the other two
    common formats. Bounded: scans up to a few files, caps json size."""
    names = set()
    fmt = ""
    try:
        # COCO: a *.json with a top-level "categories":[{name},...]
        for p in list(root.rglob("*.json"))[:40]:
            try:
                if p.stat().st_size > 80 * 1024 * 1024:
                    continue
                d = json.load(open(p))
            except Exception:
                continue
            cats = d.get("categories") if isinstance(d, dict) else None
            if isinstance(cats, list) and cats:
                for c in cats:
                    if isinstance(c, dict) and c.get("name"):
                        names.add(str(c["name"]))
                if names:
                    fmt = "coco"
                    break
        # Pascal VOC: *.xml with <object><name>...</name>
        if not names:
            import xml.etree.ElementTree as _ET
            for p in list(root.rglob("*.xml"))[:200]:
                try:
                    r = _ET.parse(p).getroot()
                except Exception:
                    continue
                for obj in r.findall(".//object/name"):
                    if obj.text:
                        names.add(obj.text.strip())
                if names:
                    fmt = "voc"
    except Exception:
        pass
    return sorted(n for n in names if n), fmt


def _extract_video_frames(files_dir: Path, img_dir: Path, max_frames: int = 8) -> int:
    """v3.0.139 (roadmap #2): grab a few evenly-spaced preview frames from each
    uploaded video (cv2) so video datasets show thumbnails in the gallery."""
    try:
        import cv2  # available on lab venv
    except Exception:
        return 0
    if not files_dir.is_dir():
        return 0
    vexts = _MODALITY_EXT["video"]
    n = 0
    for vp in sorted(files_dir.rglob("*")):
        if vp.suffix.lower() not in vexts:
            continue
        try:
            cap = cv2.VideoCapture(str(vp))
            tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if tot <= 0:
                cap.release(); continue
            step = max(1, tot // max_frames)
            grabbed = 0
            for i in range(0, tot, step):
                if grabbed >= max_frames:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, frame = cap.read()
                if not ok:
                    continue
                out = img_dir / f"{vp.stem}_f{i:06d}.jpg"
                if cv2.imwrite(str(out), frame):
                    grabbed += 1; n += 1
            cap.release()
        except Exception:
            continue
    return n


@app.post("/api/dataset/upload")
async def api_dataset_upload(request: Request):
    """Manual dataset upload. POST an archive (.zip / .tar / .tar.gz / .tgz) OR a
    single image as the raw request body with ?domain=<id>&name=<dataset name>.
    Format is detected by magic bytes (not the extension). A single redundant
    top-level wrapper directory is stripped so nested layouts (images/train/<class>/)
    land correctly. Images (+ optional YOLO labels / data.yaml / COCO / VOC) are
    extracted to uploads/<slug>/ and the dataset is registered (status downloaded,
    source manual_upload, attributed to the uploader)."""
    import zipfile
    import shutil
    import tempfile
    qp = request.query_params
    domain = re.sub(r"[^a-z0-9_]+", "", (qp.get("domain") or "weed").lower())[:40] or "weed"
    name = (qp.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "missing dataset name (?name=)")
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:60] or "dataset"
    goal = (qp.get("goal") or "").strip()[:1000]   # v3.0.167: dataset purpose/goal
    # v3.0.191 (P5 governance): data provenance — license + auto version. Version
    # bumps when re-uploading the same logical dataset (same name in this domain).
    license_ = (qp.get("license") or "").strip()[:60] or "unspecified"
    try:
        _prior = [v for v in _read_manual_uploads().values()
                  if v.get("domain") == domain
                  and str(v.get("display_name") or "").strip().lower() == name.lower()]
        version = len(_prior) + 1
    except Exception:
        version = 1

    import tarfile
    _h = hashlib.sha1()
    zip_path = None
    staging_dir = None
    zf = tf = None
    single_name = None
    kind = None
    _ctype = (request.headers.get("content-type") or "").lower()

    if "multipart/form-data" in _ctype:
        # v3.0.166: multi-file / folder upload. Each form part is one file; a folder
        # upload (webkitdirectory) sends files whose filename carries the relative
        # path. Save them to a staging dir, then treat like an extracted archive.
        form = await request.form()
        ups = [v for _k, v in form.multi_items()
               if hasattr(v, "filename") and getattr(v, "filename", None)]
        if not ups:
            raise HTTPException(400, "no files in the upload")
        if len(ups) > _MAX_UPLOAD_FILES:
            raise HTTPException(413, f"too many files (> {_MAX_UPLOAD_FILES})")
        staging_dir = tempfile.mkdtemp(prefix="mpu_")
        total = 0
        for uf in ups:
            rel = "/".join(p for p in Path(uf.filename).parts if p not in ("..", "")) \
                or Path(uf.filename).name
            if not rel:
                continue
            outp = Path(staging_dir) / rel
            outp.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(outp, "wb") as out:
                    while True:
                        chunk = await uf.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > _MAX_UPLOAD_BYTES:
                            shutil.rmtree(staging_dir, ignore_errors=True)
                            raise HTTPException(413, f"upload too large (> {_MAX_UPLOAD_BYTES // (1024*1024)} MB)")
                        _h.update(rel.encode()); _h.update(chunk)
                        out.write(chunk)
            finally:
                try:
                    await uf.close()
                except Exception:
                    pass
        # v3.1.6: archives selected AMONG multiple files (the natural student move:
        # select gps.zip + imu.zip + clip.mp4 together) are now extracted in place
        # instead of being silently skipped by the extension filter.
        for _ap in list(Path(staging_dir).rglob("*")):
            if not _ap.is_file():
                continue
            _low = _ap.name.lower()
            try:
                if _low.endswith(".zip") and zipfile.is_zipfile(_ap):
                    with zipfile.ZipFile(_ap) as _zf2:
                        for _m in _zf2.infolist():
                            if _m.is_dir() or _m.filename.startswith("/") \
                                    or ".." in Path(_m.filename).parts:
                                continue
                            _zf2.extract(_m, _ap.parent / _ap.stem)
                    _ap.unlink()
                elif _low.endswith((".tar", ".tar.gz", ".tgz")) and tarfile.is_tarfile(_ap):
                    with tarfile.open(_ap, "r:*") as _tf2:
                        for _m in _tf2.getmembers():
                            if not _m.isfile() or _m.name.startswith("/") \
                                    or ".." in Path(_m.name).parts:
                                continue
                            _tf2.extract(_m, _ap.parent / _ap.stem.replace(".tar", ""))
                    _ap.unlink()
            except Exception as _e:
                log.warning(f"[upload] archive-in-multipart extract failed for {_ap.name}: {_e}")
        kind = "multipart"
    else:
        # STREAM the raw body to a temp file (no whole-file-in-RAM). Accept ZIP,
        # TAR/TAR.GZ/TGZ, or a single raw image — detected by magic bytes.
        total = 0
        tmpf = tempfile.NamedTemporaryFile(prefix="upload_", suffix=".zip", delete=False)
        try:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total += len(chunk)
                if total > _MAX_UPLOAD_BYTES:
                    tmpf.close(); os.unlink(tmpf.name)
                    raise HTTPException(413, f"upload too large (> {_MAX_UPLOAD_BYTES // (1024*1024)} MB)")
                _h.update(chunk)
                tmpf.write(chunk)
            tmpf.close()
        except HTTPException:
            raise
        except Exception as e:
            try:
                tmpf.close(); os.unlink(tmpf.name)
            except Exception:
                pass
            raise HTTPException(400, f"upload read failed: {type(e).__name__}")
        if total == 0:
            os.unlink(tmpf.name)
            raise HTTPException(400, "empty upload — send an archive, image, or files")
        zip_path = tmpf.name
        with open(zip_path, "rb") as _mf:
            magic = _mf.read(264)
    if kind != "multipart":
        try:
            if magic[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
                zf = zipfile.ZipFile(zip_path); kind = "zip"
            elif magic[:2] == b"\x1f\x8b" or tarfile.is_tarfile(zip_path):
                tf = tarfile.open(zip_path, "r:*"); kind = "tar"
            elif (magic[:3] == b"\xff\xd8\xff" or magic[:8] == b"\x89PNG\r\n\x1a\n"
                  or magic[:2] == b"BM" or (magic[:4] == b"RIFF" and magic[8:12] == b"WEBP")):
                kind = "image"
                base_nm = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(name).name) or "image"
                _defext = {0xFF: ".jpg", 0x89: ".png", ord("B"): ".bmp", ord("R"): ".webp"}
                single_name = base_nm if Path(base_nm).suffix.lower() in _UPLOAD_IMG_EXT \
                    else base_nm + _defext.get(magic[0] if magic else 0, ".jpg")
            # v3.1.5: single raw VIDEO — mp4/mov (ftyp box), mkv/webm (EBML), avi
            # (RIFF). A student's robot-camera clip uploads directly, no zip needed.
            elif (magic[4:8] == b"ftyp" or magic[:4] == b"\x1a\x45\xdf\xa3"
                  or (magic[:4] == b"RIFF" and magic[8:12] == b"AVI ")):
                kind = "video1"
                base_nm = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(name).name) or "video"
                _vext = ".mp4" if magic[4:8] == b"ftyp" else \
                        (".avi" if magic[:4] == b"RIFF" else ".mkv")
                single_name = base_nm if Path(base_nm).suffix.lower() in _MODALITY_EXT["video"] \
                    else base_nm + _vext
            # v3.14.1: a single DATA FILE (csv/tsv/json/txt/parquet) — the most
            # natural thing a newcomer drops in ("here is my sensor log"). Before
            # this it was rejected as "unsupported upload" because the raw-body
            # path only sniffed archives/images/video. Found by walking the
            # newcomer journey end-to-end.
            if kind is None:
                # the raw path has no filename (only the dataset name), so sniff
                # the CONTENT: decodable text that looks tabular/JSON → a data file.
                _sfx = Path(str(name or "")).suffix.lower()
                _looks_text = False
                try:
                    _head = magic.decode("utf-8")
                    _looks_text = bool(_head.strip()) and (
                        "," in _head or "\t" in _head or ";" in _head
                        or _head.lstrip()[:1] in "[{")
                except Exception:
                    _looks_text = False
                if _sfx in (".csv", ".tsv", ".json", ".jsonl", ".txt", ".ndjson") or _looks_text:
                    kind = "data1"
                    _stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(str(name or "data")).name) or "data"
                    _ext = _sfx if _sfx in (".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".txt") else (
                        ".json" if _head.lstrip()[:1] in "[{" else ".csv")
                    single_name = _stem if Path(_stem).suffix.lower() == _ext else (_stem + _ext)
        except Exception:
            kind = None
        if kind is None:
            os.unlink(zip_path)
            raise HTTPException(400, "unsupported upload — send a .zip / .tar / .tar.gz / .tgz "
                                     "archive, a data file (csv/tsv/json), a single image "
                                     "(jpg/png/bmp/webp), or a single video (mp4/mov/avi/mkv/webm)")

    # member NAMES (for wrapper-strip + count)
    if kind == "multipart":
        names = [str(p.relative_to(staging_dir)) for p in Path(staging_dir).rglob("*") if p.is_file()]
    elif kind == "zip":
        names = [m.filename for m in zf.infolist() if not m.is_dir()]
    elif kind == "tar":
        names = [m.name for m in tf.getmembers() if m.isfile()]
    else:
        names = [single_name]

    def _cleanup_archive():
        for h in (zf, tf):
            try:
                h and h.close()
            except Exception:
                pass
        try:
            if zip_path:
                os.unlink(zip_path)
        except Exception:
            pass
        try:
            if staging_dir:
                shutil.rmtree(staging_dir, ignore_errors=True)
        except Exception:
            pass

    if not names:
        _cleanup_archive()
        raise HTTPException(400, "archive is empty")
    if len(names) > _MAX_UPLOAD_FILES:
        _cleanup_archive()
        raise HTTPException(413, f"too many files (> {_MAX_UPLOAD_FILES})")

    # v3.0.164: strip a single redundant top-level wrapper dir so an archive that
    # wraps everything in e.g. images/  (→ images/train/<class>/) is NOT nested one
    # level too deep on extract (this was the "no training images found" bug).
    _wrapper = ""
    _fp = [Path(n).parts[0] for n in names if Path(n).parts and not n.startswith("/")]
    if _fp and len(set(_fp)) == 1 and all(len(Path(n).parts) > 1 for n in names):
        _wrapper = _fp[0]

    def _rel_of(nm):
        p = [x for x in Path(nm).parts if x not in ("..", "")]
        if _wrapper and p and p[0] == _wrapper:
            p = p[1:]
        return "/".join(p)[:200]

    def _members():
        if kind == "multipart":
            for p in sorted(Path(staging_dir).rglob("*")):
                if p.is_file():
                    with open(p, "rb") as s:
                        yield str(p.relative_to(staging_dir)), s
        elif kind == "zip":
            for m in zf.infolist():
                if m.is_dir():
                    continue
                with zf.open(m) as s:
                    yield m.filename, s
        elif kind == "tar":
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                s = tf.extractfile(m)
                if s is not None:
                    yield m.name, s
        else:
            with open(zip_path, "rb") as s:
                yield single_name, s

    actor = _actor_from_request(request)
    try:
        from . import db as _dbu
        _dbu.upsert_user(actor, auth_provider="basic")
    except Exception:
        pass
    short = _h.hexdigest()[:8]
    slug = f"ul_{base}_{short}"
    dest = _UPLOAD_DIR / slug
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    img_dir = dest / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir = dest / "labels"
    files_dir = dest / "files"   # non-image payloads land here

    # v3.0.137: modality — explicit ?modality= wins, else the agent's configured
    # modality, else image. Determines which file types we accept (so video /
    # sensor / point-cloud agents can upload too).
    # v3.1.6: MULTI-modality projects (a robot has camera + GPS + IMU + lidar).
    # Previously only the FIRST declared modality's extensions were accepted, so a
    # sensor+video project rejected the video, and a pointcloud-first project
    # rejected everything else. Now `proj_mods` = every modality the project
    # declares (primary first) and accept_ext = the UNION of their extensions;
    # each file is routed by its own type below.
    modality = re.sub(r"[^a-z]", "", (qp.get("modality") or "").lower())
    proj_mods = []
    try:
        from . import db as _dbm
        _dd = _dbm.get_domain(domain) or {}
        proj_mods = [m for m in (_dd.get("modality") or []) if m in _MODALITY_EXT]
    except Exception:
        pass
    if modality in _MODALITY_EXT and modality not in proj_mods:
        proj_mods.insert(0, modality)
    if not proj_mods:
        proj_mods = ["image"]
    if modality not in _MODALITY_EXT:
        modality = proj_mods[0]
    accept_ext = set().union(*[_MODALITY_EXT[m] for m in proj_mods])

    n_img = n_lbl = n_file = n_skipped = n_vid = 0
    adopted_mods = set()      # modalities that arrived but were not declared
    unknown_ext = {}          # extension -> count, for an error a human can act on
    data_yaml_bytes = None
    for nm, src in _members():
        if nm.startswith("/") or ".." in Path(nm).parts:    # path-traversal guard
            n_skipped += 1
            continue
        safe_name = Path(nm).name
        if not safe_name:
            continue
        rel = _rel_of(nm) or safe_name          # wrapper-stripped relative path
        ext = Path(safe_name).suffix.lower()
        if ext in _UPLOAD_IMG_EXT and "image" in proj_mods:
            try:
                # preserve structure (train/<class>/img.jpg) for classification +
                # det/seg splits; the gallery rglobs local_path so it still finds them.
                # v3.1 fix: if the source already nests images under an `images/` dir
                # (standard YOLO layout images/ + labels/), DON'T re-nest under our
                # canonical images/ — that produced images/images/… which broke
                # image↔label pairing (labels land flat in labels/), so analysis and
                # training both reported "no labels". Strip one leading `images/`.
                img_rel = rel
                _ip = Path(img_rel).parts
                if len(_ip) > 1 and _ip[0].lower() == "images":
                    img_rel = str(Path(*_ip[1:]))
                outp = img_dir / img_rel
                outp.parent.mkdir(parents=True, exist_ok=True)
                with open(outp, "wb") as out:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
                n_img += 1
            except Exception:
                n_skipped += 1
        elif ext == ".txt" and "label" in nm.lower():
            label_dir.mkdir(exist_ok=True)
            try:
                with open(label_dir / safe_name, "wb") as out:
                    shutil.copyfileobj(src, out)
                n_lbl += 1
            except Exception:
                n_skipped += 1
        elif safe_name.lower() in ("data.yaml", "data.yml", "classes.txt"):
            try:
                data_yaml_bytes = src.read()
            except Exception:
                pass
        elif ext in accept_ext or ext in _UPLOAD_SIDECAR_EXT:
            # non-image modality payload (or sidecar): keep folder structure
            files_dir.mkdir(exist_ok=True)
            try:
                outp = files_dir / rel
                outp.parent.mkdir(parents=True, exist_ok=True)
                with open(outp, "wb") as out:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
                n_file += 1
                if ext in _MODALITY_EXT["video"]:
                    n_vid += 1
            except Exception:
                n_skipped += 1
        else:
            # v3.55: INGEST FIRST, CLASSIFY AFTER. accept_ext used to be fixed by
            # whatever modality the project happened to declare at creation time,
            # and every project is created modality=["image"] unless someone says
            # otherwise (:2158, :8036). So dropping a video into a new project got
            # "no recognized image files" and the file was thrown away -- the exact
            # opposite of this module's own stated intent ("nothing gets rejected",
            # :2501). A collection platform's job is to take what arrives and work
            # out what it is, not to refuse it because of a default chosen before
            # the data existed. If the extension belongs to ANY modality we know,
            # keep it and remember which, so the project can be widened below.
            _mod_of = next((m for m, exts in _MODALITY_EXT.items() if ext in exts), None)
            if _mod_of:
                files_dir.mkdir(exist_ok=True)
                try:
                    outp = files_dir / rel
                    outp.parent.mkdir(parents=True, exist_ok=True)
                    with open(outp, "wb") as out:
                        shutil.copyfileobj(src, out, length=1024 * 1024)
                    n_file += 1
                    adopted_mods.add(_mod_of)
                    if _mod_of == "video":
                        n_vid += 1
                except Exception:
                    n_skipped += 1
            else:
                n_skipped += 1
                unknown_ext[ext or "(no extension)"] = unknown_ext.get(ext or "(no extension)", 0) + 1

    _cleanup_archive()

    # v3.55: widen the project to whatever actually turned up, so the next upload
    # takes the same files through the normal path and the dataset page knows what
    # it is holding. Recorded, not guessed: only modalities we actually stored.
    if adopted_mods:
        try:
            from . import db as _dbw
            _cur = list(((_dbw.get_domain(domain) or {}).get("modality")) or ["image"])
            _new = _cur + [m for m in sorted(adopted_mods) if m not in _cur]
            if _new != _cur:
                _dbw.update_domain(domain, {"modality": _new})
                log.info("[upload] %s widened modality %s -> %s (from the files sent)"
                         % (domain, _cur, _new))
        except Exception as exc:
            log.warning("[upload] could not widen modality for %s: %s" % (domain, exc))

    if n_img == 0 and n_file == 0:
        shutil.rmtree(dest, ignore_errors=True)
        # v3.55: say what ARRIVED, not only what is allowed. "no recognized image
        # files (accepted: .bmp, .jpeg, ...)" left a student staring at a list that
        # did not mention the kind of file they had just sent.
        _got = ", ".join("%s x%d" % (e, n) for e, n in
                         sorted(unknown_ext.items(), key=lambda kv: -kv[1])[:6])
        raise HTTPException(400, "nothing in this upload could be stored. It held: "
                                 + (_got or "no files at all")
                                 + ". Handled types: images, video, sensor logs, "
                                   "point clouds, audio and text.")

    class_names = []
    detected_fmt = ""
    if data_yaml_bytes:
        try:
            import yaml as _yaml
            y = _yaml.safe_load(data_yaml_bytes) or {}
            names = y.get("names") if isinstance(y, dict) else None
            if isinstance(names, dict):
                class_names = [str(names[k]) for k in sorted(names)]
            elif isinstance(names, list):
                class_names = [str(x) for x in names]
            if class_names:
                detected_fmt = "yolo"
        except Exception:
            class_names = []
    # v3.0.139 (roadmap #2): COCO/VOC import — pull class names + format from
    # annotation files when there's no data.yaml (so non-YOLO datasets aren't blind).
    if not class_names:
        cn2, fmt2 = _extract_anno_classes(dest)
        if cn2:
            class_names, detected_fmt = cn2, fmt2
    # v3.1: persist a data.yaml with the resolved class names. It was parsed for
    # names but never written to disk, so downstream analysis showed generic
    # "class 0/1" instead of the real names. Writing it makes analyze + training
    # surface the true class names and count has_data_yaml correctly.
    if class_names and n_lbl > 0:
        try:
            # inline-list form `names: [a, b]` — matches the analyzer's parser (it
            # regex-scans for a bracketed list, not block-style YAML) and is valid YAML.
            _nm = ", ".join("'" + str(c).replace("'", "") + "'" for c in class_names)
            with open(dest / "data.yaml", "w") as _dy:
                _dy.write("names: [" + _nm + "]\n")
                _dy.write("nc: " + str(len(class_names)) + "\n")
        except Exception:
            pass
    # v3.0.139: video → extract a few preview frames (cv2) so the gallery shows it.
    if n_vid:   # v3.1.6: any video file present (mixed-modality uploads included)
        try:
            n_frames = _extract_video_frames(files_dir, img_dir, max_frames=8)
            n_img += n_frames
        except Exception as e:
            log.warning(f"[upload] video frame extract failed: {e}")

    # coarse format tag
    if detected_fmt:
        fmt = detected_fmt
    elif modality == "image":
        fmt = "yolo" if n_lbl > 0 else "images"
    else:
        fmt = modality
    uploaded_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    fields = {
        "status": "downloaded",
        "source": "manual_upload",
        "domain": domain,
        "modality": modality,
        "format": fmt,
        "uploaded_by": actor,
        "uploaded_at": uploaded_at,
        "downloaded_at": uploaded_at,
        # image datasets point local_path at images/ (gallery walks it); non-image
        # datasets point at the dataset root so files/ is browsable later.
        # v3.1 fix: a YOLO upload (has labels/) registers the PARENT dir so the
        # sibling labels/ is visible to analysis + training — pointing at images/
        # alone made analyze and training report "no labels detected".
        # v3.1.6.1: also register the PARENT dir when ANY non-image payload exists
        # (n_file>0) — an image-primary project uploading video+CSVs otherwise had
        # local_path pointed at images/, so analysis only saw the extracted frames
        # and missed the sensor/video files entirely (user hit this on mobile).
        "local_path": str(dest if (modality != "image" or n_lbl > 0 or n_file > 0) else img_dir),
        "local_images": n_img,
        "n_local_files": n_file,
        "n_local_labels": n_lbl,
        "class_names": class_names,
        "harvest_round": _registry_current_round(),
        "display_name": name,
        "goal": goal,
        # v3.0.191 (P5 governance): provenance + license + version, so a research
        # dataset is traceable + reproducible (who/when/source/license/version).
        "license": license_,
        "version": version,
        "provenance": {"source": "manual_upload", "uploaded_by": actor,
                       "uploaded_at": uploaded_at, "license": license_,
                       "version": version},
    }
    # durable record first (survives cluster→lab sync), then live registry+Mongo
    try:
        _append_manual_upload(slug, fields)
    except Exception as e:
        log.warning(f"[upload] manual_uploads.json write failed: {e}")
    wrote = {"mongo": False, "json": False}
    try:
        from . import db as _db
        wrote = _db.upsert_slug(slug, fields, actor=actor)
    except Exception as e:
        log.warning(f"[upload] registry upsert failed: {e}")
    log.info(f"[upload] {slug} domain={domain} modality={modality} imgs={n_img} "
             f"files={n_file} labels={n_lbl} by={actor}")
    return JSONResponse({
        "ok": True, "slug": slug, "domain": domain, "modality": modality,
        "format": fmt, "images": n_img, "files": n_file,
        "labels": n_lbl, "skipped": n_skipped, "class_names": class_names,
        "uploaded_by": actor, "registered": wrote, "goal": goal,
        "license": license_, "version": version,
        "gallery_url": f"/gallery/{slug}",
    })


# ---- v3.0.145 — shared dataset purge + domain scoping (comprehensive deletion)
def _purge_dataset(slug: str, actor: str = "system") -> dict:
    """Fully remove ONE dataset everywhere: manual_uploads.json, the registry,
    the Mongo slug doc, and uploads/<slug> files on disk. Returns what was removed.
    The single source of truth for dataset deletion (per-dataset + agent cascade)."""
    import shutil
    res = {"slug": slug, "manual": False, "registry": False, "files": False}
    manual = _read_manual_uploads()
    if slug in manual:
        manual.pop(slug, None)
        try:
            _MANUAL_UPLOADS_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = str(_MANUAL_UPLOADS_FILE) + ".tmp"
            with open(tmp, "w") as f:
                json.dump(manual, f, indent=2, default=str)
            os.replace(tmp, _MANUAL_UPLOADS_FILE)
            res["manual"] = True
        except Exception as e:
            log.warning(f"[purge] manual_uploads write: {e}")
    try:
        from .registry_lock import atomic_write_json
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
        if slug in reg.get("datasets", {}):
            reg["datasets"].pop(slug, None)
            reg["total_downloaded"] = sum(
                1 for v in reg["datasets"].values() if v.get("status") == "downloaded")
            atomic_write_json(REGISTRY_PATH, reg)
            res["registry"] = True
    except Exception as e:
        log.warning(f"[purge] registry write: {e}")
    try:
        from . import db as _db
        dbh = _db._get_db()
        if dbh is not None:
            dbh[_db.COLL_SLUGS].delete_one({"_id": slug})
    except Exception:
        pass
    d = _UPLOAD_DIR / slug
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
        res["files"] = True
    log.info(f"[purge] {slug} by {actor}: {res}")
    return res


def _is_manual_dataset(slug: str) -> bool:
    if slug in _read_manual_uploads():
        return True
    try:
        with open(REGISTRY_PATH) as f:
            return json.load(f)["datasets"].get(slug, {}).get("source") == "manual_upload"
    except Exception:
        return False


def _datasets_for_domain(domain: str) -> list:
    """All dataset slugs scoped to a domain (manual_uploads + registry domain tag).
    The shared weed harvest pool has no domain tag, so it is never matched by a
    non-weed agent — deleting a robot/student agent only touches ITS own data."""
    out = set()
    for s, v in _read_manual_uploads().items():
        if (v.get("domain") or "weed") == domain:
            out.add(s)
    try:
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
        for s, v in reg.get("datasets", {}).items():
            if v.get("domain") == domain:
                out.add(s)
    except Exception:
        pass
    return sorted(out)


def _require_dataset_owner(actor: str, slug: str, action: str = "modify") -> None:
    """v3.9.2/3 — a member must not damage another member's dataset. Only the
    uploader or an admin may delete/rename/push it. Datasets with no recorded
    uploader (older entries) are admin-only, deliberately conservative.
    Found by Prof. Zhang testing as a normal user: he could delete admin data."""
    if _is_admin(actor):
        return
    owner = str((_read_manual_uploads().get(slug) or {}).get("uploaded_by") or "")
    if owner and owner == actor:
        return
    raise HTTPException(403, f"you can only {action} datasets you uploaded "
                             f"(this one was uploaded by {owner or 'an unknown user'}; "
                             f"ask an admin)")


@app.post("/api/dataset/delete")
async def api_dataset_delete(request: Request):
    """Delete a MANUALLY-uploaded dataset (manual_uploads + registry + Mongo +
    files). Safety: only source=manual_upload slugs are deletable here — the
    harvested/cluster weed pool is never removable from the UI."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    slug = str((body.get("slug") if isinstance(body, dict) else "")
               or request.query_params.get("slug") or "").strip()
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug) or slug in (".", ".."):
        raise HTTPException(400, "bad slug")
    if not _is_manual_dataset(slug):
        raise HTTPException(403, "only manually-uploaded datasets can be deleted here")
    actor = _actor_from_request(request)
    _require_dataset_owner(actor, slug, "delete")
    res = _purge_dataset(slug, actor=actor)
    return JSONResponse({"ok": True, "slug": slug, "removed": res})


@app.get("/api/dataset/uploads")
def api_dataset_uploads(domain: str = ""):
    """List manually-uploaded datasets (optionally filtered by domain) so the UI
    can show + manage them."""
    dom = re.sub(r"[^a-z0-9_]+", "", (domain or "").lower())[:40]
    manual = _read_manual_uploads()
    rows = []
    for slug, info in manual.items():
        if dom and (info.get("domain") or "weed") != dom:
            continue
        rows.append({
            "slug": slug,
            "name": info.get("display_name") or slug,
            "images": info.get("local_images", 0),
            "uploaded_by": info.get("uploaded_by"),
            "uploaded_at": info.get("uploaded_at"),
            "domain": info.get("domain") or "weed",
            "goal": info.get("goal") or "",
            # v3.0.191 (P5 governance): surface provenance for the UI
            "license": info.get("license") or "unspecified",
            "version": info.get("version") or 1,
            "source": (info.get("provenance") or {}).get("source") or info.get("source") or "manual_upload",
        })
    rows.sort(key=lambda r: (r.get("uploaded_at") or ""), reverse=True)
    return JSONResponse({"ok": True, "n": len(rows), "uploads": rows})


# ===========================================================================
# v3.0.161 — DATASET ANALYSIS (deep EDA, read-only, lab-local, no GPU). For ANY
# uploaded/registry dataset: modality mix, splits, class distribution, image
# dimension/aspect/filesize stats + histograms, near-duplicate detection, and a
# per-class sample grid. Answers Harry's "上传数据集的可视化分析". Cached per slug.
# ===========================================================================
_DATASET_ANALYSIS_DIR = REPO / "results" / "framework" / "dataset_analysis"
_ANALYSIS_SAMPLE_CAP = 500          # images opened for dim/dHash stats (counts are full)
_SPLIT_NAMES = ("train", "val", "valid", "test", "training", "validation")


def _resolve_slug_dir(slug: str):
    """Best-effort local directory for a slug: registry local_path → manual
    upload local_path → uploads/<slug>[/images]. Returns a Path or None."""
    try:
        reg = json.load(open(REGISTRY_PATH))
        lp = (reg.get("datasets") or {}).get(slug, {}).get("local_path")
        if lp and os.path.isdir(lp):
            return Path(lp)
    except Exception:
        pass
    try:
        lp = _read_manual_uploads().get(slug, {}).get("local_path")
        if lp and os.path.isdir(lp):
            return Path(lp)
    except Exception:
        pass
    for cand in (REPO / "uploads" / slug / "images", REPO / "uploads" / slug):
        if cand.is_dir():
            return cand
    return None


def _dhash64(pil_img) -> int:
    """64-bit difference hash for near-duplicate detection."""
    g = pil_img.convert("L").resize((9, 8))
    px = list(g.getdata())
    bits = 0
    i = 0
    for r in range(8):
        row = r * 9
        for c in range(8):
            if px[row + c] > px[row + c + 1]:
                bits |= (1 << i)
            i += 1
    return bits


# v3.0.193 (P5): non-image EDA extracted to dataset_eda.py (pure, no app state).
from .dataset_eda import analyze_nonimage as _analyze_nonimage  # noqa: E402


def _species_analysis(slug: str, res: dict) -> dict:
    """v3.60.0: name a cwd12 copy's cached YOLO class counts by species. An
    analysis cached before v3.60.0 keyed them by its data.yaml names (the
    legacy labels) or by "class N" where it had none; the cache file is left
    as it is and translated on read."""
    ann = (res or {}).get("annotations") or {}
    space = CWD12_ID_SPACE.get(slug)
    if space is None or ann.get("type") != "yolo" or ann.get("names_vocab") == "species":
        return res

    def tr(k):
        m = re.match(r"^class (\d+)$", str(k))
        if m:
            i = int(m.group(1))
            return space[i] if i < len(space) else k
        return legacy_to_species(k) if k in CWD12_LEGACY_LABELS else k

    ann = dict(ann, names_vocab="species",
               classes=[tr(k) for k in ann.get("classes") or []],
               per_class={tr(k): v for k, v in (ann.get("per_class") or {}).items()})
    return dict(res, annotations=ann)


def _analyze_dataset(slug: str, refresh: bool = False) -> dict:
    from collections import Counter
    cache = _DATASET_ANALYSIS_DIR / f"{slug}.json"
    if not refresh and cache.is_file():
        try:
            return _species_analysis(slug, json.load(open(cache)))
        except Exception:
            pass
    root = _resolve_slug_dir(slug)
    if root is None:
        return {"ok": False, "slug": slug, "error": "dataset files not found on this host"}

    img_exts = {e.lower() for e in _UPLOAD_IMG_EXT}
    ext_counts, modality_counts = Counter(), Counter()
    img_paths, label_txts = [], []
    total_bytes = 0
    has_data_yaml = False
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        e = p.suffix.lower()
        ext_counts[e] += 1
        try:
            total_bytes += p.stat().st_size
        except Exception:
            pass
        # v3.1: a YOLO label (.txt under labels/) is an ANNOTATION, not a data
        # modality — count it as a label, not as "sensor" (its .txt ext otherwise
        # matched the sensor modality and inflated the modality mix).
        if e == ".txt" and p.parent.name.lower() == "labels":
            label_txts.append(p)
            continue
        cat = "other"
        for m, exts in _MODALITY_EXT.items():
            if e in exts:
                cat = m
                break
        if e in img_exts:
            cat = "image"
            if len(img_paths) < 200000:
                img_paths.append(p)
        modality_counts[cat] += 1
        if p.name.lower() in ("data.yaml", "data.yml"):
            has_data_yaml = True

    n_images = len(img_paths)
    norm = lambda p: str(p).replace("\\", "/").lower()

    # splits
    splits = {}
    for sp in ("train", "val", "valid", "test"):
        c = sum(1 for p in img_paths if f"/{sp}/" in norm(p))
        if c:
            splits[sp] = c

    # ---- classes / labels ----
    ann = {"type": "none", "classes": [], "per_class": {}, "labeled_images": 0, "count_kind": ""}
    # YOLO: labels/*.txt with class ids; map names via data.yaml if present
    if label_txts:
        names = None
        try:
            for yp in list(root.rglob("data.yaml")) + list(root.rglob("data.yml")):
                txt = open(yp, encoding="utf-8", errors="replace").read()
                m = re.search(r"names\s*:\s*\[([^\]]*)\]", txt)
                if m:
                    names = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
                if names:
                    break
        except Exception:
            names = None
        inst = Counter()
        labeled = 0
        for lp in label_txts[:20000]:
            got = False
            try:
                for line in open(lp, encoding="utf-8", errors="replace"):
                    line = line.split()
                    if line:
                        inst[line[0]] += 1
                        got = True
            except Exception:
                pass
            if got:
                labeled += 1
        # v3.60.0: an old data.yaml carries the legacy labels; a cwd12 copy is
        # named by the species of each id in its label files.
        if names:
            names = species_names_for(names)

        def cname(cid):
            try:
                i = int(cid)
            except Exception:
                return f"class {cid}"
            if slug in CWD12_ID_SPACE:
                sp = class_species(slug, i)
                if sp:
                    return sp
            return names[i] if names and 0 <= i < len(names) else f"class {cid}"
        ann = {"type": "yolo",
               "classes": [cname(k) for k, _ in inst.most_common()],
               "per_class": {cname(k): v for k, v in inst.most_common()},
               "labeled_images": labeled, "count_kind": "boxes",
               "names_vocab": "species"}
    else:
        # classification by folder: images under <split>/<class>/ or <class>/
        cls = Counter()
        for p in img_paths:
            parts = [x for x in p.parts]
            parent = p.parent.name
            if parent.lower() in _SPLIT_NAMES or parent.lower() in ("images", "img"):
                continue
            # require the grandparent to look like a split or the root (real class layout)
            gp = p.parent.parent.name.lower() if p.parent.parent else ""
            if gp in _SPLIT_NAMES or gp in ("images", "img") or p.parent.parent == root:
                cls[parent] += 1
        if len(cls) >= 2:
            ann = {"type": "classification",
                   "classes": [k for k, _ in cls.most_common()],
                   "per_class": {k: v for k, v in cls.most_common()},
                   "labeled_images": sum(cls.values()), "count_kind": "images"}
        else:
            names, fmt = _extract_anno_classes(root)
            if names:
                ann = {"type": fmt, "classes": names, "per_class": {},
                       "labeled_images": 0, "count_kind": ""}

    # ---- image dimension / aspect / filesize stats on a bounded sample ----
    dims = {"ok": False}
    dup_pairs = 0
    samples_for_grid = []
    if n_images:
        step = max(1, n_images // _ANALYSIS_SAMPLE_CAP)
        sampled = img_paths[::step][:_ANALYSIS_SAMPLE_CAP]
        try:
            from PIL import Image as _PILImage
        except Exception:
            _PILImage = None
        ws, hs, ars, szs = [], [], [], []
        hashes = {}
        res_buckets = Counter()   # by max side
        ar_buckets = Counter()
        if _PILImage is not None:
            for p in sampled:
                try:
                    with _PILImage.open(p) as im:
                        w, h = im.size
                        dh = _dhash64(im)
                    ws.append(w); hs.append(h)
                    ar = round(w / h, 3) if h else 0
                    ars.append(ar)
                    try:
                        szs.append(p.stat().st_size)
                    except Exception:
                        pass
                    mx = max(w, h)
                    res_buckets["≤256" if mx <= 256 else "257–512" if mx <= 512 else
                                "513–1024" if mx <= 1024 else "1025–2048" if mx <= 2048 else ">2048"] += 1
                    ar_buckets["tall <0.8" if ar and ar < 0.8 else "square 0.8–1.25" if ar <= 1.25
                               else "wide >1.25"] += 1
                    hashes[dh] = hashes.get(dh, 0) + 1
                except Exception:
                    continue
            dup_pairs = sum(v - 1 for v in hashes.values() if v > 1)
        def _st(v):
            if not v:
                return None
            s = sorted(v)
            return {"min": s[0], "max": s[-1], "mean": round(sum(s) / len(s), 1),
                    "median": s[len(s) // 2]}
        if ws:
            dims = {"ok": True, "sampled": len(ws),
                    "width": _st(ws), "height": _st(hs), "aspect": _st(ars),
                    "filesize_kb": _st([round(x / 1024, 1) for x in szs]) if szs else None,
                    "resolution_hist": dict(res_buckets), "aspect_hist": dict(ar_buckets)}
        # sample grid: a few per class (classification) else spread across the set
        img_ok = {".jpg", ".jpeg", ".png"}
        if ann["type"] == "classification" and ann["classes"]:
            per = max(1, 12 // max(1, len(ann["classes"][:6])))
            for cname_ in ann["classes"][:6]:
                picks = [p for p in img_paths if p.parent.name == cname_ and p.suffix.lower() in img_ok][:per]
                for p in picks:
                    samples_for_grid.append({"cls": cname_, "file": p.name})
        else:
            spread = img_paths[::max(1, n_images // 12)][:12]
            samples_for_grid = [{"cls": "", "file": p.name} for p in spread if p.suffix.lower() in img_ok]

    result = {
        "ok": True, "slug": slug,
        "root_exists": True,
        "total_files": sum(ext_counts.values()),
        "total_size_mb": round(total_bytes / (1024 * 1024), 1),
        "n_images": n_images,
        "modality": dict(modality_counts.most_common()),
        "ext_top": dict(Counter(ext_counts).most_common(12)),
        "splits": splits,
        "has_data_yaml": has_data_yaml,
        "annotations": ann,
        "images": dims,
        "near_duplicates": dup_pairs,
        "sample_grid": samples_for_grid,
        "modality_detail": _analyze_nonimage(root),
        "computed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    # v3.1.4: sensor visualization — GPS tables get a trajectory (route shape)
    # plot, other numeric tables (IMU, …) a time-series plot. PNG cached next to
    # the analysis JSON; served by /api/dataset/sensorviz.
    try:
        if modality_counts.get("sensor"):
            from .sensor_viz import plot_dataset_sensors
            _DATASET_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
            viz = plot_dataset_sensors(root, _DATASET_ANALYSIS_DIR / f"{slug}_sensorviz.png")
            if viz:
                result["sensor_viz"] = viz
    except Exception as e:
        log.warning(f"[analyze] sensor viz failed for {slug}: {e}")
    # v3.1.9: anomaly detection (where are the abnormal events) for sensor data
    try:
        if modality_counts.get("sensor"):
            from .sensor_anomaly import analyze_dataset_anomalies
            anom = analyze_dataset_anomalies(root)
            if anom is not None:
                result["sensor_anomalies"] = anom
                if isinstance((result.get("modality_detail") or {}).get("sensor"), dict):
                    result["modality_detail"]["sensor"]["anomalies"] = anom
    except Exception as e:
        log.warning(f"[analyze] anomaly detection failed for {slug}: {e}")
    # v3.2.0: cross-modal temporal alignment — put every sensor's events on one time
    # axis and find CORRELATED moments (≥2 sensors flag the same instant). Optional
    # video-frame mapping. Only when there's ≥2 sensor sources to align across.
    try:
        _anom = result.get("sensor_anomalies")
        if _anom and _anom.get("files"):
            from .sensor_align import build_alignment, plot_alignment
            _vid = None
            _vper = ((result.get("modality_detail") or {}).get("video") or {}).get("per") or []
            if _vper and _vper[0].get("fps"):
                _vid = {"file": _vper[0].get("file"), "fps": _vper[0]["fps"],
                        "frames": _vper[0].get("frames")}
            align = build_alignment(_anom["files"], video=_vid)
            if align:
                _DATASET_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
                if plot_alignment(align, _DATASET_ANALYSIS_DIR / f"{slug}_timeline.png"):
                    align["has_plot"] = True
                result["cross_modal"] = align
                if isinstance((result.get("modality_detail") or {}).get("sensor"), dict):
                    result["modality_detail"]["sensor"]["cross_modal"] = align
    except Exception as e:
        log.warning(f"[analyze] cross-modal alignment failed for {slug}: {e}")
    try:
        _DATASET_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
        json.dump(result, open(cache, "w"), indent=2)
    except Exception:
        pass
    return result


@app.get("/api/dataset/analyze")
def api_dataset_analyze(request: Request, slug: str, refresh: int = 0):
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    _ = _actor_from_request(request)   # any authenticated identity
    return JSONResponse(_analyze_dataset(slug, refresh=bool(refresh)))


# v3.1.3 — class-name editing. Most student uploads have YOLO labels but NO
# data.yaml, so analysis shows generic "class 0/1". These endpoints let them name
# classes in the UI: GET returns names ordered BY CLASS ID (positional — never by
# count), POST writes data.yaml + registry (Mongo+JSON) + invalidates the cache.
def _current_class_names(root):
    """Names by class id: data.yaml if present, padded to max id seen in labels."""
    names = []
    dy = root / "data.yaml"
    if dy.is_file():
        m = re.search(r"names\s*:\s*\[([^\]]*)\]", dy.read_text(errors="replace"))
        if m:
            names = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
    max_id = -1
    lbl_dir = root / "labels"
    if lbl_dir.is_dir():
        for i, lp in enumerate(sorted(lbl_dir.glob("*.txt"))):
            if i >= 500:
                break
            for line in lp.read_text(errors="replace").splitlines():
                p = line.split()
                if p and p[0].lstrip("-").isdigit():
                    max_id = max(max_id, int(p[0]))
    n = max(len(names), max_id + 1)
    return [names[i] if i < len(names) else f"class {i}" for i in range(n)]


@app.get("/api/dataset/sensorviz")
def api_dataset_sensorviz(request: Request, slug: str):
    """v3.1.4 — serve the cached sensor plot (trajectory / time-series) PNG."""
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    _ = _actor_from_request(request)
    p = _DATASET_ANALYSIS_DIR / f"{slug}_sensorviz.png"
    if not p.is_file():
        raise HTTPException(404, "no sensor visualization for this dataset")
    return FileResponse(str(p), media_type="image/png")


@app.get("/api/dataset/timeline")
def api_dataset_timeline(request: Request, slug: str):
    """v3.2.0 — serve the cached cross-sensor timeline PNG (temporal alignment)."""
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    _ = _actor_from_request(request)
    p = _DATASET_ANALYSIS_DIR / f"{slug}_timeline.png"
    if not p.is_file():
        raise HTTPException(404, "no timeline for this dataset")
    return FileResponse(str(p), media_type="image/png")


def _publish_codegen_plot(slug: str, src, move: bool = False) -> tuple:
    """v3.9: persist a produced figure PER TURN as {slug}_plot_{pid}.png (so the
    restored conversation can show its plots again — the old single
    {slug}_codegen.png was overwritten by every run). Also refreshes the legacy
    single file for old links. Returns (plot_url, pid)."""
    import shutil as _sh
    _DATASET_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    pid = time.strftime("%Y%m%d%H%M%S") + "_" + _secrets.token_hex(3)
    dest = _DATASET_ANALYSIS_DIR / f"{slug}_plot_{pid}.png"
    (_sh.move if move else _sh.copy)(str(src), str(dest))
    try:
        _sh.copy(str(dest), str(_DATASET_ANALYSIS_DIR / f"{slug}_codegen.png"))
        plots = sorted(_DATASET_ANALYSIS_DIR.glob(f"{slug}_plot_*.png"))
        for old in plots[:-150]:   # keep the newest 150 per dataset
            old.unlink(missing_ok=True)
    except Exception:
        pass
    return (f"/api/dataset/codegen_plot?slug={slug}&pid={pid}", pid)


def _stage_for_workbench(root, ctx, workdir, modality=None, analysis=None) -> tuple:
    """v3.9: stage BOTH tabular copies and (when present) a bounded image sample
    into the sandbox dir. Returns (have_tabular, img_manifest, extra_brief)."""
    from . import code_analyst as _ca
    have_tab = bool(ctx.get("files"))
    if have_tab:
        _ca.stage_dataset(ctx["files"], workdir)
    img_manifest, extra = {}, ""
    mods = (analysis or {}).get("modality") or {}
    if modality == "image" or mods.get("image"):
        try:
            img_manifest = _ca.stage_images(Path(root), workdir)
            extra = _ca.image_brief(img_manifest)
        except Exception as e:
            log.warning(f"[workbench stage_images] {e}")
    return have_tab, img_manifest, extra


@app.post("/api/dataset/analyze_goal")
async def api_dataset_analyze_goal(request: Request):
    """v3.3.0 (Phase A/B) — goal-driven analysis AGENT. POST {slug, goal, history?}.
    An LLM planner picks which grounded tools to run for THIS goal (so a different
    goal → a different analysis, breaking the old fixed-pipeline behaviour); tools
    compute the real numbers; the LLM narrates the answer using only those numbers.
    `history` (prior [{role,content}] turns) makes it conversational — the user can
    refine ('now look near 60s', 'ignore the straight sections') and it re-plans.
    Runs synchronously on the local model so the chat stays responsive.
    v3.10: `model` (optional) picks the brain — omitted/"local" keeps the grounded
    local flow; "openai"/"anthropic"/"gemini" routes to that commercial model
    using the USER'S OWN key (BYO-key), whose written code still runs in OUR
    sandbox on OUR data."""
    actor = _actor_from_request(request)
    try:
        body = await request.json()
    except Exception:
        body = {}
    slug = str(body.get("slug") or "")
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    goal = str(body.get("goal") or "").strip()[:500]
    history = body.get("history") if isinstance(body.get("history"), list) else []
    root = _resolve_slug_dir(slug)
    if not root:
        raise HTTPException(404, "dataset not found")
    from . import model_router as _mr, llm_providers as _llmp, analysis_agent as _aa
    cfg = _read_model_config()
    _domcfg = None
    try:
        from . import db as _dbc
        _dom = (_read_manual_uploads().get(slug, {}).get("domain")
                or (json.load(open(REGISTRY_PATH)).get("datasets", {}).get(slug, {}) or {}).get("domain")
                or "weed")
        _domcfg = _dbc.get_domain_config(_dom)
    except Exception:
        pass
    pick = _mr.resolve("analysis_summary", domain_config=_domcfg,
                       global_roles=(cfg.get("roles") or {}),
                       provider_status=_llmp.provider_status())
    model = pick["model"]
    convo = ""
    for m in history[-6:]:
        r = str(m.get("role") or ""); c = str(m.get("content") or "")[:400]
        if r and c:
            convo += f"\n{r}: {c}"

    def llm_call(prompt, system):
        p = prompt if not convo else (f"CONVERSATION SO FAR (for context):{convo}\n\n{prompt}")
        rr = _llmp.chat(model, p, system=system, max_tokens=500, timeout=120)
        return rr.get("text", "") if rr.get("ok") else ""

    try:
        _an = _analyze_dataset(slug)   # cached EDA — feeds image/video tools
    except Exception:
        _an = None
    _mod = next(iter((_an or {}).get("modality") or {}), None)

    # v3.10 — BRING-YOUR-OWN commercial model. If the user picked GPT / Claude /
    # Gemini in the dropdown, skip the local tool-planner: THAT model writes the
    # analysis code, which still runs in OUR sandbox on OUR staged data (their
    # brain, our data + execution). Uses the user's OWN key, decrypted for this
    # one request only.
    _reqmodel = str(body.get("model") or "").strip().lower()
    _prov = _reqmodel.split(":", 1)[0] if _reqmodel else ""
    if _prov in _BYOK_PROVIDERS:
        _plabel = _BYOK_PROVIDERS[_prov][2]
        if _mod not in ("sensor", "image"):
            return {"ok": True, "mode": "unsupported", "method": _plabel,
                    "questions": [], "answer":
                    f"{_plabel} analysis currently supports tabular (CSV) and "
                    "image datasets — this dataset isn't one of those yet."}
        ukeys = _user_keys_for_chat(actor, _prov)
        if not ukeys:
            return {"ok": False, "need_key": True, "provider": _prov,
                    "error": f"Add your {_plabel} API key first — click the "
                             "⚙ key button next to the model menu."}
        _pmodel = ((_read_user_llm_keys().get(actor, {}) or {}).get(_prov, {})
                   or {}).get("model") or _BYOK_PROVIDERS[_prov][1]
        _model_id = f"{_prov}:{_pmodel}"
        try:
            import tempfile as _tf
            from . import code_analyst as _ca
            ctx = _aa.load_context(str(root))
            wd = Path(_tf.mkdtemp(prefix="byok_"))
            have_tab, img_m, extra = _stage_for_workbench(
                root, ctx, wd, modality=_mod, analysis=_an)
            if not have_tab and not img_m.get("staged"):
                return {"ok": False, "error": "nothing to stage for this dataset"}

            def llm_code(p, s):
                rr = _llmp.chat(_model_id, p, system=s, max_tokens=1400,
                                timeout=180, keys=ukeys)
                if not rr.get("ok"):
                    raise RuntimeError(rr.get("error") or "model call failed")
                return rr.get("text", "")

            r = _ca.write_and_run(goal, ctx["files"], wd, llm_code, extra_brief=extra)
            plot_url, pid = (None, None)
            if r.get("plot"):
                plot_url, pid = _publish_codegen_plot(slug, wd / "out.png")
            resp = {"ok": bool(r.get("ok")), "mode": "codegen", "goal": goal,
                    "byok": True, "provider": _prov,
                    "answer": (r.get("stdout") or "").strip()[:1500],
                    "code": r.get("code", ""), "plot_url": plot_url,
                    "attempts": r.get("attempts"),
                    "model": f"{_plabel} (your key)",
                    "error": (None if r.get("ok")
                              else (r.get("stderr") or "code generation failed")[:800])}
            _agent_chat_append(slug, {"kind": "codegen", "goal": goal,
                                      "answer": resp["answer"][:400],
                                      "code": resp["code"][:4000],
                                      "plot": bool(plot_url), "plot_id": pid,
                                      "model": _model_id})
            return resp
        except Exception as e:
            log.warning(f"[analyze_goal byok] {slug} {_prov}: {e}")
            return {"ok": False, "mode": "codegen", "byok": True, "provider": _prov,
                    "error": f"{_plabel}: {str(e)[:300]}"}

    try:
        out = _aa.analyze_goal(str(root), goal, llm_call, analysis=_an, modality=_mod)
    except Exception as e:
        log.warning(f"[analyze_goal] {slug}: {e}")
        raise HTTPException(500, "analysis agent failed")
    # v3.7: code-writing analyst — when the library can't serve it (unsupported
    # method) or the user asks for a plot/graph, the agent WRITES analysis code,
    # runs it sandboxed (AST whitelist + rlimits), self-repairs, and returns the
    # plot + printed findings + the code itself (prof: show agent code in browser).
    _g = goal.lower()
    _wants_plot = any(w in _g for w in ("plot", "graph", "chart", "visuali", "histogram",
                                        "spectrum", "draw", "curve", "scatter"))
    # v3.9.2 (prof asked "can you generate code..." and got a stats table, no
    # code): an explicit request for CODE must route to the code-writing analyst
    # too, not just plot-words / unsupported methods.
    _wants_code = bool(re.search(r"\b(code|script|python|notebook|program)\b", _g))
    if (out.get("mode") == "unsupported" or _wants_plot or _wants_code) \
            and _mod in ("sensor", "image"):
        try:
            import tempfile as _tf
            from . import code_analyst as _ca
            ctx = _aa.load_context(str(root))
            wd = Path(_tf.mkdtemp(prefix="codegen_"))
            have_tab, img_m, extra = _stage_for_workbench(root, ctx, wd,
                                                          modality=_mod, analysis=_an)
            if have_tab or img_m.get("staged"):
                def llm_code(p, s):
                    rr = _llmp.chat("ollama:qwen2.5-coder:7b", p, system=s,
                                    max_tokens=900, timeout=180)
                    return rr.get("text", "") if rr.get("ok") else ""
                r = _ca.write_and_run(goal, ctx["files"], wd, llm_code,
                                      extra_brief=extra)
                plot_url, pid = (None, None)
                if r.get("plot"):
                    plot_url, pid = _publish_codegen_plot(slug, wd / "out.png")
                if r.get("ok"):
                    resp = {"ok": True, "mode": "codegen", "goal": goal,
                            "answer": (r.get("stdout") or "").strip()[:1500],
                            "code": r.get("code", ""), "plot_url": plot_url,
                            "attempts": r.get("attempts"),
                            "model": "ollama:qwen2.5-coder:7b"}
                    _agent_chat_append(slug, {"kind": "codegen", "goal": goal,
                                              "answer": resp["answer"][:400],
                                              "code": resp["code"][:4000],
                                              "plot": bool(plot_url), "plot_id": pid})
                    return resp
                out.setdefault("codegen_error",
                               (r.get("stderr") or "code generation failed")[:300])
        except Exception as e:
            log.warning(f"[analyze_goal codegen] {slug}: {e}")
    # v3.8.1: a tool may render an image (e.g. the suspicious-labels crop montage) —
    # publish it via the codegen_plot path so the chat can show it.
    try:
        for _r in (out.get("results") or []):
            _mp = _r.pop("montage_path", None)
            if _mp and os.path.isfile(_mp):
                out["plot_url"], _mont_pid = _publish_codegen_plot(slug, _mp, move=True)
                out["_plot_id"] = _mont_pid
            if _r.get("kind") == "suspicious" and _r.get("worst"):
                _st = _label_verdict_state(slug)   # show prior human verdicts in chat
                _cm = _label_class_map(slug)       # v3.60.0: class id -> name, by id
                for _w in _r["worst"]:
                    _w["verdict"] = _st.get(_w.get("file"))
                    _w["class_name"] = _cm.get(str(_w.get("class")), "")
    except Exception:
        pass
    out["model"] = model
    out["model_place"] = pick.get("place")
    _agent_chat_append(slug, {"kind": out.get("mode") or "analyze", "goal": goal,
                              "answer": str(out.get("answer") or "")[:400],
                              "plan": [s.get("tool") for s in (out.get("plan") or [])],
                              "questions": (out.get("questions") or [])[:4],
                              "method": out.get("method"),
                              "plot_id": out.pop("_plot_id", None)})
    return out


def _agent_chat_append(slug: str, entry: dict):
    """v3.8: persist analysis-chat turns per dataset (jsonl, same pattern as
    slug_verdicts) so the human+AI iteration survives reloads and accumulates."""
    try:
        _DATASET_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
        entry = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
        with open(_DATASET_ANALYSIS_DIR / f"{slug}_chat.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        log.warning(f"[agent_chat] append failed for {slug}: {e}")


@app.get("/api/dataset/chat_history")
def api_dataset_chat_history(request: Request, slug: str):
    """v3.8 — replay the persisted analysis conversation for this dataset."""
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    _ = _actor_from_request(request)
    p = _DATASET_ANALYSIS_DIR / f"{slug}_chat.jsonl"
    turns = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]:
            try:
                turns.append(json.loads(line))
            except Exception:
                continue
    return {"ok": True, "turns": turns}


@app.get("/api/dataset/export_ipynb")
def api_dataset_export_ipynb(request: Request, slug: str):
    """v3.9 — download this dataset's analysis conversation as a real Jupyter
    notebook (.ipynb): every question becomes a markdown cell, every piece of
    code (agent-written or user-run) becomes a code cell, with the recorded
    output noted. Users get the full notebook experience locally without us
    hosting kernels."""
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    _ = _actor_from_request(request)

    _cid = {"n": 0}

    def _next_id():   # nbformat >= 4.5 requires a per-cell id (warns today, hard error later)
        _cid["n"] += 1
        return f"c{_cid['n']:04d}"

    def md(text):
        return {"cell_type": "markdown", "id": _next_id(), "metadata": {},
                "source": text}

    def codecell(src):
        return {"cell_type": "code", "id": _next_id(), "execution_count": None,
                "metadata": {}, "outputs": [], "source": src}

    cells = [md(f"# Analysis notebook — dataset `{slug}`\n\n"
                f"Exported from the platform's analysis conversation on "
                f"{time.strftime('%Y-%m-%d %H:%M')}.\n\n"
                f"**To run locally:** put this notebook next to the dataset's "
                f"CSV files (and an `images/` + `labels/` folder for image "
                f"datasets) — the cells read them with relative paths. "
                f"`plt.savefig('out.png')` lines can be removed; figures render "
                f"inline in Jupyter.")]
    p = _DATASET_ANALYSIS_DIR / f"{slug}_chat.jsonl"
    n_code = 0
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                t = json.loads(line)
            except Exception:
                continue
            if t.get("goal"):
                cells.append(md(f"### ❓ {t['goal']}\n\n*({t.get('ts', '')})*"))
            if t.get("kind") in ("codegen", "run_code") and t.get("code"):
                who = ("user-edited / pasted code" if t.get("kind") == "run_code"
                       else "code the agent wrote for this question")
                cells.append(md(f"*{who}:*"))
                cells.append(codecell(t["code"]))
                n_code += 1
                if t.get("answer"):
                    cells.append(md("Recorded output on the platform:\n```\n"
                                    + str(t["answer"])[:1200] + "\n```"))
            elif t.get("answer"):
                cells.append(md(f"**Agent:** {str(t['answer'])[:1200]}"))
    if n_code == 0:
        cells.append(md("_No code cells yet — ask the agent for a plot or open "
                        "the `</>` workbench on the platform first._"))
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3",
                                      "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    return Response(
        json.dumps(nb, ensure_ascii=False),
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition":
                 f'attachment; filename="{slug}_analysis.ipynb"'})


@app.post("/api/dataset/run_code")
async def api_dataset_run_code(request: Request):
    """v3.8 — the OPEN CODE WORKBENCH (prof's ask). POST {slug, code}: run
    user-edited or pasted analysis code (e.g. optimized by ChatGPT/Gemini) against
    a staged COPY of this dataset, inside the same sandbox as agent-generated code
    (AST whitelist -> subprocess rlimits -> wall-clock kill). Returns stdout /
    stderr / plot. Nothing is faked: errors come back verbatim."""
    actor = _actor_from_request(request)
    try:
        body = await request.json()
    except Exception:
        body = {}
    slug = str(body.get("slug") or "")
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    code = str(body.get("code") or "")
    if not code.strip():
        raise HTTPException(400, "no code")
    if len(code) > 20000:
        raise HTTPException(413, "code too long (20k max)")
    root = _resolve_slug_dir(slug)
    if not root:
        raise HTTPException(404, "dataset not found")
    from . import analysis_agent as _aa, code_analyst as _ca
    ctx = _aa.load_context(str(root))
    why = _ca.check_code(code)
    if why:
        return {"ok": False, "error": f"rejected by the safety checker: {why}",
                "safety": True}
    import tempfile as _tf
    wd = Path(_tf.mkdtemp(prefix="usercode_"))
    try:
        _an = _analyze_dataset(slug)
    except Exception:
        _an = None
    have_tab, img_m, _extra = _stage_for_workbench(
        root, ctx, wd, modality=next(iter((_an or {}).get("modality") or {}), None),
        analysis=_an)
    if not have_tab and not img_m.get("staged"):
        return {"ok": False, "error": "nothing to stage for this dataset — the "
                                      "workbench supports tabular (CSV) and image datasets"}
    r = _ca.run_sandboxed(code, wd)
    plot_url, pid = (None, None)
    if r.get("plot"):
        plot_url, pid = _publish_codegen_plot(slug, wd / "out.png")
    out = {"ok": bool(r.get("ok")), "mode": "codegen", "user_code": True,
           "answer": (r.get("stdout") or "").strip()[:1500],
           "error": (None if r.get("ok") else (r.get("stderr") or "run failed")[:800]),
           "code": code, "plot_url": plot_url,
           "staged": {"tabular": have_tab, "images": len(img_m.get("staged") or [])}}
    _agent_chat_append(slug, {"kind": "run_code", "by": actor, "ok": out["ok"],
                              "answer": out["answer"][:400], "code": code[:4000],
                              "plot": bool(plot_url), "plot_id": pid,
                              "error": (out["error"] or "")[:200]})
    return out


def _cluster_llm_infer(prompt_text: str, model: str, sid: str, pct0: int = 30,
                       minutes: int = 20) -> tuple:
    """v3.9: one prompt → one completion on the CLUSTER big model, blocking (for
    background threads only). Reuses the proven run_llm_infer.sh sbatch gateway
    (stage prompt file → sbatch → poll result json). Returns (ok, text|error)."""
    import base64 as _b64
    pb64 = _b64.b64encode(prompt_text.encode()).decode()
    jobtag = "c" + time.strftime("%m%d%H%M%S") + _secrets.token_hex(2)
    stage = ("mkdir -p results/framework/llm_infer; "
             f"echo {pb64} | base64 -d > results/framework/llm_infer/{jobtag}.prompt; "
             "git fetch origin >/dev/null 2>&1; "
             "git checkout origin/main -- weed_llm_benchmark/run_llm_infer.sh 2>/dev/null; "
             "cp -f weed_llm_benchmark/run_llm_infer.sh run_llm_infer.sh 2>/dev/null; true")
    _slurm(["bash", "-lc", stage], timeout=60)
    export = ",".join(["ALL", f"LLM_MODEL={model}", f"LLM_JOBTAG={jobtag}"])
    r = _slurm(["sbatch", f"--export={export}", "run_llm_infer.sh"], timeout=25)
    if not (r.get("ok") and "Submitted batch job" in (r.get("stdout") or "")):
        return False, ("cluster job submit failed: "
                       + (r.get("stderr") or r.get("stdout") or "")[:160])
    import time as _t
    for i in range(minutes * 4):
        _t.sleep(15)
        pr = _slurm(["bash", "-lc",
                     f"cat results/framework/llm_infer/{jobtag}.json 2>/dev/null"],
                    timeout=20)
        outx = (pr.get("stdout") or "").strip()
        if outx:
            try:
                d = json.loads(outx)
                if d.get("ok"):
                    return True, d.get("text") or ""
                return False, "cluster model error: " + str(d.get("error"))[:160]
            except Exception:
                pass
        _bg_set(sid, progress={"stage": f"{model} on the cluster GPU",
                               "pct": min(pct0 + i, 90)})
    return False, "cluster job timed out (queue busy or still running)"


@app.post("/api/dataset/codegen_deep/submit")
def api_dataset_codegen_deep_submit(request: Request, payload: dict = Body(default={})):
    """v3.9 — DEEP code analysis (prof's direction: the smartest OPEN models on
    the cluster, async with progress). The analysis code for the question is
    written by the big cluster model (one round-trip), then executed in the same
    local sandbox; if it errors, repair rounds use the LOCAL coder model so a
    fix never costs another cluster job. Poll /api/submit/status?id=..."""
    actor = _actor_from_request(request)
    if not _can_use_cluster(actor):
        raise HTTPException(403, "Deep code analysis runs on the cluster GPU — "
                                 "restricted to admins / cluster-granted users. "
                                 "The instant local analysis is open to all.")
    body = payload if isinstance(payload, dict) else {}
    slug = str(body.get("slug") or "").strip()
    goal = str(body.get("goal") or "").strip()[:500]
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    if not goal:
        raise HTTPException(400, "no goal")
    root = _resolve_slug_dir(slug)
    if not root:
        raise HTTPException(404, "dataset not found")
    try:
        _dom = (_read_manual_uploads().get(slug, {}).get("domain")
                or (json.load(open(REGISTRY_PATH)).get("datasets", {}).get(slug, {}) or {}).get("domain")
                or "weed")
    except Exception:
        _dom = "weed"
    model = _analysis_cluster_model(_dom, str(body.get("model") or ""))
    sid = "g" + time.strftime("%m%d%H%M%S") + _secrets.token_hex(2)
    _bg_set(sid, status="running", kind="codegen_deep", model=model, where="cluster",
            progress={"stage": "staging dataset copy", "pct": 8})

    def _runner():
        try:
            from . import analysis_agent as _aa, code_analyst as _ca, llm_providers as _llmp
            import tempfile as _tf
            ctx = _aa.load_context(str(root))
            try:
                _an = _analyze_dataset(slug)
            except Exception:
                _an = None
            wd = Path(_tf.mkdtemp(prefix="deepcode_"))
            have_tab, img_m, extra = _stage_for_workbench(
                root, ctx, wd,
                modality=next(iter((_an or {}).get("modality") or {}), None),
                analysis=_an)
            if not have_tab and not img_m.get("staged"):
                _bg_set(sid, status="failed", error="nothing to stage for this dataset",
                        progress={"stage": "failed", "pct": 100})
                return
            calls = {"n": 0}

            def llm_code(p, s):
                calls["n"] += 1
                if calls["n"] == 1:
                    _bg_set(sid, progress={"stage": f"queuing {model} on the cluster",
                                           "pct": 20})
                    okx, text = _cluster_llm_infer(s + "\n\n" + p, model, sid)
                    if okx:
                        _bg_set(sid, progress={"stage": "running its code in the sandbox",
                                               "pct": 92})
                        return text
                    _bg_set(sid, progress={"stage": "cluster unavailable — local coder",
                                           "pct": 60})
                    return ""      # empty → the loop retries; retries go local
                rr = _llmp.chat("ollama:qwen2.5-coder:7b", p, system=s,
                                max_tokens=900, timeout=180)
                return rr.get("text", "") if rr.get("ok") else ""

            r = _ca.write_and_run(goal, ctx["files"], wd, llm_code, extra_brief=extra)
            plot_url, pid2 = (None, None)
            if r.get("plot"):
                plot_url, pid2 = _publish_codegen_plot(slug, wd / "out.png")
            mdl = f"cluster:{model}" + (" + local repair" if calls["n"] > 1 else "")
            if r.get("ok"):
                resp = {"ok": True, "mode": "codegen", "deep": True, "goal": goal,
                        "answer": (r.get("stdout") or "").strip()[:1500],
                        "code": r.get("code", ""), "plot_url": plot_url,
                        "attempts": r.get("attempts"), "model": mdl}
                _agent_chat_append(slug, {"kind": "codegen", "goal": goal + " [deep]",
                                          "answer": resp["answer"][:400],
                                          "code": resp["code"][:4000],
                                          "plot": bool(plot_url), "plot_id": pid2})
                _bg_set(sid, status="done", result=resp,
                        progress={"stage": "done", "pct": 100})
            else:
                _bg_set(sid, status="done",
                        result={"ok": False, "mode": "codegen", "deep": True,
                                "goal": goal, "model": mdl, "code": r.get("code", ""),
                                "error": (r.get("stderr") or "code generation failed")[:800]},
                        progress={"stage": "failed", "pct": 100})
        except Exception as e:
            _bg_set(sid, status="failed", error=f"{type(e).__name__}: {str(e)[:200]}",
                    progress={"stage": "failed", "pct": 100})

    _threading.Thread(target=_runner, daemon=True).start()
    return JSONResponse({"ok": True, "submit_id": sid, "model": model, "where": "cluster",
                         "poll": f"/api/submit/status?id={sid}"})


def _label_verdict_state(slug: str) -> dict:
    """Replay {slug}_label_verdicts.jsonl → {file_stem: keep|bad} (latest wins)."""
    p = _DATASET_ANALYSIS_DIR / f"{slug}_label_verdicts.jsonl"
    st: dict = {}
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(line)
                f, v = ev.get("file"), ev.get("verdict")
                if f and v == "clear":
                    st.pop(f, None)
                elif f and v in ("keep", "bad"):
                    st[f] = v
            except Exception:
                continue
    return st


def _label_class_map(slug: str) -> dict:
    """v3.60.0: {class id (str): class name} for one dataset's label files, the
    name being the one /classes uses (_slug_class_entries: a cwd12 copy by its
    id space, a legacy list by species, any other slug by its real names).
    Unnamed ids ("class N" placeholders) are left out."""
    try:
        info = (_get_cached_registry().get("datasets") or {}).get(slug) or {}
    except Exception:
        info = {}
    names = info.get("class_names") or []
    if not names and slug not in CWD12_ID_SPACE:
        try:
            root = _resolve_slug_dir(slug)
            names = _current_class_names(Path(root)) if root else []
        except Exception:
            names = []
    out = {}
    for canon, cid, raw in _slug_class_entries(slug, names):
        if canon and not re.match(r"^class \d+$", str(raw)):
            out[str(cid)] = canon
    return out


@app.post("/api/dataset/label_verdict")
async def api_dataset_label_verdict(request: Request):
    """v3.8.2 — one-click human verdict on a flagged label, straight from the chat
    montage. POST {slug, file, verdict: keep|bad|clear, cid?}. 'bad' is ALSO
    forwarded into the existing per-class exemplar store (verdict 'bad') so the
    established curation loop (/classes, round filter) sees it.
    v3.60.0: the class is resolved here from the box's class id (cid); a class
    name sent by the client is not trusted."""
    actor = _actor_from_request(request)
    try:
        body = await request.json()
    except Exception:
        body = {}
    slug = str(body.get("slug") or "")
    fstem = str(body.get("file") or "").strip()
    verdict = str(body.get("verdict") or "")
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug) or not fstem or \
       not re.match(r"^[A-Za-z0-9_.-]+$", fstem) or verdict not in ("keep", "bad", "clear"):
        raise HTTPException(400, "bad slug/file/verdict")
    _DATASET_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    with open(_DATASET_ANALYSIS_DIR / f"{slug}_label_verdicts.jsonl", "a") as f:
        f.write(json.dumps({"file": fstem, "verdict": verdict, "by": actor,
                            "ts": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    forwarded = False
    cid = body.get("cid")
    cls = _label_class_map(slug).get(str(cid), "") if verdict == "bad" and cid is not None else ""
    if verdict == "bad" and cls and _cls_ok(cls):
        try:  # feed the established curation store (latest-wins jsonl)
            _exemplar_append(cls, [{"img": f"{slug}/{fstem}", "verdict": "bad",
                                    "ts": _time_cls.time(),
                                    "ts_h": _time_cls.strftime(
                                        "%Y-%m-%d %H:%M:%S UTC", _time_cls.gmtime())}])
            forwarded = True
        except Exception as e:
            log.warning(f"[label_verdict] exemplar forward failed: {e}")
    return {"ok": True, "file": fstem, "verdict": verdict, "forwarded": forwarded}


@app.get("/api/dataset/codegen_plot")
def api_dataset_codegen_plot(request: Request, slug: str, pid: str = ""):
    """v3.7 — serve the plot produced by the agent's generated analysis code.
    v3.9: with ?pid= serves that specific turn's persisted plot (so restored
    conversations show their figures); without it, the latest (legacy path)."""
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    _ = _actor_from_request(request)
    if pid:
        if not re.match(r"^[A-Za-z0-9_]+$", pid):
            raise HTTPException(400, "bad pid")
        p = _DATASET_ANALYSIS_DIR / f"{slug}_plot_{pid}.png"
    else:
        p = _DATASET_ANALYSIS_DIR / f"{slug}_codegen.png"
    if not p.is_file():
        raise HTTPException(404, "no generated plot")
    return FileResponse(str(p), media_type="image/png")


@app.get("/api/dataset/classnames")
def api_dataset_classnames_get(request: Request, slug: str):
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    _ = _actor_from_request(request)
    root = _resolve_slug_dir(slug)
    if root is None:
        raise HTTPException(404, "dataset files not found on this host")
    return JSONResponse({"ok": True, "slug": slug, "names": _current_class_names(Path(root))})


@app.post("/api/dataset/classnames")
async def api_dataset_classnames_set(request: Request, slug: str):
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    # v3.9.3: same class of hole as the delete one the prof found — this REWRITES
    # data.yaml on disk, so it must be uploader-or-admin too.
    _require_dataset_owner(_actor_from_request(request), slug, "rename classes in")
    body = await request.json()
    names = [re.sub(r"[^A-Za-z0-9 _\-()]", "", str(x)).strip()[:60] for x in (body.get("names") or [])]
    if not names or not any(names):
        raise HTTPException(400, "names required")
    names = [n or f"class {i}" for i, n in enumerate(names)]
    root = _resolve_slug_dir(slug)
    if root is None:
        raise HTTPException(404, "dataset files not found on this host")
    root = Path(root)
    # 1. data.yaml — inline-list form (the analyzer's parser reads this form)
    quoted = ", ".join("'" + n.replace("'", "") + "'" for n in names)
    (root / "data.yaml").write_text(f"names: [{quoted}]\nnc: {len(names)}\n")
    # 2. registry (Mongo + JSON dual-write, best-effort)
    wrote = {}
    try:
        from . import db as _dbcn
        wrote = _dbcn.upsert_slug(slug, {"class_names": names})
    except Exception as e:
        log.warning(f"[classnames] registry update failed for {slug}: {e}")
    # 3. invalidate cached analysis so the next view shows the real names
    try:
        (_DATASET_ANALYSIS_DIR / f"{slug}.json").unlink(missing_ok=True)
    except Exception:
        pass
    return JSONResponse({"ok": True, "slug": slug, "names": names, "registry": wrote})


# ===========================================================================
# v3.0.165 — INTELLIGENT dataset analysis (P2). Detect concrete data issues in
# CODE first (grounded), then have the lab-local LLM turn the EDA + issues into a
# readable report + training-readiness verdict. Degrades to a rules-only report
# when no LLM is reachable. English only.
# ===========================================================================
# v3.1 (P5 de-monolith, step 2): _detect_dataset_issues extracted verbatim into
# dataset_quality.py (pure, unit-testable). Imported back under the same name so
# every caller is unchanged.
from .dataset_quality import detect_dataset_issues as _detect_dataset_issues  # noqa: E402


def _rules_readiness(a: dict, issues: list) -> dict:
    ann = (a.get("annotations") or {})
    typ = ann.get("type")
    n = a.get("n_images") or 0
    # v3.0.187: non-image data has its own readiness story. A sensor/tabular
    # dataset with a detected label column is ALREADY labeled — don't send it to
    # "labeling". But the model trainer is vision-only today, so be honest: it's
    # analysis-ready, and a trainer for this modality is "not yet".
    _mdet = a.get("modality_detail") or {}
    for _mk in ("sensor", "video", "audio", "pointcloud", "text"):
        det = _mdet.get(_mk)
        if det:
            rows = det.get("total_rows") or 0
            nfiles = det.get("n_files") or det.get("n") or 0
            if det.get("label_column") and (det.get("n_classes") or 0) >= 2:
                return {"ready": False, "suggested_task": "analyze",
                        "reason": (f"This {_mk} data is already labeled by "
                                   f"'{det['label_column']}' ({det.get('n_classes')} classes, "
                                   f"~{rows} rows across {nfiles} files). It's ready to analyze; "
                                   f"a {_mk} model trainer isn't wired yet (vision-only today).")}
            return {"ready": False, "suggested_task": "analyze",
                    "reason": (f"{_mk} dataset ({nfiles} files, ~{rows} rows). No label column "
                               f"detected — add one (e.g. a 'label' column) to make it trainable "
                               f"once a {_mk} trainer lands; you can analyze it now.")}
    task = ("classification" if typ == "classification"
            else "detection" if typ in ("yolo", "coco", "voc") else None)
    blocking = [i for i in issues if i["severity"] == "high"]
    ready = bool(task) and n >= 20 and not blocking
    if not task:
        reason = "No usable labels/classes yet — add annotations or class subfolders before training."
    elif blocking:
        reason = "Fix the high-severity issues first: " + "; ".join(i["title"] for i in blocking) + "."
    else:
        reason = f"Has {n} images and {task} labels; good enough to start a training run."
    return {"ready": ready, "reason": reason, "suggested_task": task or "labeling"}


def _ai_review_prepare(slug: str, refresh: bool = False) -> dict:
    """Compute the rules review + the model prompt for a dataset — the shared input
    for BOTH the sync (lab small model) and async (big cluster model) review paths.
    Returns {cached: <final result>} on cache-hit / error, else {cached: None, base,
    a, issues, goal, facts, usr, sys_p, model, model_source, place}."""
    cache = _DATASET_ANALYSIS_DIR / f"{slug}.ai.json"
    if not refresh and cache.is_file():
        try:
            cached = json.load(open(cache))
            # v3.60.0: a cwd12 copy's review written before v3.60.0 names the
            # legacy labels as species ("Carpetweeds are 16x ..."), beside the
            # species-named counts of _species_analysis; regenerate it.
            if (slug not in CWD12_ID_SPACE
                    or (isinstance(cached, dict) and cached.get("names_vocab") == "species")):
                return {"cached": cached}
        except Exception:
            pass
    a = _analyze_dataset(slug)
    if not a.get("ok"):
        return {"cached": {"ok": False, "slug": slug, "error": a.get("error", "analysis unavailable")}}
    # v3.0.179: thresholds from THIS dataset's project/domain config.
    _thr = None
    _domcfg = None
    try:
        from . import db as _dbc2
        _dom = (_read_manual_uploads().get(slug, {}).get("domain")
                or (json.load(open(REGISTRY_PATH)).get("datasets", {}).get(slug, {}) or {}).get("domain")
                or "weed")
        _domcfg = _dbc2.get_domain_config(_dom)
        _thr = _domcfg.get("thresholds")
    except Exception:
        _thr = None
    issues = _detect_dataset_issues(a, thr=_thr)
    readiness = _rules_readiness(a, issues)
    try:
        goal = (_read_manual_uploads().get(slug, {}).get("goal") or "").strip()
    except Exception:
        goal = ""
    ann = a.get("annotations") or {}
    _mdet = a.get("modality_detail") or {}
    _prim_mod = "image"
    for _mk in ("sensor", "video", "audio", "pointcloud", "text"):
        if _mdet.get(_mk):
            _prim_mod = _mk
            break
    facts = {
        "stated_goal": goal or None,
        "primary_modality": _prim_mod,
        "n_images": a.get("n_images"), "modality": a.get("modality"),
        "splits": a.get("splits"), "annotation_type": ann.get("type"),
        "classes": (ann.get("classes") or [])[:20], "per_class": ann.get("per_class") or {},
        "labeled_images": ann.get("labeled_images"),
        "image_size": {k: (a.get("images") or {}).get(k) for k in ("width", "height")},
        "near_duplicates": a.get("near_duplicates"),
        "detected_issues": issues,
    }
    if _prim_mod != "image":
        for _k in ("n_images", "image_size", "labeled_images"):
            facts.pop(_k, None)
        _dd = _mdet.get(_prim_mod)
        # v3.1.8: for SENSOR, send the model a COMPACT, already-interpreted detail —
        # the small lab model mis-reads raw per-column numbers (e.g. turns 0.85% into
        # "85%"), so we hand it the signal_quality verdict + shape, not raw stats. The
        # exact per-signal numbers are shown deterministically in the UI card + the
        # summary line prepended in _ai_review_merge, so nothing accurate is lost.
        if _prim_mod == "sensor" and isinstance(_dd, dict):
            _dd = {
                "n_files": _dd.get("n_files"), "total_rows": _dd.get("total_rows"),
                "sampling_hz_est": _dd.get("sampling_hz_est"),
                "label_column": _dd.get("label_column"), "n_classes": _dd.get("n_classes"),
                "columns": [c for t in (_dd.get("tables") or [])[:1] for c in (t.get("cols") or [])][:24],
                "signal_quality": _dd.get("signal_quality"),
            }
            _an = a.get("sensor_anomalies")
            if _an:
                _bt = {}
                for _f in _an.get("files", []):
                    for _k, _v in (_f.get("by_type") or {}).items():
                        _bt[_k] = _bt.get(_k, 0) + _v
                _dd["anomalies"] = {"overall_level": _an.get("overall_level"),
                                    "total_events": _an.get("total_events"), "by_type": _bt}
            _cm = a.get("cross_modal")
            if _cm and _cm.get("n_correlated"):
                _dd["cross_sensor_correlated_moments"] = {
                    "count": _cm.get("n_correlated"),
                    "times_s": [c.get("t") for c in (_cm.get("correlated") or [])[:6]]}
        facts["data_detail"] = _dd
    base = {"ok": True, "slug": slug, "source": "rules", "issues": issues, "goal": goal,
            "training_readiness": readiness, "computed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    # v3.0.182 (P2): route the model through the role-based router.
    from . import model_router as _mr, llm_providers as _llmp
    _cfg = _read_model_config()
    _pick = _mr.resolve("analysis_summary", domain_config=_domcfg,
                        global_roles=(_cfg.get("roles") or {}),
                        provider_status=_llmp.provider_status())
    model = os.environ.get("PLANNER_MODEL") or _pick["model"]
    _fit = ('"fitness": {"matches_goal": bool, "note": "does this dataset fit its stated_goal? what is '
            'missing to achieve that goal?"}, ' if goal else "")
    if _prim_mod == "image":
        _mod_guide = ("This is an IMAGE dataset — assess class distribution, "
                      "annotation coverage, image sizes, duplicates.")
    else:
        _mod_guide = (
            f"This is a {_prim_mod.upper()} dataset (NOT images) — do NOT ask for "
            "images or image annotations. Review `data_detail`: the columns/signals, "
            "the `label_column` + `class_balance` (if present the data is ALREADY "
            "labeled — judge class balance, not 'missing labels'), the sampling rate, "
            "signal ranges, number of files/rows, and whether it fits the stated_goal.")
    sys_p = ("You are a data-quality assistant for a research dataset platform. Given dataset FACTS "
             "(already-computed stats + rule-detected issues" + (" + a stated_goal" if goal else "") +
             "), write a concise, practical review for a student. " + _mod_guide + " "
             "Respond with STRICT JSON only, no "
             'prose, shape: {"summary": "2-3 sentence plain-English overview", '
             + _fit +
             '"issues": [{"severity":"high|medium|low","title":str,"detail":str}], '
             '"recommendations": ["actionable next step", ...]}. '
             "Keep the given detected_issues and add any you infer. Be honest and specific. "
             "If the FACTS contain signal_quality / per-signal noise numbers (data_detail), and "
             "especially if the stated_goal asks about noise/quality, QUOTE the actual numbers in the "
             "summary — the overall noise level and the noisiest signal(s) with their noise % / SNR — "
             "do not give a generic answer when real metrics are present.")
    usr = "Dataset FACTS:\n" + json.dumps(facts)[:3800]
    return {"cached": None, "base": base, "a": a, "issues": issues, "goal": goal,
            "facts": facts, "usr": usr, "sys_p": sys_p, "model": model,
            "model_source": _pick.get("source"), "place": _pick.get("place")}


def _ai_review_merge(prep: dict, model_text: str, model: str = None,
                     model_source: str = None, model_place: str = None,
                     llm_error: str = None) -> dict:
    """Merge a model's raw answer into the rules base; cache + return the final
    review. Shared by the sync + async paths so both produce identical structure."""
    result = dict(prep["base"])
    issues = prep["issues"]; goal = prep["goal"]; a = prep["a"]
    ann = a.get("annotations") or {}
    model = model or prep["model"]
    # v3.1.8: deterministic noise finding — the small lab model is inconsistent at
    # quoting numbers, so when signal_quality metrics exist we compute a grounded
    # one-liner (real numbers) and prepend it to whatever the model says. This makes
    # "analyze the noise level" get a real, numeric answer every time.
    _noise_line = ""
    try:
        _sq = ((a.get("modality_detail") or {}).get("sensor") or {}).get("signal_quality")
        if _sq:
            _worst = None
            for _tb in ((a.get("modality_detail") or {}).get("sensor") or {}).get("tables", []):
                for _c, _z in (_tb.get("noise") or {}).items():
                    if _worst is None or _z["noise_pct"] > _worst[1]:
                        _worst = (_c, _z["noise_pct"], _z.get("snr_db"))
            _noise_line = (f"Noise level: {_sq['overall_noise_level'].upper()} "
                           f"(median {_sq['median_noise_pct']}% of range across {_sq['n_signals']} signals"
                           + (f"; noisiest: {_worst[0]} at {_worst[1]}%"
                              + (f", SNR {_worst[2]} dB" if _worst[2] is not None else "") if _worst else "")
                           + ").")
    except Exception:
        _noise_line = ""
    try:  # v3.1.9: deterministic anomaly one-liner (with a concrete "where")
        _an = a.get("sensor_anomalies")
        if _an and _an.get("total_events"):
            _bt = {}
            for _f in _an.get("files", []):
                for _k, _v in (_f.get("by_type") or {}).items():
                    _bt[_k] = _bt.get(_k, 0) + _v
            _ex = None
            for _f in _an.get("files", []):
                if _f.get("events"):
                    _e0 = _f["events"][0]
                    _ex = (f"{_e0['type'].replace('_', ' ')}"
                           + (f" in {_e0['signal']}" if _e0.get("signal") else "")
                           + (f" at t={_e0['time']}s" if _e0.get("time") is not None else ""))
                    break
            _noise_line += (f" Anomalies: {_an['overall_level'].upper()} "
                            f"({_an['total_events']} events — "
                            + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in _bt.items())
                            + (f"; e.g. {_ex}" if _ex else "") + ").")
        elif _an is not None and _an.get("total_events") == 0:
            _noise_line += " Anomalies: none detected."
        _cm = a.get("cross_modal")
        if _cm and _cm.get("n_correlated"):
            _c0 = (_cm.get("correlated") or [{}])[0]
            _noise_line += (f" Cross-sensor: {_cm['n_correlated']} moment(s) where "
                            f"multiple sensors flagged together"
                            + (f" (e.g. {_c0.get('n_files')} sensors at t={_c0.get('t')}s)"
                               if _c0.get("t") is not None else "") + ".")
    except Exception:
        pass
    model_source = model_source or prep.get("model_source")
    try:
        m = re.search(r"\{.*\}", model_text or "", re.S)
        if m:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and obj.get("summary"):
                merged = list(issues)
                seen = {str(i.get("title", "")).lower() for i in issues}
                for mi in (obj.get("issues") or []):
                    if isinstance(mi, dict) and mi.get("title") and str(mi["title"]).lower() not in seen:
                        merged.append({"severity": mi.get("severity", "low"),
                                       "title": str(mi["title"])[:120],
                                       "detail": str(mi.get("detail", ""))[:300]})
                        seen.add(str(mi["title"]).lower())
                result.update({
                    "source": "ai", "model": model, "model_role": "analysis_summary",
                    "model_source": model_source, "model_place": model_place or prep.get("place"),
                    "summary": ((_noise_line + " ") if _noise_line else "") + str(obj.get("summary"))[:800],
                    "issues": merged[:10],
                    "recommendations": [str(x)[:300] for x in (obj.get("recommendations") or [])][:8],
                })
                if goal and isinstance(obj.get("fitness"), dict):
                    result["fitness"] = {"matches_goal": bool(obj["fitness"].get("matches_goal")),
                                         "note": str(obj["fitness"].get("note", ""))[:500]}
    except Exception as e:
        result["llm_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    if result["source"] != "ai":
        if llm_error:
            result["llm_error"] = llm_error
        result.setdefault("llm_error", "model reply not usable")
        result["summary"] = ("Rules-only review (no AI model reachable). "
                             f"{a.get('n_images')} images, "
                             f"{ann.get('type')} labels, {len(issues)} issue(s) flagged.")
        result.setdefault("recommendations",
                          [i["detail"] for i in issues] or ["Dataset looks basically fine — try a training run."])
    result.setdefault("names_vocab", "species")   # v3.60.0: see _ai_review_prepare
    try:
        _DATASET_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
        json.dump(result, open(_DATASET_ANALYSIS_DIR / f"{prep['base']['slug']}.ai.json", "w"), indent=2)
    except Exception:
        pass
    return result


def _analyze_dataset_ai(slug: str, refresh: bool = False) -> dict:
    """Sync review: uses the reachable (lab) model, graceful rules fallback."""
    prep = _ai_review_prepare(slug, refresh)
    if prep.get("cached") is not None:
        return prep["cached"]
    try:
        from . import llm_providers as _llm
        r = _llm.chat(prep["model"], prep["usr"], system=prep["sys_p"],
                      max_tokens=700, timeout=60)
        if r.get("ok") and (r.get("text") or "").strip():
            return _ai_review_merge(prep, r["text"])
        return _ai_review_merge(prep, "", llm_error=(r.get("error") or "model reply not usable"))
    except Exception as e:
        return _ai_review_merge(prep, "", llm_error=f"{type(e).__name__}: {str(e)[:160]}")


@app.get("/api/dataset/analyze/ai")
def api_dataset_analyze_ai(request: Request, slug: str, refresh: int = 0):
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    _ = _actor_from_request(request)
    return JSONResponse(_analyze_dataset_ai(slug, refresh=bool(refresh)))


def _analysis_cluster_model(domain: str, override: str = "") -> str:
    """Bare cluster ollama model name for the big-model review: explicit override
    → project config.model_routing.analysis_cluster → global 'analysis_cluster'
    role → gemma4 (the proven llm_infer default). Strips any 'ollama:' prefix."""
    m = str(override or "").strip()
    if not m:
        try:
            from . import db as _dbm
            m = str((_dbm.get_domain_config(domain).get("model_routing") or {}).get("analysis_cluster") or "")
        except Exception:
            m = ""
    if not m:
        m = str((_read_model_config().get("roles") or {}).get("analysis_cluster") or "")
    m = m or "glm-4.7-flash"   # v3.0.189: default big analysis brain (deployed on cluster)
    return re.sub(r"[^A-Za-z0-9_.:-]", "", m.split(":", 1)[1] if m.startswith("ollama:") else m)[:60] or "glm-4.7-flash"


@app.post("/api/dataset/analyze/ai/submit")
def api_dataset_analyze_ai_submit(request: Request, payload: dict = Body(default={})):
    """v3.0.188 (prof direction): run the dataset AI review on a BIG OPEN model on
    the CLUSTER, async — submit → poll /api/submit/status (live progress) → merged
    review. Reuses the proven llm_infer cluster-job gateway. The instant rules /
    small-lab review (GET .../analyze/ai) stays as the immediate fallback."""
    actor = _actor_from_request(request)
    if not _can_use_cluster(actor):
        raise HTTPException(403, "A big-model review runs on the cluster GPU — restricted "
                                 "to admins / cluster-granted users. The instant rules review is open to all.")
    body = payload if isinstance(payload, dict) else {}
    slug = str(body.get("slug") or "").strip()
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad/missing slug")
    try:
        _dom = (_read_manual_uploads().get(slug, {}).get("domain")
                or (json.load(open(REGISTRY_PATH)).get("datasets", {}).get(slug, {}) or {}).get("domain")
                or "weed")
    except Exception:
        _dom = "weed"
    model = _analysis_cluster_model(_dom, str(body.get("model") or ""))
    sid = "a" + time.strftime("%m%d%H%M%S") + _secrets.token_hex(2)
    _bg_set(sid, status="running", kind="analyze_ai", model=model, where="cluster",
            progress={"stage": "preparing dataset facts", "pct": 8})

    def _runner():
        try:
            prep = _ai_review_prepare(slug, refresh=True)
            if prep.get("cached") is not None:
                _bg_set(sid, status="done", result=prep["cached"], progress={"stage": "done", "pct": 100})
                return
            _bg_set(sid, progress={"stage": "queuing cluster job", "pct": 20})
            prompt = prep["sys_p"] + "\n\nDataset FACTS:\n" + json.dumps(prep["facts"])[:3500]
            import base64 as _b64
            pb64 = _b64.b64encode(prompt.encode()).decode()
            jobtag = "i" + time.strftime("%m%d%H%M%S") + _secrets.token_hex(2)
            stage = ("mkdir -p results/framework/llm_infer; "
                     f"echo {pb64} | base64 -d > results/framework/llm_infer/{jobtag}.prompt; "
                     "git fetch origin >/dev/null 2>&1; "
                     "git checkout origin/main -- weed_llm_benchmark/run_llm_infer.sh 2>/dev/null; "
                     "cp -f weed_llm_benchmark/run_llm_infer.sh run_llm_infer.sh 2>/dev/null; true")
            _slurm(["bash", "-lc", stage], timeout=60)
            export = ",".join(["ALL", f"LLM_MODEL={model}", f"LLM_JOBTAG={jobtag}"])
            r = _slurm(["sbatch", f"--export={export}", "run_llm_infer.sh"], timeout=25)
            if not (r.get("ok") and "Submitted batch job" in (r.get("stdout") or "")):
                res = _ai_review_merge(prep, "", llm_error="cluster job submit failed: "
                                       + (r.get("stderr") or r.get("stdout") or "")[:160])
                _bg_set(sid, status="done", result=res, progress={"stage": "submit failed", "pct": 100})
                return
            _bg_set(sid, progress={"stage": f"{model} running on cluster GPU (queued)", "pct": 40})
            # poll the result file the job writes (ControlMaster SSH reused → cheap).
            text = None
            import time as _t
            for i in range(80):            # ~ up to 20 min (job queue + cold load + gen)
                _t.sleep(15)
                pr = _slurm(["bash", "-lc",
                             f"cat results/framework/llm_infer/{jobtag}.json 2>/dev/null"], timeout=20)
                out = (pr.get("stdout") or "").strip()
                if out:
                    try:
                        d = json.loads(out)
                        text = d.get("text") if d.get("ok") else ""
                        if not d.get("ok"):
                            res = _ai_review_merge(prep, "", llm_error="cluster model error: "
                                                   + str(d.get("error"))[:160])
                            _bg_set(sid, status="done", result=res, progress={"stage": "model error", "pct": 100})
                            return
                        break
                    except Exception:
                        pass
                _bg_set(sid, progress={"stage": f"{model} running on cluster GPU",
                                       "pct": min(40 + i * 2, 90)})
            if not text:
                res = _ai_review_merge(prep, "", llm_error="cluster job timed out (still running or queue busy)")
                _bg_set(sid, status="done", result=res, progress={"stage": "timed out", "pct": 100})
                return
            _bg_set(sid, progress={"stage": "parsing review", "pct": 95})
            res = _ai_review_merge(prep, text, model="ollama:" + model,
                                   model_source="cluster", model_place="cluster")
            _bg_set(sid, status="done", result=res, progress={"stage": "done", "pct": 100})
        except Exception as e:
            _bg_set(sid, status="failed", error=f"{type(e).__name__}: {str(e)[:200]}",
                    progress={"stage": "failed", "pct": 100})

    _threading.Thread(target=_runner, daemon=True).start()
    return JSONResponse({"ok": True, "submit_id": sid, "model": model, "where": "cluster",
                         "poll": f"/api/submit/status?id={sid}"})


# ===========================================================================
# v3.0.168 — server-side speech-to-text (P4). faster-whisper on the lab GPU:
# more accurate + multilingual than the browser Web Speech API, and fully
# self-hosted (no cloud). Model is loaded lazily once + cached. Browser Web
# Speech stays as the instant fallback.
# ===========================================================================
import threading as _threading
_WHISPER = {"model": None, "device": None, "err": None}
_WHISPER_LOCK = _threading.Lock()
# v3.0.176 (Phase 0): single-flight semaphore for lab-GPU inference — the 12GB 3060
# can't run two models at once. Combined with asyncio.to_thread on the blocking
# call, this keeps the single-worker web event loop FREE (pages/uploads stay
# responsive) while one plan/voice/analysis inference runs.
import asyncio as _asyncio
_LAB_INFER_SEM = _asyncio.Semaphore(1)
# v3.0.177 (Phase 0.2): in-process registry for async submits. Slow work (stage
# data to cluster + sbatch, ~40-150s) runs in a background thread; the endpoint
# returns a submit_id immediately and the UI polls /api/submit/status. So the
# Train/Evaluate button never hangs.
_BG_JOBS = {}
_BG_JOBS_LOCK = _threading.Lock()


def _bg_set(sid: str, **kw) -> None:
    """Merge fields into a background job's status (progress-bar friendly)."""
    with _BG_JOBS_LOCK:
        cur = dict(_BG_JOBS.get(sid) or {})
        cur.update(kw)
        _BG_JOBS[sid] = cur


async def _start_bg_submit(kind: str, fn) -> str:
    """Run sync submit-work fn() in a thread; return a submit_id to poll."""
    sid = kind[0] + time.strftime("%m%d%H%M%S") + _secrets.token_hex(2)
    with _BG_JOBS_LOCK:
        _BG_JOBS[sid] = {"status": "pending", "kind": kind}
        if len(_BG_JOBS) > 500:                     # bound memory
            for k in list(_BG_JOBS)[:200]:
                _BG_JOBS.pop(k, None)

    async def _run():
        try:
            res = await _asyncio.to_thread(fn)
            # C4 honesty fix: "fn() returned without raising" is NOT "the work
            # succeeded". If the work reported {"ok": False} (e.g. data staging to
            # the cluster failed and the sbatch was never submitted), mark the job
            # FAILED so the poller can't show it as done. Non-dict / no "ok" key →
            # treat as done (nothing said it failed).
            ok = res.get("ok", True) if isinstance(res, dict) else True
            with _BG_JOBS_LOCK:
                _BG_JOBS[sid] = {"status": "done" if ok else "failed",
                                 "kind": kind, "result": res}
        except Exception as e:
            with _BG_JOBS_LOCK:
                _BG_JOBS[sid] = {"status": "failed", "kind": kind,
                                 "error": f"{type(e).__name__}: {str(e)[:200]}"}
    _asyncio.create_task(_run())
    return sid
_WHISPER_SIZE = os.environ.get("WHISPER_MODEL", "base")


def _get_whisper():
    if _WHISPER["model"] is not None or _WHISPER["err"]:
        return _WHISPER["model"]
    with _WHISPER_LOCK:
        if _WHISPER["model"] is not None or _WHISPER["err"]:
            return _WHISPER["model"]
        try:
            from faster_whisper import WhisperModel
        except Exception as e:
            _WHISPER["err"] = f"faster-whisper not installed: {e}"
            return None
        for dev, ct in (("cuda", "float16"), ("cpu", "int8")):
            try:
                _WHISPER["model"] = WhisperModel(_WHISPER_SIZE, device=dev, compute_type=ct)
                _WHISPER["device"] = f"{dev}/{ct}"
                log.info(f"[whisper] loaded {_WHISPER_SIZE} on {dev}/{ct}")
                return _WHISPER["model"]
            except Exception as e:
                _WHISPER["err"] = f"{type(e).__name__}: {str(e)[:160]}"
        return None


@app.post("/api/voice/transcribe")
async def api_voice_transcribe(request: Request):
    """Transcribe an uploaded audio clip (multipart 'audio' file, or raw body) to
    text with self-hosted Whisper. Returns {ok, text, device}. English by default."""
    _ = _actor_from_request(request)
    import tempfile as _tf
    lang = (request.query_params.get("lang") or "en").strip()[:8] or "en"
    data = b""
    ctype = (request.headers.get("content-type") or "").lower()
    try:
        if "multipart/form-data" in ctype:
            form = await request.form()
            uf = next((v for _k, v in form.multi_items()
                       if hasattr(v, "filename") and getattr(v, "filename", None)), None)
            if uf is not None:
                data = await uf.read()
        if not data:
            data = await request.body()
    except Exception as e:
        raise HTTPException(400, f"could not read audio: {type(e).__name__}")
    if not data:
        raise HTTPException(400, "no audio uploaded")
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(413, "audio too large (> 25 MB)")
    model = _get_whisper()
    if model is None:
        raise HTTPException(503, "speech-to-text unavailable: " + (_WHISPER["err"] or "model not loaded"))
    tmp = _tf.NamedTemporaryFile(prefix="voice_", suffix=".webm", delete=False)
    try:
        tmp.write(data); tmp.close()
        # v3.0.176: transcription is CPU/GPU-bound + blocking — run it OFF the event
        # loop behind the single-flight lock so the website doesn't hang for others.
        def _do_transcribe():
            segs, info = model.transcribe(tmp.name, language=(lang or None), beam_size=1)
            return "".join(s.text for s in segs).strip(), info.language
        async with _LAB_INFER_SEM:
            text, langd = await _asyncio.to_thread(_do_transcribe)
        return JSONResponse({"ok": True, "text": text, "language": langd,
                             "device": _WHISPER["device"]})
    except Exception as e:
        raise HTTPException(500, f"transcription failed: {type(e).__name__}: {str(e)[:160]}")
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass


# ===========================================================================
# v3.0.128 (Z4) — user-controlled Roboflow push CAP. Prof Zhang: the agent may
# push to Roboflow, but the USER sets the upper limit (max images per dataset
# the agent uploads). Stored per-domain in a lab-local push_caps.json (durable,
# never synced/clobbered). Enforced on BOTH the manual push (/api/labeling/push
# clamps to the cap) and the autonomous harvest auto-sync (PUSH_CAP env →
# run_v3_0_43_brain_harvest_oneshot.sh --cap-per-slug).
# ===========================================================================
_PUSH_CAPS_FILE = REPO / "results" / "framework" / "push_caps.json"
_DEFAULT_PUSH_CAP = 100
_MAX_PUSH_CAP = 2000


def _norm_domain(domain: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "", (domain or "weed").lower())[:40] or "weed"


def _read_push_caps() -> dict:
    try:
        if _PUSH_CAPS_FILE.is_file():
            return json.load(open(_PUSH_CAPS_FILE)) or {}
    except Exception:
        pass
    return {}


def _get_push_cap(domain: str) -> int:
    try:
        return int(_read_push_caps().get(_norm_domain(domain), _DEFAULT_PUSH_CAP))
    except Exception:
        return _DEFAULT_PUSH_CAP


def _set_push_cap(domain: str, cap: int) -> int:
    d = _norm_domain(domain)
    cap = max(1, min(int(cap), _MAX_PUSH_CAP))
    caps = _read_push_caps()
    caps[d] = cap
    _PUSH_CAPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(_PUSH_CAPS_FILE) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(caps, f, indent=2)
    os.replace(tmp, _PUSH_CAPS_FILE)
    return cap


@app.get("/api/domain/config")
def api_get_domain_config(domain: str = "weed"):
    """v3.0.179: the per-project config that drives taxonomy / queries / quality
    thresholds / roboflow project / model routing. Any signed-in user can read."""
    from . import db as _dbc
    dom = _norm_domain(domain)
    return JSONResponse({"ok": True, "domain": dom,
                         "config": _dbc.get_domain_config(dom),
                         "defaults": _dbc.DEFAULT_DOMAIN_CONFIG})


@app.post("/api/domain/config")
async def api_set_domain_config(request: Request):
    """Patch a project's config (owner/admin). Deep-merges into domain.config."""
    actor = _actor_from_request(request)
    try:
        body = await request.json()
    except Exception:
        body = {}
    dom = _norm_domain(body.get("domain") or "weed")
    from . import db as _dbc
    if not _can_manage_agent(actor, _dbc.get_domain(dom) or {"_id": dom}):
        raise HTTPException(403, "only the project owner or an admin can edit its config")
    patch = body.get("config")
    if not isinstance(patch, dict):
        raise HTTPException(400, "config must be an object")
    new_cfg = _dbc.set_domain_config(dom, patch, actor=actor)
    if new_cfg is None:
        raise HTTPException(503, "could not save (Mongo down or unknown project)")
    return JSONResponse({"ok": True, "domain": dom, "config": new_cfg})


# --------------------------------------------------------------------------- #
# v3.23.0 — EVIDENCE API. Every result this project produced lived in git and in
# JSON on disk while the platform itself showed none of it; D3 of the campaign
# plan asks that "a stranger can read the project page and see what ran, when,
# and what it scored". This serves exactly the artifacts the science is written
# from — no re-derivation, no hand-copied numbers.
# --------------------------------------------------------------------------- #
@app.get("/api/evidence")
def api_evidence(request: Request):
    _ = _actor_from_request(request)
    fw = REPO / "results" / "framework"
    out = {"ok": True, "sources": {}}

    def _load(name, path):
        try:
            out["sources"][name] = {"path": str(path.relative_to(REPO)),
                                    "mtime": int(path.stat().st_mtime)}
            return json.loads(path.read_text())
        except Exception as e:
            out["sources"][name] = {"path": str(path), "error": str(e)[:120]}
            return None

    fig = _load("figures_data", fw / "figures_data.json") or {}
    pool = _load("pool_report", fw / "pool_report.json") or {}

    # model leaderboard, newest evidence first; every row carries n and provenance
    board = []
    for pt in (fig.get("quality_vs_scale") or []):
        if pt.get("map50_95") is None or pt.get("historical"):
            continue
        board.append({"label": pt.get("label"), "map50_95": pt.get("map50_95"),
                      "std": pt.get("std"), "n_seeds": pt.get("n_seeds", 1),
                      "train_images": pt.get("train_images"),
                      "guard": pt.get("guard"), "anchor": pt.get("anchor")})
    board.sort(key=lambda r: -(r.get("map50_95") or 0))
    out["leaderboard"] = board
    out["fair_comparison"] = fig.get("s3_fair_comparison")
    out["merge_funnel"] = fig.get("merge_funnel_2026_08_23")
    out["m1_sealed"] = fig.get("m1_sealed_2026_08_23")
    out["pool"] = {k: pool.get(k) for k in
                   ("generated_at", "datasets", "images", "labeled",
                    "distinct_classes", "quality_histogram_dino", "license_mix",
                    "quarantined")} if pool else None

    # per-run artifacts the campaign wrote (s3_*.json / m1_*.json)
    # v3.25.0: run_m1_merged_seeds.sh now also writes a job-scoped copy
    # (m1_<tier>_seed<N>_<jobid>.json) so a job killed at its walltime still
    # leaves an artifact behind. It matches the same glob and carries the same
    # content, so counting it here would report every M1 run twice.
    _job_scoped_copy = re.compile(r"_seed\d+_\w+\.json$")
    runs = []
    for pat in ("s3_*.json", "m1_*_seed*.json"):
        for f in sorted(fw.glob(pat)):
            if _job_scoped_copy.search(f.name):
                continue
            try:
                j = json.loads(f.read_text())
            except Exception:
                continue
            runs.append({"file": f.name, "model": j.get("model") or j.get("tier"),
                         "seed": j.get("seed"), "tier_added": j.get("tier_added"),
                         "train_images": j.get("train_images"),
                         "metric": j.get("best_map50_95"),
                         "epochs": j.get("epochs_ran"), "job": j.get("job"),
                         "ok": j.get("ok")})
    out["runs"] = runs
    out["n_runs"] = len(runs)
    return JSONResponse(out)


@app.get("/api/domain/rounds")
def api_domain_rounds(domain: str = "weed"):
    """v3.0.186 (P4): the per-domain compounding-loop rounds — each round's
    collect/filter/label/train/eval step provenance + eval metrics. Any signed-in
    user can read. `steps_order` is the canonical step sequence for the UI."""
    from . import db as _dbr
    dom = _norm_domain(domain)
    rounds = _dbr.get_rounds(dom)
    for r in rounds:
        r.pop("_id", None)  # internal key; round_num is the public id
    return JSONResponse({"ok": True, "domain": dom, "rounds": rounds,
                         "steps_order": _dbr.ROUND_STEPS})


@app.get("/api/domain/activity")
def api_domain_activity(domain: str = "weed", limit: int = 30):
    """v3.0.192 (P5 observability): recent agent runs for a project, read straight
    from the action log (results/framework/cluster_actions.jsonl) — no cluster SSH.
    Each entry: when, action, which pipeline step, submitted-ok, job id, message."""
    dom = _norm_domain(domain)
    limit = max(1, min(int(limit), 100))
    out = []
    try:
        if _ACTIONS_LOG.is_file():
            lines = _ACTIONS_LOG.read_text(errors="replace").splitlines()[-2000:]
            for ln in reversed(lines):
                if not ln.strip():
                    continue
                try:
                    ev = _json.loads(ln)
                except Exception:
                    continue
                r = ev.get("result") or {}
                edom = _norm_domain(r.get("domain") or (r.get("params") or {}).get("domain") or "weed")
                if edom != dom:
                    continue
                msg = str(r.get("msg") or r.get("stdout") or r.get("stderr") or "")
                mm = re.search(r"Submitted batch job (\d+)", msg)
                out.append({
                    "ts": ev.get("ts_h"), "action": ev.get("action"),
                    "step": _ROUND_STEP_FOR_ACTION.get(ev.get("action")),
                    "ok": bool(r.get("ok")),
                    "job_id": r.get("job_id") or (mm.group(1) if mm else None),
                    "msg": msg[:200],
                })
                if len(out) >= limit:
                    break
    except Exception as e:
        return JSONResponse({"ok": False, "domain": dom, "error": str(e), "activity": []})
    return JSONResponse({"ok": True, "domain": dom, "activity": out})


@app.get("/api/job/status")
def api_job_status(request: Request, jobid: str):
    """v3.0.192 (P5 observability): resolve ONE cluster job's real status + elapsed
    (SU proxy) via sacct — ON-DEMAND only (user clicks), so no polling SSH churn."""
    _ = _actor_from_request(request)
    if not re.match(r"^\d+$", jobid):
        raise HTTPException(400, "jobid must be numeric")
    state = _sacct_state(jobid) or "UNKNOWN"
    elapsed = ""
    alloc = ""
    try:
        r = _slurm(["sacct", "-j", jobid, "--format=Elapsed,AllocTRES%60",
                    "--noheader", "-P"], timeout=12)
        if r.get("ok"):
            for ln in (r.get("stdout") or "").splitlines():
                parts = ln.strip().split("|")
                if parts and parts[0].strip():
                    elapsed = parts[0].strip()
                    alloc = parts[1].strip() if len(parts) > 1 else ""
                    break
    except Exception:
        pass
    return JSONResponse({"ok": True, "jobid": jobid, "state": state,
                         "elapsed": elapsed, "alloc": alloc})


@app.post("/api/domain/round/start")
def api_domain_round_start(request: Request, payload: dict = Body(default={})):
    """Open the next round for a project (owner/admin)."""
    actor = _actor_from_request(request)
    body = payload if isinstance(payload, dict) else {}
    dom = _norm_domain(body.get("domain") or "weed")
    from . import db as _dbr
    if not _can_manage_agent(actor, _dbr.get_domain(dom) or {"_id": dom}):
        raise HTTPException(403, "only the project owner or an admin can start a round")
    doc = _dbr.start_round(dom, actor=actor)
    if doc is None:
        raise HTTPException(503, "could not open round (Mongo down)")
    doc.pop("_id", None)
    return JSONResponse({"ok": True, "domain": dom, "round": doc})


@app.post("/api/domain/round/step")
def api_domain_round_step(request: Request, payload: dict = Body(default={})):
    """Record a step's provenance on the current round (owner/admin). Used to log
    the human-label step, or let orchestration mark a step done + attach metrics."""
    actor = _actor_from_request(request)
    body = payload if isinstance(payload, dict) else {}
    dom = _norm_domain(body.get("domain") or "weed")
    from . import db as _dbr
    if not _can_manage_agent(actor, _dbr.get_domain(dom) or {"_id": dom}):
        raise HTTPException(403, "only the project owner or an admin can record a round step")
    step = str(body.get("step") or "").strip().lower()
    if step not in _dbr.ROUND_STEPS:
        raise HTTPException(400, f"step must be one of {_dbr.ROUND_STEPS}")
    status = str(body.get("status") or "done").strip().lower()
    metrics = body.get("metrics") if isinstance(body.get("metrics"), dict) else None
    doc = _dbr.record_round_step(dom, step, status, detail=body.get("detail"),
                                 job=body.get("job"), actor=actor, metrics=metrics)
    if doc is None:
        raise HTTPException(503, "could not record step (Mongo down)")
    doc.pop("_id", None)
    return JSONResponse({"ok": True, "domain": dom, "round": doc})


@app.get("/api/domain/push_cap")
def api_get_push_cap(domain: str = "weed"):
    return JSONResponse({"ok": True, "domain": _norm_domain(domain),
                         "cap": _get_push_cap(domain),
                         "default": _DEFAULT_PUSH_CAP, "max": _MAX_PUSH_CAP})


@app.post("/api/domain/push_cap")
async def api_set_push_cap_ep(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    domain = str((body.get("domain") if isinstance(body, dict) else "") or "weed")
    try:
        cap = int(body.get("cap"))
    except (TypeError, ValueError):
        raise HTTPException(400, "cap must be an integer")
    newcap = _set_push_cap(domain, cap)
    try:
        from . import db as _dbu
        _dbu.upsert_user(_actor_from_request(request), auth_provider="basic")
    except Exception:
        pass
    log.info(f"[push_cap] {_norm_domain(domain)} -> {newcap} by {_actor_from_request(request)}")
    return JSONResponse({"ok": True, "domain": _norm_domain(domain), "cap": newcap,
                         "max": _MAX_PUSH_CAP})


# ===========================================================================
# v3.0.129 (Z2) — users + upload attribution. Prof Zhang: students log in with
# their own account; track who uploaded what. Users live in Mongo COLL_USERS;
# uploads already carry uploaded_by. This page joins the two.
# ===========================================================================
@app.get("/api/users")
def api_users():
    """List users + how many datasets / images each has uploaded."""
    try:
        from . import db as _dbu
        _dbu.ensure_default_admin()
        users = _dbu.list_users()
    except Exception:
        users = []
    # aggregate manual uploads by uploader
    agg: dict = {}
    for slug, info in _read_manual_uploads().items():
        who = info.get("uploaded_by") or "admin"
        a = agg.setdefault(who, {"datasets": 0, "images": 0, "slugs": []})
        a["datasets"] += 1
        a["images"] += int(info.get("local_images", 0) or 0)
        a["slugs"].append(slug)
    seeds = _admin_emails()
    creq = _read_cluster_requests()
    rows = []
    seen = set()
    for u in users:
        uid = u.get("_id")
        seen.add(uid)
        a = agg.get(uid, {"datasets": 0, "images": 0})
        eff_admin = (u.get("role") == "admin") or (str(uid).lower() in seeds)
        rows.append({
            "user_id": uid, "name": u.get("name") or uid,
            "email": u.get("email") or "", "role": "admin" if eff_admin else "member",
            "auth_provider": u.get("auth_provider") or "basic",
            "created_at": _iso(u.get("created_at")), "last_seen": _iso(u.get("last_seen")),
            "uploads": a["datasets"], "images": a["images"],
            "can_use_cluster": bool(eff_admin or u.get("can_use_cluster")),
            "is_seed_admin": str(uid).lower() in seeds,
            "requested_cluster": uid in creq,
        })
    # uploaders that aren't in the users table yet (e.g. Mongo was down on upload)
    for who, a in agg.items():
        if who not in seen:
            eff_admin = str(who).lower() in seeds
            rows.append({"user_id": who, "name": who, "email": "",
                         "role": "admin" if eff_admin else "member",
                         "auth_provider": "unknown", "created_at": "", "last_seen": "",
                         "uploads": a["datasets"], "images": a["images"],
                         "can_use_cluster": eff_admin, "is_seed_admin": eff_admin,
                         "requested_cluster": who in creq})
    # requesters not otherwise present (so admins can always act on a request)
    for who in creq:
        if who not in seen and who not in agg:
            rows.append({"user_id": who, "name": who, "email": "", "role": "member",
                         "auth_provider": "unknown", "created_at": "", "last_seen": "",
                         "uploads": 0, "images": 0, "can_use_cluster": False,
                         "is_seed_admin": False, "requested_cluster": True})
    rows.sort(key=lambda r: (-(1 if r.get("requested_cluster") else 0),
                             -(r["uploads"]), r["user_id"]))
    return JSONResponse({"ok": True, "n": len(rows), "users": rows,
                         "mongo": (len(users) > 0)})


@app.post("/api/users/role")
async def api_set_user_role(request: Request):
    """Admin-only: promote/demote a user (admin|member)."""
    if not _is_admin(_actor_from_request(request)):
        raise HTTPException(403, "Administrators only.")
    try:
        body = await request.json()
    except Exception:
        body = {}
    uid = str((body.get("user_id") if isinstance(body, dict) else "") or "").strip()
    role = str(body.get("role") or "")
    if not uid:
        raise HTTPException(400, "user_id required")
    if role not in ("admin", "member"):
        raise HTTPException(400, "role must be admin or member")
    from . import db as _dbu
    ok = _dbu.set_user_role(uid, role, actor=_actor_from_request(request))
    if not ok:
        raise HTTPException(503, "database unavailable")
    return JSONResponse({"ok": True, "user_id": uid, "role": role})


@app.get("/api/keys")
def api_list_keys(request: Request):
    """Admin: list API keys (labels + metadata, never the secret)."""
    if not _is_admin(_actor_from_request(request)):
        raise HTTPException(403, "Administrators only.")
    out = []
    for h, rec in _read_api_keys().items():
        out.append({"label": rec.get("label"), "created": rec.get("created"),
                    "owner": rec.get("owner"), "hash_prefix": h[:10]})
    out.sort(key=lambda r: r.get("created") or "", reverse=True)
    return JSONResponse({"ok": True, "keys": out})


@app.post("/api/keys")
async def api_create_key(request: Request):
    """Admin: generate a new API key. The plaintext is returned ONCE."""
    if not _is_admin(_actor_from_request(request)):
        raise HTTPException(403, "Administrators only.")
    try:
        body = await request.json()
    except Exception:
        body = {}
    label = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(body.get("label") or "").strip())[:40]
    if not label:
        raise HTTPException(400, "label required")
    secret = "ak_" + _secrets.token_urlsafe(30)
    h = hashlib.sha256(secret.encode()).hexdigest()
    keys = _read_api_keys()
    keys[h] = {"label": label, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "owner": _actor_from_request(request)}
    _write_api_keys(keys)
    log.info(f"[apikey] created '{label}' by {_actor_from_request(request)}")
    # returned once — not retrievable later
    return JSONResponse({"ok": True, "label": label, "api_key": secret,
                         "note": "Save this now — it is shown only once."})


@app.post("/api/keys/revoke")
async def api_revoke_key(request: Request):
    if not _is_admin(_actor_from_request(request)):
        raise HTTPException(403, "Administrators only.")
    try:
        body = await request.json()
    except Exception:
        body = {}
    label = str(body.get("label") or "")
    keys = _read_api_keys()
    removed = [h for h, r in keys.items() if r.get("label") == label]
    for h in removed:
        keys.pop(h, None)
    if removed:
        _write_api_keys(keys)
    return JSONResponse({"ok": True, "revoked": len(removed), "label": label})


@app.post("/api/users/cluster_access")
async def api_set_user_cluster_access(request: Request):
    """Admin-only: grant/revoke a member's permission to launch cluster GPU jobs."""
    if not _is_admin(_actor_from_request(request)):
        raise HTTPException(403, "Administrators only.")
    try:
        body = await request.json()
    except Exception:
        body = {}
    uid = str((body.get("user_id") if isinstance(body, dict) else "") or "").strip()
    allow = bool(body.get("allow"))
    if not uid:
        raise HTTPException(400, "user_id required")
    from . import db as _dbu
    ok = _dbu.set_user_cluster_access(uid, allow, actor=_actor_from_request(request))
    if not ok:
        raise HTTPException(503, "database unavailable")
    # clear any pending access request once handled
    try:
        reqs = _read_cluster_requests()
        if uid in reqs:
            reqs.pop(uid, None)
            _write_cluster_requests(reqs)
    except Exception:
        pass
    return JSONResponse({"ok": True, "user_id": uid, "can_use_cluster": allow})


def _iso(v):
    try:
        return v.strftime("%Y-%m-%d %H:%M") if hasattr(v, "strftime") else (str(v)[:16] if v else "")
    except Exception:
        return ""


@app.get("/api/audit")
def api_audit(request: Request, limit: int = 100, actor: str = ""):
    """v3.0.159 — admin-only activity log: who did what, when. Reads the Mongo
    audit_trail that's been recorded all along (create/delete project, add/remove
    agent, role + cluster-access changes, dataset upsert/purge)."""
    if not _is_admin(_actor_from_request(request)):
        raise HTTPException(403, "admin only")
    try:
        from . import db as _dbu
        events = _dbu.list_audit(limit=limit, actor=actor)
    except Exception:
        events = []
    return JSONResponse({"ok": True, "count": len(events), "events": events})


@app.get("/users", response_class=HTMLResponse)
def users_page():
    """v3.0.129 — admin view of users + per-user upload attribution (English)."""
    html = '''<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Users</title><style>
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;background:#f5f7fa;color:#1a1a1d}
 .top{background:#0b1220;padding:10px 16px}
 .top a{display:inline-block;text-decoration:none;background:#1e293b;color:#93c5fd;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px}
 .hero{background:linear-gradient(135deg,#0f172a,#1e293b);color:#fff;padding:1.3rem 2rem}
 .hero h1{margin:0 0 .3rem}.hero .sub{opacity:.85;font-size:13px}
 .wrap{padding:1.2rem 2rem;max-width:1000px;margin:0 auto}
 .note{background:#fff;border:1px solid #e3e7ef;border-radius:10px;padding:.7rem 1rem;font-size:13px;color:#475569;margin-bottom:14px}
 .tblwrap{overflow-x:auto;border-radius:10px}
 table{width:100%;min-width:640px;border-collapse:collapse;background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,.06)}
 th,td{padding:.6rem .8rem;text-align:left;font-size:13px;border-bottom:1px solid #f0f2f5}
 th{background:#0f172a;color:#fff;font-size:12px}
 .role{font-size:11px;font-weight:700;padding:2px 8px;border-radius:20px}
 .role.admin{background:#fee2e2;color:#991b1b}.role.member{background:#e0f2fe;color:#075985}
 .pill{font-size:11px;font-weight:700;padding:2px 8px;border-radius:20px}
 .pill.yes{background:#dcfce7;color:#166534}.pill.no{background:#f1f5f9;color:#64748b}
 .num{font-family:ui-monospace,monospace;text-align:right}
 .act{border:1px solid #cbd5e1;background:#fff;border-radius:7px;padding:4px 9px;font-size:12px;cursor:pointer;margin:2px 2px 0 0}
 .act.warn{border-color:#fecaca;color:#dc2626}
</style></head><body>
<div class="top"><a href="/">&larr; Projects</a></div>
<div class="hero"><h1>&#128100; Users &amp; access</h1><div class="sub">Everyone who has signed in or uploaded data. Per-user attribution + role-based access (admins can grant cluster use).</div></div>
<div class="wrap">
 <div class="note" id="note">loading…</div>
 <div class="tblwrap"><table id="tbl"><thead><tr><th>User</th><th>Email</th><th>Role</th><th>Cluster</th><th>Uploads</th><th>Images</th><th>Last seen</th><th id="acth" style="display:none">Manage</th></tr></thead><tbody></tbody></table></div>
 <div id="keys-card" style="display:none;background:#fff;border:1px solid #e3e7ef;border-radius:12px;padding:16px;margin-top:16px">
   <h3 style="margin:0 0 2px;font-size:15px">&#128273; API keys (our own &mdash; for scripts &amp; robots)</h3>
   <div style="color:#64748b;font-size:12px;margin-bottom:10px">Other machines authenticate by sending <code>X-API-Key: ak_...</code> &mdash; no Google/paid key needed. Member-level (upload/read); does not grant cluster GPU.</div>
   <input id="kl" placeholder="key label (e.g. humanoid-laptop)" style="padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px">
   <button onclick="createKey()" style="border:0;cursor:pointer;background:#0e7c66;color:#fff;font-weight:600;font-size:13px;padding:8px 14px;border-radius:8px">Generate key</button>
   <div id="knew" style="font-size:12px;margin-top:8px"></div>
   <div id="klist" style="font-size:13px;margin-top:10px"></div>
 </div>
 <div id="audit-card" style="display:none;background:#fff;border:1px solid #e3e7ef;border-radius:12px;padding:16px;margin-top:16px">
   <h3 style="margin:0 0 2px;font-size:15px">&#128220; Activity log (who did what)</h3>
   <div style="color:#64748b;font-size:12px;margin-bottom:10px">Every key action is recorded with the user who did it &mdash; create/delete project, add/remove agent, role &amp; cluster-access changes, dataset upload/delete. Newest first. <button onclick="loadAudit()" style="border:1px solid #cbd5e1;background:#fff;border-radius:7px;padding:3px 9px;font-size:12px;cursor:pointer">&#8635; refresh</button></div>
   <div class="tblwrap"><table id="audit"><thead><tr><th>When (UTC)</th><th>Who</th><th>Action</th><th>Target</th><th>Details</th></tr></thead><tbody></tbody></table></div>
 </div>
</div>
<script>
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
var ME={is_admin:false};
async function load(){
 var note=document.getElementById('note');
 try{ME=await (await fetch('/api/me',{credentials:'include'})).json();}catch(e){}
 let d;
 try{const r=await fetch('/api/users',{credentials:'include'});if(!r.ok){note.textContent='HTTP '+r.status;return;}d=await r.json();}
 catch(e){note.textContent='could not load: '+esc(e);return;}
 if(!d.ok){note.textContent=esc(d.error||'error');return;}
 var adminNote=ME.is_admin?' · you are an <b>admin</b> — you can change roles &amp; cluster access':' · you are a <b>member</b>';
 note.innerHTML='<b>'+d.n+'</b> user(s)'+adminNote+(d.mongo?'':' · <span style="color:#d97706">Mongo offline</span>');
 if(ME.is_admin){document.getElementById('acth').style.display='';document.getElementById('keys-card').style.display='block';loadKeys();document.getElementById('audit-card').style.display='block';loadAudit();}
 var tb=document.querySelector('#tbl tbody');tb.innerHTML='';
 if(!d.users.length){tb.innerHTML='<tr><td colspan="8" style="text-align:center;color:#94a3b8;padding:1.4rem">No users yet.</td></tr>';return;}
 d.users.forEach(function(u){
  var tr=document.createElement('tr');
  var cluster=u.can_use_cluster?'<span class="pill yes">allowed</span>':(u.requested_cluster?'<span class="pill" style="background:#fef3c7;color:#92400e">\\u23f3 requested</span>':'<span class="pill no">no</span>');
  var html='<td><b>'+esc(u.name)+'</b><br><span style="color:#94a3b8;font-size:11px">'+esc(u.user_id)+'</span></td>'
   +'<td>'+esc(u.email||'\\u2014')+'</td>'
   +'<td><span class="role '+(u.role==='admin'?'admin':'member')+'">'+esc(u.role)+'</span></td>'
   +'<td>'+cluster+'</td>'
   +'<td class="num">'+u.uploads+'</td><td class="num">'+(u.images||0).toLocaleString()+'</td>'
   +'<td>'+esc(u.last_seen||'\\u2014')+'</td>';
  if(ME.is_admin){
   var btns='';
   if(u.is_seed_admin){btns='<span style="color:#94a3b8;font-size:11px">seed admin</span>';}
   else{
    if(u.role==='admin') btns+='<button class="act" onclick="setRole(\\''+esc(u.user_id)+'\\',\\'member\\')">Make member</button>';
    else btns+='<button class="act" onclick="setRole(\\''+esc(u.user_id)+'\\',\\'admin\\')">Make admin</button>';
    if(u.can_use_cluster) btns+='<button class="act warn" onclick="setCluster(\\''+esc(u.user_id)+'\\',false)">Revoke cluster</button>';
    else btns+='<button class="act" onclick="setCluster(\\''+esc(u.user_id)+'\\',true)">Grant cluster</button>';
   }
   html+='<td>'+btns+'</td>';
  }
  tr.innerHTML=html;
  tb.appendChild(tr);
 });
}
async function setRole(uid,role){
 if(!confirm('Set '+uid+' role to '+role+'?'))return;
 try{var d=await (await fetch('/api/users/role',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({user_id:uid,role:role})})).json();
  if(d&&d.ok){load();}else{alert((d&&(d.detail||d.msg))||'failed');}}catch(e){alert(''+e);}
}
async function setCluster(uid,allow){
 if(!confirm((allow?'Grant':'Revoke')+' cluster (GPU) access for '+uid+'?'))return;
 try{var d=await (await fetch('/api/users/cluster_access',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({user_id:uid,allow:allow})})).json();
  if(d&&d.ok){load();}else{alert((d&&(d.detail||d.msg))||'failed');}}catch(e){alert(''+e);}
}
async function loadAudit(){
 var tb=document.querySelector('#audit tbody');if(!tb)return;
 tb.innerHTML='<tr><td colspan="5" style="color:#94a3b8;padding:.8rem">loading\\u2026</td></tr>';
 try{var d=await (await fetch('/api/audit?limit=200',{credentials:'include'})).json();
  if(!d||!d.ok){tb.innerHTML='<tr><td colspan="5" style="color:#dc2626;padding:.8rem">'+esc((d&&d.detail)||'error')+'</td></tr>';return;}
  if(!d.events.length){tb.innerHTML='<tr><td colspan="5" style="text-align:center;color:#94a3b8;padding:1.2rem">No activity recorded yet.</td></tr>';return;}
  tb.innerHTML=d.events.map(function(e){
    var tgt=e.target?((e.target.kind||'')+' '+(e.target.id||'')):'';
    var det=e.after?JSON.stringify(e.after):(e.reason||'');
    return '<tr><td style="white-space:nowrap;font-family:ui-monospace,monospace;font-size:12px">'+esc((e.ts||'').replace('T',' ').slice(0,19))+'</td>'
      +'<td>'+esc(e.actor||'')+'</td>'
      +'<td><span class="pill" style="background:#eef2ff;color:#1d4ed8">'+esc(e.event||'')+'</span></td>'
      +'<td>'+esc(tgt)+'</td>'
      +'<td style="color:#64748b;font-size:12px;max-width:280px;overflow:hidden;text-overflow:ellipsis">'+esc(det)+'</td></tr>';
  }).join('');
 }catch(e){tb.innerHTML='<tr><td colspan="5" style="color:#dc2626;padding:.8rem">'+esc(e)+'</td></tr>';}
}
async function loadKeys(){
 try{var d=await (await fetch('/api/keys',{credentials:'include'})).json();var el=document.getElementById('klist');
  if(!d||!d.ok){el.textContent='';return;}
  if(!d.keys.length){el.innerHTML='<span style="color:#94a3b8">no keys yet</span>';return;}
  el.innerHTML=d.keys.map(function(k){return '<div style="display:flex;justify-content:space-between;padding:6px 0;border-top:1px solid #eef1f6"><span><b>'+esc(k.label)+'</b> <span style="color:#94a3b8">'+esc(k.created||'')+' \\u00b7 '+esc(k.hash_prefix)+'\\u2026</span></span><button onclick="revokeKey(\\''+esc(k.label)+'\\')" style="border:1px solid #fecaca;background:#fff;color:#dc2626;font-size:12px;padding:4px 9px;border-radius:7px;cursor:pointer">Revoke</button></div>';}).join('');
 }catch(e){}
}
async function createKey(){
 var lbl=(document.getElementById('kl').value||'').trim(),nw=document.getElementById('knew');
 if(!lbl){nw.textContent='enter a label';return;}nw.textContent='\\u23f3';
 try{var d=await (await fetch('/api/keys',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({label:lbl})})).json();
  if(d&&d.ok){nw.innerHTML='\\u2705 <b>Save now (shown once):</b> <code style="background:#f1f5f9;padding:2px 6px;border-radius:4px">'+esc(d.api_key)+'</code>';document.getElementById('kl').value='';loadKeys();}
  else{nw.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}}catch(e){nw.textContent='\\u274c '+e;}
}
async function revokeKey(label){
 if(!confirm('Revoke API key "'+label+'"? Machines using it will stop working.'))return;
 try{await fetch('/api/keys/revoke',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({label:label})});loadKeys();}catch(e){}
}
load();
</script></body></html>'''
    return HTMLResponse(html)


# ---- v3.0.130 (Z3) — login / Google OAuth routes (all auth-exempt) ----
@app.get("/login", response_class=HTMLResponse)
def login_page():
    if _GOOGLE_ENABLED:
        # official multi-colour Google "G" so the button reads as genuine SSO
        _g_logo = ('<svg viewBox="0 0 48 48" width="19" height="19" aria-hidden="true">'
                   '<path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 '
                   '14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/>'
                   '<path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 '
                   '5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/>'
                   '<path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 '
                   '16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/>'
                   '<path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 '
                   '2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/></svg>')
        body = (f'<a class="gbtn" href="/auth/google/start">{_g_logo}'
                '<span>Sign in with Google</span></a>'
                '<p class="muted">Use your institutional Google account. Your uploads and '
                'labeling actions are recorded under your name.</p>')
    else:
        body = ('<p class="muted">Google sign-in is not configured on this server yet. '
                'Use the shared access credentials in the browser prompt, or ask the '
                'administrator to enable Google login.</p>'
                '<details style="margin-top:14px;text-align:left">'
                '<summary style="cursor:pointer;color:#2563eb;font-weight:600">Enable Google login (administrator)</summary>'
                '<ol style="color:#475569;font-size:13px;line-height:1.7;margin-top:8px">'
                '<li>Google Cloud Console &rarr; APIs &amp; Services &rarr; Credentials &rarr; '
                'Create <b>OAuth client ID</b> (type: Web application).</li>'
                '<li>Add an Authorized redirect URI: '
                '<code>&lt;dashboard URL&gt;/auth/google/callback</code>.</li>'
                '<li>In <code>deploy/run_dashboard_labserver.sh</code> set '
                '<code>GOOGLE_CLIENT_ID</code>, <code>GOOGLE_CLIENT_SECRET</code>, and '
                '<code>OAUTH_REDIRECT_BASE</code> (the dashboard&rsquo;s public URL), then restart.</li>'
                '</ol></details>')
    html = f'''<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sign in — Greater Robotics Lab</title><style>
 *{{box-sizing:border-box}}
 :root{{--brand:#10b981;--ink:#e6edf8;--mut:#94a3b8;--line:rgba(255,255,255,.12)}}
 html,body{{height:100%}}
 body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:0;
   min-height:100dvh;display:flex;align-items:center;justify-content:center;padding:22px;
   color:var(--ink);background:#070b14;overflow:hidden;position:relative}}
 /* depth: slow-drifting brand glows behind the card */
 .glow{{position:fixed;border-radius:50%;filter:blur(90px);opacity:.5;pointer-events:none;z-index:0}}
 .g1{{width:520px;height:520px;background:rgba(16,185,129,.40);top:-160px;left:-120px;animation:d1 18s ease-in-out infinite alternate}}
 .g2{{width:460px;height:460px;background:rgba(37,99,235,.34);bottom:-170px;right:-110px;animation:d2 21s ease-in-out infinite alternate}}
 .g3{{width:320px;height:320px;background:rgba(56,189,248,.20);top:38%;right:22%;animation:d1 26s ease-in-out infinite alternate-reverse}}
 @keyframes d1{{to{{transform:translate3d(70px,50px,0) scale(1.12)}}}}
 @keyframes d2{{to{{transform:translate3d(-60px,-45px,0) scale(1.08)}}}}
 .card{{position:relative;z-index:1;width:100%;max-width:400px;padding:34px 30px 28px;text-align:center;
   background:linear-gradient(180deg,rgba(255,255,255,.07),rgba(255,255,255,.03));
   border:1px solid var(--line);border-radius:22px;
   box-shadow:0 30px 80px -20px rgba(0,0,0,.8),inset 0 1px 0 rgba(255,255,255,.10);
   -webkit-backdrop-filter:blur(18px) saturate(1.1);backdrop-filter:blur(18px) saturate(1.1);
   animation:rise .5s cubic-bezier(.2,.8,.2,1) both}}
 @keyframes rise{{from{{opacity:0;transform:translateY(14px)}}}}
 .mark{{width:56px;height:56px;margin:0 auto 16px;border-radius:16px;display:flex;align-items:center;
   justify-content:center;font-size:27px;
   background:linear-gradient(145deg,rgba(16,185,129,.30),rgba(37,99,235,.26));
   border:1px solid rgba(16,185,129,.42);box-shadow:0 8px 26px -8px rgba(16,185,129,.6)}}
 .lab{{font-size:11px;letter-spacing:2.6px;text-transform:uppercase;color:#6ee7b7;font-weight:700;margin-bottom:8px}}
 h1{{margin:0 0 6px;font-size:22px;font-weight:800;letter-spacing:-.02em;color:#fff}}
 .sub{{color:var(--mut);font-size:13.5px;line-height:1.55;margin:0 0 24px}}
 .gbtn{{display:flex;align-items:center;justify-content:center;gap:10px;width:100%;
   text-decoration:none;background:#fff;color:#3c4043;border:1px solid #dadce0;
   font-weight:600;font-size:14.5px;height:48px;border-radius:12px;
   box-shadow:0 6px 18px -6px rgba(0,0,0,.55);transition:transform .12s,box-shadow .12s,background .12s}}
 .gbtn:hover{{background:#f6f8fc;transform:translateY(-1px);box-shadow:0 12px 26px -10px rgba(0,0,0,.65)}}
 .gbtn:active{{transform:translateY(0)}}
 .gbtn svg{{flex:0 0 19px}}
 .muted{{color:var(--mut);font-size:12.5px;line-height:1.65;margin:16px 0 0}}
 .feat{{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin:22px 0 0;padding-top:18px;
   border-top:1px solid var(--line)}}
 .feat span{{display:inline-flex;align-items:center;gap:6px;font-size:11.5px;color:#b6c4da;
   background:rgba(255,255,255,.06);border:1px solid var(--line);border-radius:999px;
   padding:6px 12px;white-space:nowrap}}
 .feat svg{{width:14px;height:14px;flex:0 0 14px;color:#6ee7b7}}
 code{{background:rgba(255,255,255,.10);padding:1px 5px;border-radius:4px;font-size:12px;color:#dbe6f5}}
 details{{color:var(--mut)}} summary{{color:#7dd3fc}}
 a{{color:#93c5fd}}
 @media(max-width:420px){{.card{{padding:26px 20px 22px}} h1{{font-size:19.5px}} .glow{{filter:blur(70px)}}}}
</style></head><body>
 <div class="glow g1"></div><div class="glow g2"></div><div class="glow g3"></div>
 <main class="card">
   <!-- original mark: a hexagonal "chip" frame around a leaf on a node link —
        robotics (chip + nodes) meeting the lab's field science (leaf). -->
   <div class="mark">
     <svg viewBox="0 0 64 64" width="34" height="34" fill="none" aria-label="Greater Robotics Lab">
       <defs><linearGradient id="lgm" x1="6" y1="6" x2="58" y2="58" gradientUnits="userSpaceOnUse">
         <stop stop-color="#6ee7b7"/><stop offset=".55" stop-color="#34d399"/><stop offset="1" stop-color="#38bdf8"/>
       </linearGradient></defs>
       <polygon points="32,4.5 55.4,18 55.4,45 32,58.5 8.6,45 8.6,18"
         stroke="url(#lgm)" stroke-width="3" stroke-linejoin="round" opacity=".95"/>
       <path d="M22.5 44.5c-.6-12.4 6.6-19.9 20-21.6 1 12.7-6.2 20.3-20 21.6z"
         fill="url(#lgm)" fill-opacity=".22" stroke="url(#lgm)" stroke-width="2.5" stroke-linejoin="round"/>
       <path d="M22.5 44.5 42.5 22.9" stroke="url(#lgm)" stroke-width="2.5" stroke-linecap="round"/>
       <circle cx="22.5" cy="44.5" r="3.1" fill="url(#lgm)"/>
       <circle cx="42.5" cy="22.9" r="3.1" fill="url(#lgm)"/>
     </svg>
   </div>
   <div class="lab">Greater Robotics Lab</div>
   <h1>AgentAI Dataset Platform</h1>
   <p class="sub">Collect, analyse and label research data &mdash; with AI agents that
     explain their work.</p>
   {body}
   <div class="feat">
     <span><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
       stroke-linecap="round" stroke-linejoin="round"><path d="M21 14.5a3 3 0 0 1-3 3H8.5L4 20.5V6a3 3 0 0 1 3-3h11a3 3 0 0 1 3 3z"/>
       <path d="M8.8 13.4v-2.6M12.5 13.4V8.6M16.2 13.4V6.9"/></svg>Ask your data</span>
     <span><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
       stroke-linecap="round" stroke-linejoin="round"><rect x="7.5" y="7.5" width="9" height="9" rx="2.2"/>
       <path d="M10.2 3.4v4.1M13.8 3.4v4.1M10.2 16.5v4.1M13.8 16.5v4.1M3.4 10.2h4.1M3.4 13.8h4.1M16.5 10.2h4.1M16.5 13.8h4.1"/></svg>Bring your own AI</span>
     <span><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
       stroke-linecap="round" stroke-linejoin="round"><circle cx="9.8" cy="14.2" r="6.2"/>
       <circle cx="9.8" cy="14.2" r="2.3" fill="currentColor" stroke="none"/>
       <path d="M15.4 8.6h5v5M20.4 8.6 14.6 14.4"/></svg>Record &amp; share</span>
   </div>
 </main>
</body></html>'''
    return HTMLResponse(html, headers={"Cache-Control": "no-store, max-age=0"})


@app.get("/auth/google/start")
def google_start():
    if not _GOOGLE_ENABLED:
        return RedirectResponse(url="/login", status_code=302)
    import urllib.parse as _up
    state = _secrets.token_urlsafe(24)
    params = {
        "client_id": _GOOGLE_CLIENT_ID,
        "redirect_uri": _OAUTH_REDIRECT_BASE + "/auth/google/callback",
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "access_type": "online",
        "prompt": "select_account",
    }
    url = "https://accounts.google.com/o/oauth2/v2/auth?" + _up.urlencode(params)
    resp = RedirectResponse(url=url, status_code=302)
    resp.set_cookie("oauth_state", state, max_age=600, httponly=True, samesite="lax")
    return resp


@app.get("/auth/google/callback")
def google_callback(request: Request, code: str = "", state: str = ""):
    if not _GOOGLE_ENABLED:
        return RedirectResponse(url="/login", status_code=302)
    saved = None
    try:
        saved = request.cookies.get("oauth_state")
    except Exception:
        saved = None
    if not code or not state or not saved or not _secrets.compare_digest(state, saved):
        return HTMLResponse("<h3>Login failed: invalid state.</h3>"
                            "<a href='/login'>Try again</a>", status_code=400)
    import urllib.request as _ur
    import urllib.parse as _up
    try:
        data = _up.urlencode({
            "code": code,
            "client_id": _GOOGLE_CLIENT_ID,
            "client_secret": _GOOGLE_CLIENT_SECRET,
            "redirect_uri": _OAUTH_REDIRECT_BASE + "/auth/google/callback",
            "grant_type": "authorization_code",
        }).encode()
        with _ur.urlopen(_ur.Request("https://oauth2.googleapis.com/token", data=data),
                         timeout=20) as r:
            tok = json.load(r)
        access = tok.get("access_token")
        if not access:
            raise RuntimeError("no access_token")
        with _ur.urlopen(_ur.Request("https://www.googleapis.com/oauth2/v2/userinfo",
                                     headers={"Authorization": "Bearer " + access}),
                         timeout=20) as r:
            ui = json.load(r)
    except Exception as e:
        return HTMLResponse(f"<h3>Login failed: {type(e).__name__}</h3>"
                            "<a href='/login'>Try again</a>", status_code=502)
    email = (ui.get("email") or "").strip()
    name = (ui.get("name") or email or "user").strip()
    uid = email or ui.get("id") or ("g_" + _secrets.token_hex(6))
    try:
        from . import db as _dbu
        _dbu.upsert_user(uid, email=email, name=name,
                         auth_provider="google", role="member")
    except Exception:
        pass
    payload = {"uid": uid, "email": email, "name": name,
               "exp": time.time() + _SESSION_TTL}
    resp = RedirectResponse(url="/", status_code=302)
    resp.set_cookie(_SESSION_COOKIE, _sign_session(payload),
                    max_age=_SESSION_TTL, httponly=True, samesite="lax")
    resp.delete_cookie("oauth_state")
    log.info(f"[auth] google login: {uid}")
    return resp


@app.get("/logout")
def logout():
    resp = RedirectResponse(url="/login", status_code=302)
    resp.delete_cookie(_SESSION_COOKIE)
    return resp


@app.get("/agent/{domain_id}", response_class=HTMLResponse)
def agent_generic(domain_id: str):
    """v3.0.107: mission control for a created (non-weed) domain agent. Honest:
    a fresh domain has no data and its harvest pipeline isn't wired yet. The
    specific /agent/weed route above takes precedence for the weed agent."""
    if not re.match(r"^[a-z0-9_]{1,40}$", domain_id):
        raise HTTPException(400, "bad agent id")
    from . import db as _db
    d = _db.get_domain(domain_id)
    if not d and domain_id == "weed":
        # v3.0.158: the flagship weed agent now renders like any other project.
        # Seed its domain doc on first view so the generic page has data.
        try:
            _db.create_domain("weed", "Weed Detection", harvest_queries=[],
                              n_subagents=2, task="detection", modality=["image"],
                              model="auto", owner="system",
                              research_field="agriculture / precision weeding")
            d = _db.get_domain("weed")
        except Exception:
            d = None
    if not d:
        raise HTTPException(404, f"no agent '{domain_id}'")
    import html as _h
    nm = _h.escape(str(d.get("display_name") or domain_id))
    st = _h.escape(str(d.get("status") or "created"))
    _icon_rm = (f'<button onclick="removeIconPicture()" style="{_BTN_SMALL}">Remove picture</button>'
                if _project_icon_url(domain_id) else "")
    qs = d.get("harvest_queries") or []
    qline = _h.escape(", ".join(qs)) if qs else "&mdash; none set &mdash;"
    # v3.0.137: generalized agent attributes (default to image/detection/yolo)
    _task = _h.escape(str(d.get("task") or "detection"))
    _mods = d.get("modality") or ["image"]
    _modline = _h.escape(", ".join(str(m) for m in _mods))
    # v3.0.184 (P3): training/eval is vision-only today — reflect that honestly in
    # the UI instead of showing a Train button that will 501 for non-image data.
    _mod0 = str(_mods[0]).strip().lower() if _mods else "image"
    _is_vision = _mod0 in _TRAINABLE_MODALITIES
    _model = _h.escape(str(d.get("model") or "auto"))
    _metric = _h.escape(str(d.get("target_metric") or "mAP50-95"))
    _owner = _h.escape(str(d.get("owner") or ""))
    # v3.0.146: agents are components inside this PROJECT (0..N, freely composed)
    _agents = d.get("agents") or []
    if _agents:
        _arows = "".join(
            ('<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:9px 12px;'
             + ('border-top:1px solid #eef1f6;' if i else '') + 'font-size:13px">'
             + '<span style="font-size:11px;font-weight:700;padding:2px 8px;border-radius:20px;'
               'background:#eef2ff;color:#1d4ed8">' + _h.escape(str(a.get("type", ""))) + '</span>'
             + '<b>' + _h.escape(str(a.get("name") or a.get("type", ""))) + '</b>'
             + '<span style="color:#94a3b8;font-size:12px">' + _h.escape(str((a.get("config") or {}).get("model") or "auto")) + '</span>'
             + '<span style="color:#94a3b8;margin-left:auto">' + _h.escape(str(a.get("status", "idle"))) + '</span>'
             + '<button data-type="' + _h.escape(str(a.get("type", ""))) + '" '
               'style="border:1px solid #c7d2fe;background:#eef2ff;color:#2563eb;font-weight:600;'
               'font-size:12px;padding:4px 11px;border-radius:7px;cursor:pointer" '
               'onclick="runAgent(this.getAttribute(\'data-type\'))">&#9654; Run</button>'
             + '<button class="agdel" data-id="' + _h.escape(str(a.get("id", ""))) + '" '
               'style="display:none;border:1px solid #fecaca;background:#fff;color:#dc2626;font-size:12px;'
               'padding:4px 9px;border-radius:7px;cursor:pointer" '
               'onclick="removeAgent(this.getAttribute(\'data-id\'))">remove</button></div>')
            for i, a in enumerate(_agents))
    else:
        _arows = ('<div style="color:#64748b;font-size:13px;padding:4px 0">No agents yet &mdash; '
                  'this project is a pure dataset workspace. Add an agent when you want automation '
                  '(collect / filter / label / train / &hellip;).</div>')
    if qs:
        _hbtn = ('<button class="btn" id="hbtn" onclick="startHarvest()" '
                 'style="border:0;cursor:pointer">&#9654; Start harvest</button>'
                 '<span id="htoast" style="display:none;margin-left:12px;font-size:13px"></span>')
        _note = ("Harvest is wired (v3.0.108): it uses this domain's seed queries "
                 "+ topic vocabulary and tags every collected dataset with "
                 f"<code>{_h.escape(domain_id)}</code>.")
    else:
        _hbtn = ''
        _note = ("Add seed search queries (re-create the agent with queries) to "
                 "enable harvesting for this domain.")
    page = (f'''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{nm} &mdash; Project</title>
<style>
 *{{box-sizing:border-box}}
 body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:0;background:#f2f4f8;color:#1a1a1d}}
 .top{{background:#fff;border-bottom:1px solid #e3e7ef;padding:14px 22px;display:flex;align-items:center;gap:14px}}
 .top a.bc{{color:#64748b;text-decoration:none;font-size:13px}} .top h1{{font-size:18px;margin:0}}
 .wrap{{max-width:760px;margin:34px auto;padding:0 18px}}
 .card{{background:#fff;border:1px solid #e3e7ef;border-radius:14px;padding:24px}}
 .badge{{display:inline-block;font-size:12px;padding:3px 11px;border-radius:20px;background:#fef9e7;color:#946c00;border:1px solid #f3e1a0}}
 .row{{margin:14px 0;font-size:14px;color:#334}} .row b{{color:#0f172a}}
 .steps{{margin:14px 0 0;padding-left:20px;color:#475569;font-size:13.5px;line-height:1.7}}
 a.btn{{display:inline-block;margin-top:18px;text-decoration:none;background:#2563eb;color:#fff;font-weight:600;font-size:13px;padding:10px 16px;border-radius:9px}}
</style></head><body>
 <div class="top"><a class="bc" href="/">&larr; Projects</a><h1>{_project_icon_html(d, "&#129516;", px=48)} {nm}</h1>
  <a class="bc" href="/supervision/{domain_id}" style="margin-left:auto">Supervision &rarr;</a>{'<a class="bc" href="/inc">INC campaign &rarr;</a>' if domain_id == "weed" else ''}</div>
 <div class="wrap"><div class="card">
   <span class="badge">&#9679; {st}</span>
   <span class="badge" style="background:#eef2ff;color:#1d4ed8;border-color:#bfdbfe">task: {_task}</span>
   <span class="badge" style="background:#ecfdf5;color:#047857;border-color:#a7f3d0">modality: {_modline}</span>
   <span class="badge" style="background:#fdf4ff;color:#a21caf;border-color:#f5d0fe">model: {_model}</span>
   {('<span class="badge" style="background:#f0fdfa;color:#0f766e;border-color:#99f6e4">field: ' + _h.escape(str(d.get("research_field"))) + '</span>') if d.get("research_field") else ''}
   <div id="manage" data-owner="{_owner}" style="display:none;margin-top:12px;padding-top:10px;border-top:1px solid #eef1f6">
     <button onclick="renameAgent()" style="border:1px solid #cbd5e1;background:#fff;color:#334;font-size:12px;padding:6px 11px;border-radius:7px;cursor:pointer">&#9998; Rename</button>
     <button onclick="changeIcon()" style="border:1px solid #cbd5e1;background:#fff;color:#334;font-size:12px;padding:6px 11px;border-radius:7px;cursor:pointer">{_project_icon_html(d, "&#129516;", px=18)} Change icon</button>
     <button onclick="document.getElementById('icFile').click()" style="border:1px solid #cbd5e1;background:#fff;color:#334;font-size:12px;padding:6px 11px;border-radius:7px;cursor:pointer">Icon picture</button>{_icon_rm}
     <input type="file" id="icFile" accept="image/jpeg,image/png,image/webp" style="display:none" onchange="iconPicture(this)">
     <button onclick="editQueries()" style="border:1px solid #cbd5e1;background:#fff;color:#334;font-size:12px;padding:6px 11px;border-radius:7px;cursor:pointer">&#9998; Edit seed queries</button>
     <button onclick="deleteAgent()" style="border:1px solid #fecaca;background:#fff;color:#dc2626;font-size:12px;padding:6px 11px;border-radius:7px;cursor:pointer">&#128465; Delete agent</button>
     <span id="mng-msg" style="font-size:12px;color:#475569;margin-left:6px"></span>
   </div>
   <div class="row" style="margin-top:16px">A <b>project</b> is your research workspace. Upload datasets (any kind) below, and add <b>agents</b> to automate collection, filtering, labeling, or training &mdash; any number, any mix. Target metric: <b>{_metric}</b>.</div>

   <div style="margin-top:20px;font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8">Agents in this project</div>
   <div style="margin-top:10px;border:1px solid #e3e7ef;border-radius:10px;overflow:hidden">{_arows}</div>
   <div id="run-msg" style="margin-top:10px;font-size:13px;display:none;padding:10px 12px;border-radius:8px;background:#f1f5f9"></div>
   <div style="margin-top:8px;font-size:11.5px;color:#94a3b8;line-height:1.5">&#9654; Run fires a real cluster job (needs cluster access). <b>Collector</b> (harvest by this project&rsquo;s queries), <b>Filter</b> (DINOv2 quality-scores this project&rsquo;s datasets), <b>Labeler</b> (pushes this project&rsquo;s datasets to its own Roboflow project for human labeling), <b>Trainer</b> (trains on your uploaded dataset), and <b>Evaluator</b> (runs model.val on a dataset&rsquo;s val split &mdash; auto-uses this project&rsquo;s latest trained model) all honor this project&rsquo;s domain.</div>
   <div id="agent-add" style="display:none;margin-top:10px;display:none;gap:8px;flex-wrap:wrap;align-items:center">
     <select id="ag-type" style="padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px">
       <option value="collector">Collector (auto-collect datasets)</option>
       <option value="filter">Filter / QC</option>
       <option value="labeler">Labeler</option>
       <option value="trainer">Trainer</option>
       <option value="evaluator">Evaluator</option>
       <option value="custom">Custom</option>
     </select>
     <input id="ag-name" placeholder="name (optional)" style="padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px">
     <select id="ag-model" title="model for this agent (deployed on cluster)" style="padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px">
       <option value="auto">model: auto</option>
     </select>
     <button onclick="addAgent()" style="border:0;cursor:pointer;background:#2563eb;color:#fff;font-weight:600;font-size:13px;padding:9px 14px;border-radius:8px">&#43; Add agent</button>
     <span id="ag-msg" style="font-size:12px;color:#475569"></span>
   </div>
   <div style="margin-top:14px">{_hbtn}</div>
   <div style="margin-top:22px;display:flex;align-items:center;gap:10px;flex-wrap:wrap">
     <span style="font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8">Compounding rounds</span>
     <button id="round-new" onclick="startRound()" style="display:none;border:1px solid #c7d2fe;background:#eef2ff;color:#2563eb;font-weight:600;font-size:12px;padding:5px 11px;border-radius:7px;cursor:pointer">&#43; Start new round</button>
     <button id="round-run" onclick="runFullRound()" style="display:none;border:0;background:#4f46e5;color:#fff;font-weight:600;font-size:12px;padding:5px 11px;border-radius:7px;cursor:pointer">&#9654; Run a round (collect &rarr; &hellip;)</button>
     <span id="round-msg" style="font-size:12px;color:#475569"></span>
   </div>
   <div style="margin-top:8px;font-size:11.5px;color:#94a3b8;line-height:1.5">Each round is one pass of the loop &mdash; collect &rarr; filter &rarr; label &rarr; train &rarr; evaluate &mdash; and its steps are recorded here with who ran them and when. Evaluation metrics feed back to inform the next round&rsquo;s collection.</div>
   <div id="rounds-tl" style="margin-top:10px;font-size:13px;color:#64748b">loading rounds&hellip;</div>
   <div style="margin-top:18px;display:flex;align-items:center;gap:10px">
     <span style="font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8">Recent activity</span>
     <button onclick="loadActivity()" style="border:1px solid #cbd5e1;background:#fff;color:#334;font-size:11px;padding:3px 9px;border-radius:6px;cursor:pointer">&#8635; refresh</button>
   </div>
   <div id="activity" style="margin-top:8px;font-size:12.5px;color:#64748b">&mdash;</div>
   <div style="margin-top:22px;font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8">Upload a dataset</div>
   <div style="margin-top:10px;background:#f8fafc;border:1px dashed #cbd5e1;border-radius:10px;padding:14px">
     <div style="font-size:13px;color:#475569;margin-bottom:10px">Upload a <b>.zip / .tar / .tar.gz / .tgz</b> archive, a <b>folder</b>, <b>multiple files</b>, or a single image &mdash; no need to zip. Images can include YOLO <code>labels/</code> + <code>data.yaml</code>, COCO/VOC annotations, or class subfolders (<code>train/&lt;class&gt;/</code>) for classification. It registers as a dataset and appears under Datasets below.</div>
     <input id="ds-name" type="text" placeholder="Dataset name (e.g. lab-run-2026-06)" style="width:100%;padding:9px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px;margin-bottom:8px">
     <input id="ds-license" type="text" list="license-list" placeholder="License (optional, e.g. CC-BY-4.0, MIT, internal) — for provenance" style="width:100%;padding:9px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px;margin-bottom:8px">
     <datalist id="license-list"><option value="CC-BY-4.0"><option value="CC-BY-SA-4.0"><option value="CC0-1.0"><option value="MIT"><option value="Apache-2.0"><option value="internal / proprietary"><option value="unknown"></datalist>
     <div style="display:flex;gap:6px;margin-bottom:8px">
       <textarea id="ds-goal" rows="2" placeholder="Goal / purpose (optional but recommended): what should this dataset be used for? e.g. 'detect 3 weed species in cotton fields for a laser weeder'" style="flex:1;padding:9px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px;font-family:inherit;resize:vertical"></textarea>
       <button type="button" id="ds-goal-mic" onclick="goalVoice()" title="Speak the goal (English)" style="display:none;border:1px solid #cbd5e1;background:#eef2ff;color:#2563eb;border-radius:8px;padding:0 10px;font-size:16px;cursor:pointer">&#127908;</button>
     </div>
     <div id="ds-drop" style="border:2px dashed #cbd5e1;border-radius:10px;padding:16px;text-align:center;color:#64748b;font-size:13px;background:#fff;cursor:pointer;margin-bottom:8px">
       <b>Drag &amp; drop</b> files here, or pick:<br>
       <input id="ds-file" type="file" multiple accept=".zip,.tar,.gz,.tgz,.tar.gz,application/zip,application/x-tar,application/gzip,image/*,video/*,audio/*,.csv,.tsv,.json,.jsonl,.gpx,.nmea,.pcd,.ply,.las,.npy,.npz" style="display:none">
       <input id="ds-folder" type="file" webkitdirectory directory multiple style="display:none">
       <button type="button" onclick="document.getElementById('ds-file').click()" style="margin-top:8px;border:1px solid #cbd5e1;background:#fff;border-radius:8px;padding:6px 12px;font-size:13px;cursor:pointer">&#128193; Choose files</button>
       <button type="button" onclick="document.getElementById('ds-folder').click()" style="margin-top:8px;border:1px solid #cbd5e1;background:#fff;border-radius:8px;padding:6px 12px;font-size:13px;cursor:pointer">&#128194; Choose folder</button>
       <div id="ds-sel" style="margin-top:8px;font-size:12px;color:#2563eb"></div>
     </div>
     <button id="ds-up" onclick="uploadDataset()" class="btn" style="margin-top:0;border:0;cursor:pointer">&#11014; Upload dataset</button>
     <span id="ds-toast" style="margin-left:12px;font-size:13px"></span>
   </div>
   <div id="ul-wrap" style="margin-top:14px"></div>
   <div style="margin-top:22px;font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8">Roboflow push</div>
   <div style="margin-top:10px;background:#f8fafc;border:1px solid #e3e7ef;border-radius:10px;padding:14px">
     <div style="font-size:13px;color:#475569;margin-bottom:10px">Set the <b>upper limit</b> — the most images the agent pushes per dataset to Roboflow for labeling.</div>
     <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
       <label style="font-size:13px;color:#334">Agent push cap:</label>
       <input id="cap" type="number" min="1" max="2000" style="width:100px;padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px">
       <button id="cap-save" onclick="saveCap()" style="border:0;cursor:pointer;background:#0e7c66;color:#fff;font-weight:600;font-size:13px;padding:9px 14px;border-radius:8px">Save</button>
       <span id="cap-msg" style="font-size:13px;color:#475569"></span>
     </div>
     <div style="margin-top:12px"><a href="https://app.roboflow.com/a-test-of-will" target="_blank" style="text-decoration:none;background:#eef2ff;color:#2563eb;font-weight:600;font-size:13px;padding:9px 14px;border-radius:8px">Adjust labels in Roboflow &#8599;</a></div>
   </div>
   <div id="proj-config" style="display:none">
     <div style="margin-top:22px;font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8">Project config <span style="text-transform:none;letter-spacing:0;color:#cbd5e1">&middot; owner/admin only</span></div>
     <div style="margin-top:10px;background:#f8fafc;border:1px solid #e3e7ef;border-radius:10px;padding:14px">
       <div style="font-size:13px;color:#475569;margin-bottom:12px">These settings drive this project&rsquo;s agents &mdash; quality thresholds, the Roboflow project it labels into, and the harvest vocabulary. A new research field is set up by filling this in, not by changing code.</div>
       <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px">
         <label style="font-size:12px;color:#334">Filter similarity threshold<br><span style="color:#94a3b8;font-size:11px">DINOv2 flag cutoff, 0&ndash;1</span><br><input id="cfg-dino" type="number" min="0" max="1" step="0.01" style="width:100%;margin-top:4px;padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px"></label>
         <label style="font-size:12px;color:#334">Min images / class<br><span style="color:#94a3b8;font-size:11px">warn below this</span><br><input id="cfg-minpc" type="number" min="1" max="10000" style="width:100%;margin-top:4px;padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px"></label>
         <label style="font-size:12px;color:#334">Small-dataset warn<br><span style="color:#94a3b8;font-size:11px">total images</span><br><input id="cfg-small" type="number" min="1" max="1000000" style="width:100%;margin-top:4px;padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px"></label>
         <label style="font-size:12px;color:#334">Roboflow project<br><span style="color:#94a3b8;font-size:11px">blank = &lt;project&gt;-dataset</span><br><input id="cfg-rf" type="text" placeholder="auto" style="width:100%;margin-top:4px;padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px"></label>
       </div>
       <label style="display:block;margin-top:12px;font-size:12px;color:#334">Harvest queries <span style="color:#94a3b8">(one per line &mdash; what the collector searches for)</span>
         <textarea id="cfg-queries" rows="3" placeholder="coral reef bleaching detection dataset&#10;staghorn coral annotated images" style="width:100%;margin-top:4px;padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px;font-family:inherit;resize:vertical"></textarea></label>
       <label style="display:block;margin-top:12px;font-size:12px;color:#334">Accept vocabulary <span style="color:#94a3b8">(comma-separated topic words a dataset must match; blank = auto-derive from queries)</span>
         <input id="cfg-accept" type="text" placeholder="coral, reef, polyp" style="width:100%;margin-top:4px;padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px"></label>
       <label style="display:block;margin-top:12px;font-size:12px;color:#334">Analysis brain <span style="color:#94a3b8">(the big OPEN model on the cluster used for &ldquo;Re-review with a big model&rdquo;; blank = gemma4 default)</span>
         <select id="cfg-brain" style="width:100%;margin-top:4px;padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px"><option value="">gemma4 (default)</option></select></label>
       <div style="margin-top:12px"><button id="cfg-save" onclick="saveDomainConfig()" style="border:0;cursor:pointer;background:#0e7c66;color:#fff;font-weight:600;font-size:13px;padding:9px 14px;border-radius:8px">Save config</button>
       <span id="cfg-msg" style="font-size:13px;color:#475569;margin-left:10px"></span></div>
     </div>
   </div>
   <div style="margin-top:22px;font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8">Train a model</div>
   {('''<div style="margin-top:10px;background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:14px;font-size:13px;color:#92400e">Training &amp; evaluation are wired for <b>image</b> (vision / YOLO) projects today. This project&rsquo;s modality is <b>''' + _modline + '''</b>, so training isn&rsquo;t runnable yet &mdash; you can still collect, upload, and analyze datasets. A trainer for this modality is on the roadmap.</div>''') if not _is_vision else ('''<div style="margin-top:10px;background:#f8fafc;border:1px solid #e3e7ef;border-radius:10px;padding:14px">
     <div style="font-size:13px;color:#475569;margin-bottom:10px">Train this agent&rsquo;s <b>''' + _task + '''</b> task on one of its uploaded datasets. Runs on the cluster GPU on-demand (queued); the result mAP/accuracy is written back here.</div>
     <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
       <select id="tr-ds" style="padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px;min-width:200px"><option value="">&mdash; choose an uploaded dataset &mdash;</option></select>
       <select id="tr-para" title="learning paradigm" style="padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px">
         <option value="supervised">supervised (live)</option>
         <option value="self_supervised">self-supervised (coming)</option>
         <option value="rl">reinforcement (coming)</option>
         <option value="multi_strategy">multi-strategy (coming)</option>
       </select>
       <select id="tr-model" title="model (deployed on cluster)" style="padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px">
         <option value="auto">model: auto</option>
       </select>
       <label style="font-size:13px;color:#334">epochs <input id="tr-ep" type="number" value="20" min="1" max="300" style="width:70px;padding:8px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px"></label>
       <button id="tr-go" onclick="submitTrain()" style="border:0;cursor:pointer;background:#7c3aed;color:#fff;font-weight:600;font-size:13px;padding:9px 14px;border-radius:8px">&#128640; Train</button>
       <button id="ev-go" onclick="submitEval()" title="Evaluate a model on this dataset's val split" style="border:1px solid #c4b5fd;cursor:pointer;background:#f5f3ff;color:#7c3aed;font-weight:600;font-size:13px;padding:9px 14px;border-radius:8px">&#128202; Evaluate</button>
       <span id="tr-msg" style="font-size:13px;color:#475569"></span>
     </div>
   </div>''')}
   <!-- v3.20.1: live robot card — appears the moment a robot streams into THIS project -->
   <div id="rlv" style="display:none;margin-top:22px;background:#0f172a;border-radius:12px;padding:14px;color:#e2e8f0">
     <div style="display:flex;align-items:center;gap:8px;font-size:13px;flex-wrap:wrap">
       <span style="width:10px;height:10px;border-radius:50%;background:#ef4444;display:inline-block;animation:rlvp 1.2s infinite"></span>
       <b>Robot streaming LIVE</b> <span id="rlv-meta" style="color:#94a3b8"></span>
       <a href="/robot/live" style="margin-left:auto;color:#93c5fd;text-decoration:none">Full live view &#8599;</a>
     </div>
     <img id="rlv-img" alt="live camera" style="max-width:100%;border-radius:8px;margin-top:10px;display:none">
     <div id="rlv-stats" style="font-size:12px;color:#cbd5e1;margin-top:6px"></div>
     <div id="rlv-adv" style="display:none;font-size:12px;color:#fbbf24;margin-top:4px"></div>
     <label style="font-size:11.5px;color:#94a3b8;display:flex;gap:6px;align-items:center;margin-top:6px">
       <input type="checkbox" id="rlv-det"> run weed detection on the live frame</label>
     <style>@keyframes rlvp{{50%{{opacity:.3}}}}</style>
   </div>
   <!-- v3.23.0: evidence panel — what this project has actually measured. Hidden
        until there is evidence to show; every row carries n and provenance. -->
   <div id="evd" style="display:none;margin-top:22px;background:#fff;border:1px solid #e3e7ef;border-radius:12px;padding:14px">
     <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
       <b style="font-size:14px">&#128202; Evidence</b>
       <span id="evd-sub" style="font-size:12px;color:#64748b"></span>
     </div>
     <div id="evd-board" style="margin-top:10px;overflow-x:auto"></div>
     <div id="evd-notes" style="margin-top:10px;font-size:12.5px;color:#334155;line-height:1.6"></div>
     <div id="evd-pool" style="margin-top:8px;font-size:12px;color:#64748b"></div>
   </div>
   <!-- v3.22.8: compounding chart — the double-agent loop's rounds vs holdout metric.
        Hidden until this project has at least one recorded round. -->
   <div id="cmpx" style="display:none;margin-top:22px;background:#f8fafc;border:1px solid #e3e7ef;border-radius:12px;padding:14px">
     <div style="display:flex;align-items:center;gap:8px;font-size:13px;flex-wrap:wrap">
       <b>&#128257; Autonomous rounds</b>
       <span id="cmpx-meta" style="color:#64748b"></span>
     </div>
     <canvas id="cmpx-cv" width="820" height="200" style="width:100%;max-width:820px;margin-top:8px;display:none"></canvas>
     <div id="cmpx-tbl" style="font-size:12px;margin-top:6px;overflow-x:auto"></div>
   </div>
   <div style="margin-top:22px;font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8">Workspace (scoped to this agent)</div>
   <div id="wsrow" style="margin-top:10px;display:flex;gap:10px;flex-wrap:wrap">
     <a class="btn" style="margin-top:0;background:#eef2ff;color:#2563eb" href="/classes?domain=__DOM__">Browse data</a>
     <a class="btn" style="margin-top:0;background:#eef2ff;color:#2563eb" href="/slugs?domain=__DOM__">Datasets</a>
     <a class="btn" style="margin-top:0;background:#fef2f2;color:#dc2626" href="/robot/live">&#128308; Robot live</a>
   </div>
   <a class="btn" href="/" style="margin-top:20px">&larr; Back to agents</a>
 </div></div>
''' + '''<script>
function startHarvest(){
 if(!confirm('Launch a harvest on the cluster for this domain (uses its seed queries)? This starts a GPU job.'))return;
 var t=document.getElementById('htoast'),b=document.getElementById('hbtn');
 t.style.display='inline';t.textContent='\\u23f3 Submitting\\u2026';b.disabled=true;
 fetch('/api/cluster_action/brain_harvest',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__'})})
  .then(function(r){return r.json();}).then(function(d){t.textContent=(d&&d.ok?'\\u2705 Harvest submitted to cluster.':'\\u274c '+((d&&(d.msg||d.stderr))||'failed'));})
  .catch(function(e){t.textContent='\\u274c '+e;}).finally(function(){b.disabled=false;});
}
// v3.20.1: live robot card — polls this project's sessions; shows the camera +
// counters the moment a robot goes LIVE, hides again when the stream stops.
var _rlvSid=null;
function rlvPoll(){
 fetch('/api/robot/sessions?domain=__DOM__&limit=3',{credentials:'include'}).then(function(r){return r.json();}).then(function(d){
  var live=((d&&d.sessions)||[]).filter(function(s){return s.status==='live';})[0];
  var card=document.getElementById('rlv'); if(!card)return;
  if(!live){card.style.display='none';_rlvSid=null;return;}
  _rlvSid=live.sid; card.style.display='block';
  var c=live.counts||{},parts=[]; for(var k in c){parts.push(k+' '+c[k]);}
  document.getElementById('rlv-meta').textContent=(live.name||'')+' \\u00b7 '+(live.robot_id||'');
  document.getElementById('rlv-stats').textContent='frames '+(live.frame_count||0)+' \\u00b7 '+parts.join(' \\u00b7 ')+(live.dropped?' \\u00b7 dropped '+live.dropped:'');
  var ad=document.getElementById('rlv-adv'),al=live.advice_latest;
  if(ad){if(al&&al.text){ad.style.display='block';ad.textContent='\\u26a0 '+al.text;}else{ad.style.display='none';}}
 }).catch(function(e){});
}
function rlvFrame(){
 if(!_rlvSid)return;
 var im=document.getElementById('rlv-img'), dt=document.getElementById('rlv-det');
 if(im){im.onerror=function(){im.style.display='none';};im.onload=function(){im.style.display='block';};
  // v3.24.1: same frame, optionally through the campaign's own detector
  var on=dt&&dt.checked;
  im.src=(on?('/api/detect/frame/'+_rlvSid+'.jpg'):('/api/robot/frame_latest/'+_rlvSid+'.jpg'))+'?t='+Date.now();}
}
rlvPoll(); setInterval(rlvPoll,4000); setInterval(rlvFrame,1500);
// v3.23.0: evidence panel — the measured results, read from the same artifacts the
// papers/figures are written from. Only rendered for the project that owns them.
if('__DOM__'==='weed'){fetch('/api/evidence',{credentials:'include'}).then(function(r){return r.json();}).then(function(d){
 var b=(d&&d.leaderboard)||[]; if(!b.length)return;
 document.getElementById('evd').style.display='block';
 document.getElementById('evd-sub').textContent=b.length+' measured configurations \u00b7 '+(d.n_runs||0)+' recorded runs \u00b7 metric = cwd12 holdout mAP50-95';
 var h='<table style="border-collapse:collapse;font-size:12.5px;width:100%">'
      +'<tr style="text-align:left;color:#64748b"><th style="padding:3px 12px 3px 0">configuration</th><th style="padding:3px 12px">train imgs</th><th style="padding:3px 12px">mAP50-95</th><th style="padding:3px 12px">seeds</th></tr>';
 b.forEach(function(r,i){
   var v=r.map50_95.toFixed(4)+(r.std?(' \u00b1 '+r.std.toFixed(4)):'');
   h+='<tr style="border-top:1px solid #eef1f6'+(i===0?';font-weight:600':'')+'">'
     +'<td style="padding:5px 12px 5px 0" title="'+(r.anchor||'').replace(/"/g,"&quot;")+'">'+r.label+'</td>'
     +'<td style="padding:5px 12px">'+(r.train_images!=null?r.train_images.toLocaleString():'\u2014')+'</td>'
     +'<td style="padding:5px 12px">'+v+'</td>'
     +'<td style="padding:5px 12px">'+(r.n_seeds||1)+'</td></tr>';});
 document.getElementById('evd-board').innerHTML=h+'</table>';
 var n=[];
 if(d.fair_comparison&&d.fair_comparison.reading) n.push('<b>Architecture vs initialisation.</b> '+d.fair_comparison.reading);
 if(d.merge_funnel&&d.merge_funnel.reading) n.push('<b>Merge funnel.</b> '+d.merge_funnel.reading);
 document.getElementById('evd-notes').innerHTML=n.map(function(x){return '<div style="margin-top:4px">'+x+'</div>';}).join('');
 if(d.pool&&d.pool.labeled){
   var p=d.pool;
   document.getElementById('evd-pool').textContent=
     'Pool: '+(p.labeled.audited_pool||0).toLocaleString()+' labelled images \u00b7 '
     +(p.datasets?p.datasets.active:'?')+' active datasets \u00b7 '
     +(p.datasets?p.datasets.quarantined:0)+' quarantined \u00b7 '
     +(p.distinct_classes||0)+' classes \u00b7 licenses '+JSON.stringify(p.license_mix||{}).slice(0,90);}
}).catch(function(e){});}
// v3.22.8: compounding chart — rounds ledger -> round# vs holdout metric + pool size.
function cmpxMetric(r){
 // metric location varies by round writer version — search common spots, then deep-scan
 var cand=[(r.eval||{}).map50_95,(r.eval||{}).mAP50_95,(r.metrics||{}).map50_95,r.map50_95];
 for(var i=0;i<cand.length;i++){if(typeof cand[i]==='number')return cand[i];}
 var found=null;
 (function scan(o,d){if(found||!o||typeof o!=='object'||d>3)return;
   for(var k in o){var v=o[k];
     if(typeof v==='number'&&/map ?50[-_]?95/i.test(k)&&v>0&&v<=1){found=v;return;}
     if(typeof v==='object')scan(v,d+1);}})(r,0);
 return found;
}
fetch('/api/domain/rounds?domain=__DOM__',{credentials:'include'}).then(function(r){return r.json();}).then(function(d){
 var rounds=(d&&d.rounds)||[]; if(!rounds.length)return;
 var card=document.getElementById('cmpx'); card.style.display='block';
 var pts=rounds.map(function(r){return {n:r.round_num||r.round||0,m:cmpxMetric(r),s:r.status||''};});
 document.getElementById('cmpx-meta').textContent=rounds.length+' round(s) recorded \\u00b7 metric = cwd12 holdout mAP50-95';
 var h='<table style="border-collapse:collapse"><tr><th style="text-align:left;padding:2px 10px 2px 0">round</th><th style="text-align:left;padding:2px 10px">status</th><th style="text-align:left;padding:2px 10px">holdout metric</th></tr>';
 pts.forEach(function(p){h+='<tr><td style="padding:2px 10px 2px 0">#'+p.n+'</td><td style="padding:2px 10px">'+p.s+'</td><td style="padding:2px 10px">'+(p.m==null?'\\u2014':p.m.toFixed(4))+'</td></tr>';});
 document.getElementById('cmpx-tbl').innerHTML=h+'</table>';
 var withM=pts.filter(function(p){return p.m!=null;});
 if(withM.length>=2){
   var cv=document.getElementById('cmpx-cv');cv.style.display='block';
   var c=cv.getContext('2d'),W=cv.width,H=cv.height,P=34;
   var ys=withM.map(function(p){return p.m;});
   var y0=Math.min.apply(null,ys)-0.02,y1=Math.max.apply(null,ys)+0.02;
   c.clearRect(0,0,W,H);c.strokeStyle='#cbd5e1';c.strokeRect(P,8,W-P-8,H-P-8);
   c.strokeStyle='#2563eb';c.lineWidth=2;c.beginPath();
   withM.forEach(function(p,i){
     var x=P+(W-P-16)*(i/(withM.length-1)),y=8+(H-P-16)*(1-(p.m-y0)/(y1-y0));
     i?c.lineTo(x,y):c.moveTo(x,y);});
   c.stroke();c.fillStyle='#2563eb';
   withM.forEach(function(p,i){
     var x=P+(W-P-16)*(i/(withM.length-1)),y=8+(H-P-16)*(1-(p.m-y0)/(y1-y0));
     c.beginPath();c.arc(x,y,3.5,0,7);c.fill();
     c.fillStyle='#334155';c.font='10px system-ui';c.fillText('#'+p.n,x-6,H-P+14);c.fillText(p.m.toFixed(3),x-14,y-8);c.fillStyle='#2563eb';});
   c.fillStyle='#64748b';c.font='10px system-ui';c.fillText(y1.toFixed(2),4,16);c.fillText(y0.toFixed(2),4,H-P-6);
 }
}).catch(function(e){});
// v3.22: Drive button — appears when this project has a drivable robot behind
// the platform's /drive proxy (no Tailscale needed on the viewer's device).
fetch('/api/robot/drive_targets?domain=__DOM__',{credentials:'include'}).then(function(r){return r.json();}).then(function(d){
 var row=document.getElementById('wsrow'); if(!row)return;
 ((d&&d.targets)||[]).forEach(function(t){
  var a=document.createElement('a'); a.className='btn'; a.target='_blank';
  a.style.cssText='margin-top:0;background:#0f172a;color:#e2e8f0';
  a.href='/drive/'+encodeURIComponent(t.robot)+'/m';
  a.textContent='\\ud83c\\udfae Drive '+(t.label||t.robot);
  row.appendChild(a);
 });
}).catch(function(e){});
var DS_FILES=[];   // the chosen file list (from picker, folder, or drag-drop)
function dsSetFiles(list){
 DS_FILES=Array.prototype.slice.call(list||[]);
 var sel=document.getElementById('ds-sel');
 if(sel)sel.textContent=DS_FILES.length?(DS_FILES.length+' file(s) selected \\u00b7 '+(DS_FILES.reduce(function(a,f){return a+f.size;},0)/1048576).toFixed(1)+' MB'):'';
}
(function dsInit(){
 var fe=document.getElementById('ds-file'),fo=document.getElementById('ds-folder'),dz=document.getElementById('ds-drop');
 if(fe)fe.addEventListener('change',function(){dsSetFiles(fe.files);});
 if(fo)fo.addEventListener('change',function(){dsSetFiles(fo.files);});
 if(dz){['dragenter','dragover'].forEach(function(ev){dz.addEventListener(ev,function(e){e.preventDefault();dz.style.borderColor='#2563eb';dz.style.background='#eff6ff';});});
  ['dragleave','drop'].forEach(function(ev){dz.addEventListener(ev,function(e){e.preventDefault();dz.style.borderColor='#cbd5e1';dz.style.background='#fff';});});
  dz.addEventListener('drop',function(e){if(e.dataTransfer&&e.dataTransfer.files&&e.dataTransfer.files.length)dsSetFiles(e.dataTransfer.files);});}
 var _SR=window.SpeechRecognition||window.webkitSpeechRecognition;
 var _canVoice=(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia&&window.MediaRecorder)||_SR;
 if(_canVoice){var mb=document.getElementById('ds-goal-mic');if(mb)mb.style.display='inline-block';}
})();
// v3.0.172: HYBRID voice — live browser preview (words appear as you speak, like
// Claude) DURING recording, then self-hosted Whisper transcribes the recording on
// stop and REPLACES the preview with its accurate text. Best of both: instant
// feedback + Whisper accuracy. Falls back to pure live Web Speech if no recorder.
var _mr=null,_mrChunks=[],_mrOn=false,_mrBase='',_mrSeq=0,_mrTimer=null,_mrBusy=false,_mrSent=0;
async function goalVoice(){
 var ta=document.getElementById('ds-goal'),mb=document.getElementById('ds-goal-mic'),tt=document.getElementById('ds-toast');
 if(!(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia&&window.MediaRecorder))return goalVoiceWS();
 if(_mrOn&&_mr){_mr.stop();return;}
 try{
  var stream=await navigator.mediaDevices.getUserMedia({audio:true});
  _mr=new MediaRecorder(stream);_mrChunks=[];_mrBase=ta.value?ta.value.trim()+' ':'';_mrSeq++;var myGen=_mrSeq;_mrSent=0;_mrBusy=false;
  _mr.ondataavailable=function(e){if(e.data&&e.data.size)_mrChunks.push(e.data);};
  // v3.1.7: PROGRESSIVE Whisper preview — every ~2.8s send the audio-so-far to the
  // self-hosted Whisper and show the text while you speak. Replaces the old browser
  // live-caption API, which fought the recorder for the mic and died silently on
  // iPhone (words only appeared after Stop).
  _mrTimer=setInterval(async function(){
    if(!_mrOn||_mrBusy||_mrChunks.length<=_mrSent)return;
    _mrBusy=true;var sent=_mrChunks.length;
    try{var d=await (await fetch('/api/voice/transcribe',{method:'POST',credentials:'include',headers:{'Content-Type':'application/octet-stream'},body:new Blob(_mrChunks.slice(0),{type:'audio/webm'})})).json();
      if(_mrOn&&myGen===_mrSeq&&d&&d.ok&&(d.text||'').trim()){ta.value=_mrBase+d.text.trim();_mrSent=sent;if(tt)tt.textContent='\\ud83c\\udf99 listening\\u2026 live Whisper preview \\u2014 click \\u23f9 to finish';}
    }catch(e){}
    _mrBusy=false;
  },2800);
  _mr.onstart=function(){_mrOn=true;mb.style.background='#fee2e2';mb.textContent='\\u23f9';if(tt)tt.textContent='\\ud83c\\udf99 recording\\u2026 words appear as Whisper hears you; click \\u23f9 to finish';};
  _mr.onstop=async function(){_mrOn=false;clearInterval(_mrTimer);mb.style.background='#eef2ff';mb.innerHTML='\\u23f3';if(tt)tt.textContent='\\u23f3 final Whisper pass\\u2026';
    try{stream.getTracks().forEach(function(t){t.stop();});}catch(e){}
    try{var d=await (await fetch('/api/voice/transcribe',{method:'POST',credentials:'include',headers:{'Content-Type':'application/octet-stream'},body:new Blob(_mrChunks,{type:'audio/webm'})})).json();
      if(d&&d.ok&&(d.text||'').trim()){ta.value=_mrBase+d.text.trim();if(tt)tt.textContent='\\u2705 transcribed (Whisper) \\u2014 review the text, edit if needed';}
      else if(tt)tt.textContent='didn\\u2019t catch that \\u2014 try again';}
    catch(e){if(tt)tt.textContent='\\u274c '+e;}
    mb.innerHTML='\\ud83c\\udf99';};
  _mr.start(1000);
 }catch(e){goalVoiceWS();}
}
var _goalRec=null,_goalOn=false;
function goalVoiceWS(){
 var _SR=window.SpeechRecognition||window.webkitSpeechRecognition;if(!_SR)return;
 var ta=document.getElementById('ds-goal'),mb=document.getElementById('ds-goal-mic');
 if(_goalOn&&_goalRec){_goalRec.stop();return;}
 _goalRec=new _SR();_goalRec.lang='en-US';_goalRec.interimResults=true;_goalRec.continuous=false;
 var base=ta.value?ta.value.trim()+' ':'',fin='';
 _goalRec.onstart=function(){_goalOn=true;mb.style.background='#fee2e2';mb.textContent='\\u23f9';};
 _goalRec.onresult=function(ev){var it='';for(var i=ev.resultIndex;i<ev.results.length;i++){var r=ev.results[i];if(r.isFinal)fin+=r[0].transcript;else it+=r[0].transcript;}ta.value=base+fin+it;};
 _goalRec.onend=function(){_goalOn=false;mb.style.background='#eef2ff';mb.innerHTML='\\ud83c\\udf99';};
 _goalRec.onerror=function(e){_goalOn=false;mb.style.background='#eef2ff';mb.innerHTML='\\ud83c\\udf99';};
 try{_goalRec.start();}catch(e){}
}
async function uploadDataset(){
 var nameEl=document.getElementById('ds-name'),t=document.getElementById('ds-toast'),btn=document.getElementById('ds-up');
 var name=(nameEl.value||'').trim();
 if(!name){t.textContent='\\u26a0 enter a dataset name';return;}
 if(!DS_FILES.length){t.textContent='\\u26a0 choose files, a folder, or an archive';return;}
 var totalMB=(DS_FILES.reduce(function(a,f){return a+f.size;},0)/1048576).toFixed(1);
 btn.disabled=true;t.textContent='\\u23f3 uploading '+DS_FILES.length+' file(s), '+totalMB+' MB\\u2026';
 try{
  var goal=(document.getElementById('ds-goal')||{}).value||'';
  var lic=((document.getElementById('ds-license')||{}).value||'').trim();
  var url='/api/dataset/upload?domain=__DOM__&name='+encodeURIComponent(name)+(goal.trim()?('&goal='+encodeURIComponent(goal.trim())):'')+(lic?('&license='+encodeURIComponent(lic)):'');
  var r;
  if(DS_FILES.length===1){
    // single archive or image → raw body (server detects by magic bytes)
    r=await fetch(url,{method:'POST',credentials:'include',headers:{'Content-Type':'application/octet-stream'},body:DS_FILES[0]});
  }else{
    // many files / a folder → multipart, preserving relative paths (webkitRelativePath)
    var fd=new FormData();
    DS_FILES.forEach(function(f){fd.append('files',f,f.webkitRelativePath||f.name);});
    r=await fetch(url,{method:'POST',credentials:'include',body:fd});
  }
  var d=await r.json();
  if(r.ok&&d&&d.ok){var parts=[];if(d.images)parts.push(d.images+' image(s)');if(d.files)parts.push(d.files+' data file(s)');if(d.labels)parts.push(d.labels+' label(s)');t.innerHTML='\\u2705 '+(parts.join(' + ')||'dataset')+' registered as <b>'+d.slug+'</b> \\u00b7 <a href="/dataset/'+d.slug+'" target="_blank">analyze</a> \\u00b7 <a href="'+(d.gallery_url||('/gallery/'+d.slug))+'" target="_blank">view</a>';nameEl.value='';dsSetFiles([]);document.getElementById('ds-file').value='';loadUploads();}
  else{t.textContent='\\u274c '+((d&&(d.detail||d.msg))||('HTTP '+r.status));}
 }catch(e){t.textContent='\\u274c '+e;}finally{btn.disabled=false;}
}
var _ME=null;
async function whoami(){ if(_ME)return _ME; try{ _ME=await (await fetch('/api/me',{credentials:'include'})).json(); }catch(e){ _ME={}; } return _ME; }
async function loadUploads(){
 var w=document.getElementById('ul-wrap');if(!w)return;
 try{
  var me=await whoami();
  var d=await (await fetch('/api/dataset/uploads?domain=__DOM__',{credentials:'include'})).json();
  var rows=(d&&d.uploads)||[];
  if(!rows.length){w.innerHTML='<div style="background:#f8fafc;border:1px dashed #cbd5e1;border-radius:10px;padding:14px;font-size:13px;color:#475569">&#128228; <b>No datasets yet.</b> Drag &amp; drop files (or a folder) in the box above, or add a Collector agent to gather data automatically. New here? <a href="/guide">Read the 2-min guide &rarr;</a></div>';return;}
  var h='<div style="font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8;margin-bottom:6px">Your uploads ('+rows.length+')</div>';
  h+='<div style="border:1px solid #e3e7ef;border-radius:10px;overflow:hidden">';
  rows.forEach(function(u,i){
   h+='<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding:9px 12px;'+(i?'border-top:1px solid #eef1f6;':'')+'font-size:13px">'
     +'<span><a href="/gallery/'+encodeURIComponent(u.slug)+'" target="_blank" style="color:#2563eb;text-decoration:none;font-weight:600">'+(u.name||u.slug)+'</a>'
     +(u.version&&u.version>1?(' <span style="font-size:10px;font-weight:700;color:#4f46e5;background:#eef2ff;padding:1px 6px;border-radius:10px">v'+u.version+'</span>'):'')
     +' <span style="color:#94a3b8">\\u00b7 '+u.images+' imgs \\u00b7 by '+(u.uploaded_by||'?')+' \\u00b7 '+(u.license||'unspecified')+'</span></span>'
     +'<span style="display:flex;gap:6px">'
     +'<a href="/dataset/'+encodeURIComponent(u.slug)+'" target="_blank" style="border:1px solid #c7d2fe;background:#eef2ff;color:#2563eb;font-weight:600;font-size:12px;padding:5px 10px;border-radius:7px;text-decoration:none">\\ud83d\\udcca Analyze</a>'
     // v3.9.3: only the uploader (or an admin) sees Delete — the server enforces
     // it too, but showing a button that always fails is bad UX (prof's report).
     +(((me&&me.is_admin)||(me&&me.user&&u.uploaded_by===me.user))
        ?('<button onclick="deleteUpload(\\''+u.slug+'\\',this)" style="border:1px solid #fecaca;background:#fff;color:#dc2626;font-size:12px;padding:5px 10px;border-radius:7px;cursor:pointer">Delete</button>')
        :('<span title="Only the uploader or an admin can delete this dataset" style="font-size:11px;color:#94a3b8;padding:5px 4px">read-only</span>'))
     +'</span></div>';
  });
  h+='</div>';w.innerHTML=h;
 }catch(e){w.innerHTML='';}
}
async function deleteUpload(slug,btn){
 if(!confirm('Delete uploaded dataset '+slug+'? This removes its images and registration.'))return;
 btn.disabled=true;btn.textContent='\\u2026';
 try{
  var d=await (await fetch('/api/dataset/delete',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({slug:slug})})).json();
  if(d&&d.ok){loadUploads();}else{btn.disabled=false;btn.textContent='Delete';alert((d&&(d.detail||d.msg))||'delete failed');}
 }catch(e){btn.disabled=false;btn.textContent='Delete';alert(''+e);}
}
loadUploads();
loadTrainDatasets();
// v3.0.153: populate model dropdowns from the cluster catalog (deployed-only).
async function loadModelCatalog(){try{
  var all=(await (await fetch('/api/models/catalog',{credentials:'include'})).json()).models||[];
  var ag=document.getElementById('ag-model');
  if(ag){all.forEach(function(m){var o=document.createElement('option');o.value=m.id;o.textContent=m.label+(m.kind==='llm'?' \\u00b7 LLM':'');o.title=m.note||'';ag.appendChild(o);});
    var oc=document.createElement('option');oc.value='custom';oc.textContent='custom\\u2026';ag.appendChild(oc);}
  var tr=document.getElementById('tr-model');
  if(tr){all.filter(function(m){return m.kind==='vision';}).forEach(function(m){var o=document.createElement('option');o.value=m.id;o.textContent=m.label;o.title=m.note||'';tr.appendChild(o);});}
}catch(e){}}
loadModelCatalog();
(async function(){try{
  var me=await (await fetch('/api/me',{credentials:'include'})).json();
  var mng=document.getElementById('manage');if(!mng)return;
  var owner=mng.getAttribute('data-owner')||'';
  if(me&&me.ok&&(me.is_admin||(owner&&owner===me.user))){
    mng.style.display='block';
    var aa=document.getElementById('agent-add');if(aa)aa.style.display='flex';
    Array.prototype.forEach.call(document.querySelectorAll('.agdel'),function(b){b.style.display='inline-block';});
    var pc=document.getElementById('proj-config');if(pc){pc.style.display='block';loadDomainConfig();}
    var rn=document.getElementById('round-new');if(rn)rn.style.display='inline-block';
    var rr=document.getElementById('round-run');if(rr)rr.style.display='inline-block';
  }
}catch(e){}})();
var _STEP_ICON={collect:'\\ud83d\\udd0d',filter:'\\ud83e\\uddf9',label:'\\ud83c\\udff7\\ufe0f',train:'\\ud83d\\ude80',eval:'\\ud83d\\udcca'};
var _STEP_BG={done:'#ecfdf5',running:'#fefce8',failed:'#fef2f2',skipped:'#f1f5f9',pending:'#f8fafc'};
async function loadRounds(){
 var el=document.getElementById('rounds-tl');if(!el)return;
 try{
  var d=await (await fetch('/api/domain/rounds?domain=__DOM__',{credentials:'include'})).json();
  var order=(d&&d.steps_order)||['collect','filter','label','train','eval'];
  var rounds=(d&&d.rounds)||[];
  if(!rounds.length){el.innerHTML='<span style="color:#94a3b8">No rounds yet. Start a round to track the collect &rarr; filter &rarr; label &rarr; train &rarr; eval loop with provenance.</span>';return;}
  el.innerHTML=rounds.map(function(r){
    var steps=r.steps||{};
    var chips=order.map(function(s){
      var e=steps[s],st=(e&&e.status)||'pending',bg=_STEP_BG[st]||'#f8fafc';
      var who=e&&e.actor?(' \\u00b7 '+e.actor):'';
      var ttl=s+': '+st+who+(e&&e.at?(' \\u00b7 '+e.at):'');
      return '<span title="'+ttl+'" style="display:inline-block;padding:4px 9px;margin:2px;border-radius:16px;background:'+bg+';border:1px solid #e3e7ef;font-size:12px">'+(_STEP_ICON[s]||'')+' '+s+(st!=='pending'?(' \\u00b7 '+st):'')+'</span>';
    }).join('');
    var mtxt='';if(r.metrics&&Object.keys(r.metrics).length){mtxt=' &mdash; '+Object.keys(r.metrics).map(function(k){return k+': '+r.metrics[k];}).join(', ');}
    return '<div style="border:1px solid #e3e7ef;border-radius:10px;padding:10px 12px;margin-bottom:8px;background:#fff"><div style="font-weight:600;font-size:13px;color:#0f172a;margin-bottom:4px">Round '+r.round_num+' <span style="font-weight:400;color:#94a3b8">'+(r.created_at||'')+mtxt+'</span></div><div>'+chips+'</div></div>';
  }).join('');
 }catch(e){el.innerHTML='<span style="color:#dc2626">could not load rounds</span>';}
}
loadRounds();
// v3.0.192 (P5 observability): per-project recent activity from the action log
// (no cluster SSH); each job id can resolve its real sacct status on demand.
var _STEP_TAG={collect:'\\ud83d\\udd0d',filter:'\\ud83e\\uddf9',label:'\\ud83c\\udff7\\ufe0f',train:'\\ud83d\\ude80',eval:'\\ud83d\\udcca'};
async function loadActivity(){
 var el=document.getElementById('activity');if(!el)return;el.textContent='\\u23f3';
 try{
  var d=await (await fetch('/api/domain/activity?domain=__DOM__&limit=25',{credentials:'include'})).json();
  var a=(d&&d.activity)||[];
  if(!a.length){el.innerHTML='<span style="color:#94a3b8">No agent runs recorded yet.</span>';return;}
  el.innerHTML=a.map(function(r){
    var icon=r.step?(_STEP_TAG[r.step]||''):'';
    var stat=r.ok?'<span style="color:#16a34a">\\u2713</span>':'<span style="color:#dc2626">\\u2717</span>';
    var jb=r.job_id?(' <a href="#" onclick="jobStatus(\\''+r.job_id+'\\',this);return false;" style="color:#2563eb;text-decoration:none">job '+r.job_id+' &#8635;</a><span class="jst"></span>'):'';
    return '<div style="padding:5px 0;border-top:1px solid #f1f5f9;display:flex;gap:8px;flex-wrap:wrap;align-items:baseline">'
      +'<span style="color:#94a3b8;font-size:11px;min-width:135px">'+(r.ts||'')+'</span>'
      +stat+' '+icon+' <b style="font-size:12px">'+(r.action||'')+'</b>'+(r.step?(' <span style="color:#94a3b8">('+r.step+')</span>'):'')+jb+'</div>';
  }).join('');
 }catch(e){el.innerHTML='<span style="color:#dc2626">could not load activity</span>';}
}
async function jobStatus(jobid,link){
 var span=link.parentNode.querySelector('.jst');if(span)span.textContent=' \\u23f3';
 try{var d=await (await fetch('/api/job/status?jobid='+encodeURIComponent(jobid),{credentials:'include'})).json();
  if(span)span.textContent=' \\u2014 '+(d.state||'?')+(d.elapsed?(' \\u00b7 '+d.elapsed):'')+(d.alloc?(' \\u00b7 '+d.alloc):'');}
 catch(e){if(span)span.textContent=' \\u2014 status unavailable';}
}
loadActivity();
async function startRound(){
 var m=document.getElementById('round-msg');if(m)m.textContent='\\u23f3';
 try{var d=await (await fetch('/api/domain/round/start',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__'})})).json();
  if(d&&d.ok){if(m)m.textContent='\\u2705 round '+d.round.round_num+' opened';loadRounds();}else{if(m)m.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}}
 catch(e){if(m)m.textContent='\\u274c '+e;}
}
// v3.0.190 (P4 part 2): one-click round — opens a fresh round + kicks off COLLECT.
// Honest: the later steps are async cluster jobs + a human label step, so this
// starts the round and the collect; you advance filter/label/train/eval as each
// completes (each is recorded on the round + shown in the timeline).
async function runFullRound(){
 var m=document.getElementById('round-msg');
 if(!confirm('Run a round: open a new round and start COLLECT (a harvest job on the cluster). Filter, human-label, train and evaluate are then advanced step by step as each finishes. Continue?'))return;
 if(m)m.textContent='\\u23f3 opening round\\u2026';
 try{
  var d=await (await fetch('/api/domain/round/start',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__'})})).json();
  if(!d||!d.ok){if(m)m.textContent='\\u274c '+((d&&(d.detail||d.msg))||'could not open round');return;}
  if(m)m.textContent='\\u2705 round '+d.round.round_num+' opened \\u2014 starting collect\\u2026';
  var c=await (await fetch('/api/cluster_action/brain_harvest',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__'})})).json();
  if(c&&(c.ok||/Submitted batch job/.test(c.msg||c.stdout||''))){if(m)m.textContent='\\u2705 round '+d.round.round_num+': collect submitted. Advance filter \\u2192 label \\u2192 train \\u2192 evaluate as each finishes.';}
  else{if(m)m.textContent='\\u26a0 round opened, but collect did not start: '+((c&&(c.detail||c.msg))||'need cluster access?');}
  loadRounds();
 }catch(e){if(m)m.textContent='\\u274c '+e;}
}
async function loadDomainConfig(){
 try{
  var d=await (await fetch('/api/domain/config?domain=__DOM__',{credentials:'include'})).json();
  if(!d||!d.ok||!d.config)return;
  var c=d.config,t=c.thresholds||{};
  var set=function(id,v){var el=document.getElementById(id);if(el&&v!==undefined&&v!==null)el.value=v;};
  set('cfg-dino',t.dino_threshold);set('cfg-minpc',t.min_per_class);set('cfg-small',t.small_dataset);
  set('cfg-rf',c.roboflow_project||'');
  var q=document.getElementById('cfg-queries');if(q)q.value=(c.harvest_queries||[]).join('\\n');
  var a=document.getElementById('cfg-accept');if(a)a.value=(c.accept_vocab||[]).join(', ');
  // populate the analysis-brain dropdown from the CLUSTER model catalog (LLMs only)
  var sel=document.getElementById('cfg-brain');
  if(sel){ try{
    var cat=await (await fetch('/api/models/catalog?include=all',{credentials:'include'})).json();
    var want=((c.model_routing||{}).analysis_cluster||'');
    (cat.models||[]).filter(function(m){return m.backend==='ollama'&&(m.kind==='llm')&&m.status==='available';})
      .forEach(function(m){var bare=String(m.id).replace(/^ollama:/,'');var o=document.createElement('option');o.value=bare;o.textContent=(m.label||bare);sel.appendChild(o);});
    sel.value=want.replace(/^ollama:/,'');
  }catch(e){} }
 }catch(e){}
}
async function saveDomainConfig(){
 var m=document.getElementById('cfg-msg'),b=document.getElementById('cfg-save');
 var num=function(id){var v=(document.getElementById(id)||{}).value;return v===''||v===undefined?null:parseFloat(v);};
 var th={};var dn=num('cfg-dino');if(dn!==null)th.dino_threshold=dn;
 var mp=num('cfg-minpc');if(mp!==null)th.min_per_class=Math.round(mp);
 var sm=num('cfg-small');if(sm!==null)th.small_dataset=Math.round(sm);
 var qraw=((document.getElementById('cfg-queries')||{}).value||'').split('\\n').map(function(s){return s.trim();}).filter(Boolean);
 var araw=((document.getElementById('cfg-accept')||{}).value||'').split(',').map(function(s){return s.trim().toLowerCase();}).filter(Boolean);
 var brain=((document.getElementById('cfg-brain')||{}).value||'').trim();
 var cfg={thresholds:th,roboflow_project:((document.getElementById('cfg-rf')||{}).value||'').trim(),harvest_queries:qraw,accept_vocab:araw,model_routing:{analysis_cluster:brain}};
 m.textContent='\\u23f3 saving\\u2026';b.disabled=true;
 try{var d=await (await fetch('/api/domain/config',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__',config:cfg})})).json();
  m.textContent=(d&&d.ok)?'\\u2705 saved':'\\u274c '+((d&&(d.detail||d.msg))||'failed');}
 catch(e){m.textContent='\\u274c '+e;}finally{b.disabled=false;}
}
async function addAgent(){
 var t=document.getElementById('ag-type').value,nm=document.getElementById('ag-name').value.trim(),m=document.getElementById('ag-msg');
 var mdl=(document.getElementById('ag-model')||{}).value||'auto';
 m.textContent='\\u23f3';
 try{var d=await (await fetch('/api/project/agent/add',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({project:'__DOM__',type:t,name:nm,model:mdl})})).json();
  if(d&&d.ok){m.textContent='\\u2705 added';setTimeout(function(){location.reload();},600);}else{m.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}}catch(e){m.textContent='\\u274c '+e;}
}
async function removeAgent(aid){
 if(!confirm('Remove this agent from the project?'))return;
 try{var d=await (await fetch('/api/project/agent/remove',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({project:'__DOM__',agent_id:aid})})).json();
  if(d&&d.ok){location.reload();}else{alert((d&&(d.detail||d.msg))||'failed');}}catch(e){alert(''+e);}
}
// v3.0.157: every agent type now fires a REAL action (no dead "scaffolded" alerts).
// Maps the agent role → an existing whitelisted cluster action / page.
var _AGENT_ACTION={
  collector:{action:'brain_harvest', label:'Collector \\u2014 data harvest'},
  filter:{action:'dinov2_curate_registry', label:'Filter \\u2014 DINOv2 quality curation'},
  labeler:{action:'sync_all_to_roboflow', label:'Labeler \\u2014 push to Roboflow for human labeling'}
};
function _runMsg(html,bg){var el=document.getElementById('run-msg');if(!el)return;el.style.display='block';el.style.background=bg||'#f1f5f9';el.innerHTML=html;}
async function runAgent(type){
 if(type==='trainer'){
   var t=document.getElementById('tr-go');
   if(t){t.scrollIntoView({behavior:'smooth',block:'center'});var m=document.getElementById('tr-msg');if(m)m.textContent='\\u2193 pick a dataset + epochs below, then Train';}
   else{_runMsg('Open the "Train a model" panel below to run training.');}
   return;
 }
 if(type==='evaluator'){
   var e=document.getElementById('ev-go');
   if(e){e.scrollIntoView({behavior:'smooth',block:'center'});var m=document.getElementById('tr-msg');if(m)m.textContent='\\u2193 pick a dataset below, then Evaluate (runs model.val on its val split)';}
   else{_runMsg('Open the "Train a model" panel below and click Evaluate.');}
   return;
 }
 var spec=_AGENT_ACTION[type];
 if(!spec){_runMsg('The "'+type+'" agent is a custom component \\u2014 no built-in run action. Configure it via the console.');return;}
 if(!confirm('Run '+spec.label+'? This launches a real job on the cluster (needs cluster access).'))return;
 _runMsg('\\u23f3 submitting '+spec.label+'\\u2026');
 try{
   var d=await (await fetch('/api/cluster_action/'+spec.action,{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__'})})).json();
   if(d&&(d.ok||d.job_id||/Submitted batch job/.test(d.stdout||d.msg||''))){
     var jid=(d.job_id||((d.stdout||d.msg||'').match(/Submitted batch job (\\d+)/)||[])[1]||'');
     _runMsg('\\u2705 '+spec.label+' submitted'+(jid?(' \\u2014 job '+jid):'')+'. Track it on the <a href="/console">console \\u2192</a>','#ecfdf5');
   }else{
     _runMsg('\\u274c '+((d&&(d.detail||d.msg||d.stderr))||'failed \\u2014 need cluster access?'),'#fef2f2');
   }
 }catch(e){_runMsg('\\u274c '+e,'#fef2f2');}
}
async function renameAgent(){
 var nm=prompt('New display name for this agent:');if(!nm||!nm.trim())return;
 var m=document.getElementById('mng-msg');m.textContent='\\u23f3';
 try{var d=await (await fetch('/api/agent/update',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__',display_name:nm.trim()})})).json();
  if(d&&d.ok){m.textContent='\\u2705 renamed';setTimeout(function(){location.reload();},700);}else{m.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}}catch(e){m.textContent='\\u274c '+e;}
}
function iconPicture(inp){
 var f=inp.files&&inp.files[0];if(!f)return;
 var m=document.getElementById('mng-msg');m.textContent='\\u23f3 uploading';
 var rd=new FileReader();rd.onload=async function(){
  try{var r=await fetch('/api/agent/icon_image',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__',image:rd.result})});var d=await r.json();
   if(r.ok&&d&&d.ok){m.textContent='\\u2705 icon picture saved';setTimeout(function(){location.reload();},700);}else{m.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}}catch(e){m.textContent='\\u274c '+e;}
  inp.value='';};
 rd.readAsDataURL(f);
}
async function removeIconPicture(){
 if(!confirm('Remove the icon picture? The emoji icon is shown again.'))return;
 var m=document.getElementById('mng-msg');m.textContent='\\u23f3';
 try{var r=await fetch('/api/agent/icon_image',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__',remove:true})});var d=await r.json();
  if(r.ok&&d&&d.ok){m.textContent='\\u2705 removed';setTimeout(function(){location.reload();},700);}else{m.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}}catch(e){m.textContent='\\u274c '+e;}
}
async function changeIcon(){
 var ic=prompt('Project icon: paste one emoji (e.g. \\ud83d\\udc15 or \\ud83e\\udd16). Leave empty for the default.',__ICON_JS__);if(ic===null)return;
 var m=document.getElementById('mng-msg');m.textContent='\\u23f3';
 try{var r=await fetch('/api/agent/update',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__',icon:ic.trim()})});var d=await r.json();
  if(r.ok&&d&&d.ok){m.textContent='\\u2705 icon saved';setTimeout(function(){location.reload();},700);}else{m.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}}catch(e){m.textContent='\\u274c '+e;}
}
async function editQueries(){
 var q=prompt('Seed search queries (comma-separated):');if(q===null)return;
 var m=document.getElementById('mng-msg');m.textContent='\\u23f3';
 try{var d=await (await fetch('/api/agent/update',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__',queries:q})})).json();
  if(d&&d.ok){m.textContent='\\u2705 saved';setTimeout(function(){location.reload();},700);}else{m.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}}catch(e){m.textContent='\\u274c '+e;}
}
async function deleteAgent(){
 var n=0;try{var u=await (await fetch('/api/dataset/uploads?domain=__DOM__',{credentials:'include'})).json();n=(u.uploads||[]).length;}catch(e){}
 var warn='Delete this agent? This permanently removes the agent';
 warn += n>0 ? (' AND its '+n+' uploaded dataset(s) — files, registry, and database records. This cannot be undone.') : '. This cannot be undone.';
 if(!confirm(warn))return;
 var m=document.getElementById('mng-msg');m.textContent='\\u23f3 deleting agent + data\\u2026';
 try{var d=await (await fetch('/api/agent/delete',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__'})})).json();
  if(d&&d.ok){m.textContent='\\u2705 deleted ('+(d.datasets_removed||0)+' datasets removed)';setTimeout(function(){location.href='/';},900);}else{m.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}}catch(e){m.textContent='\\u274c '+e;}
}
async function loadCap(){
 try{var d=await (await fetch('/api/domain/push_cap?domain=__DOM__',{credentials:'include'})).json();
  if(d&&d.ok){document.getElementById('cap').value=d.cap;}}catch(e){}
}
async function loadTrainDatasets(){
 try{
  var me=await (await fetch('/api/me',{credentials:'include'})).json();
  var sel=document.getElementById('tr-ds'),msg=document.getElementById('tr-msg'),go=document.getElementById('tr-go');
  if(me&&me.ok&&!me.can_use_cluster){go.disabled=true;sel.disabled=true;msg.textContent='\\u2139 training is admin/granted-only';return;}
  var d=await (await fetch('/api/dataset/uploads?domain=__DOM__',{credentials:'include'})).json();
  (d.uploads||[]).forEach(function(u){var o=document.createElement('option');o.value=u.slug;o.textContent=u.name+' ('+u.images+' imgs)';sel.appendChild(o);});
 }catch(e){}
}
async function submitTrain(){
 var sel=document.getElementById('tr-ds'),ep=document.getElementById('tr-ep'),msg=document.getElementById('tr-msg'),go=document.getElementById('tr-go');
 var slug=sel.value;if(!slug){msg.textContent='\\u26a0 choose a dataset';return;}
 var para=(document.getElementById('tr-para')||{}).value||'supervised';
 var msz=(document.getElementById('tr-model')||{}).value||'auto';
 if(!confirm('Stage "'+slug+'" to the cluster and submit a '+para+' GPU training job (model: '+msz+')?'))return;
 go.disabled=true;msg.textContent='\\u23f3 submitting\\u2026';
 try{var d=await (await fetch('/api/train/submit',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__',slug:slug,epochs:parseInt(ep.value||'20'),paradigm:para,model_size:msz})})).json();
  if(d&&d.pending&&d.submit_id){var r=await pollSubmit(d.submit_id,msg,'training');
    if(r&&r.ok&&r.jobtag){pollTrainResult('__DOM__',r.jobtag,msg);}}
  else{msg.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}}
 catch(e){msg.textContent='\\u274c '+e;}finally{go.disabled=false;}
}
// v3.0.192: after a train job lands, poll its metric + record the round's train step.
async function pollTrainResult(domain,jobtag,msg){
 for(var i=0;i<180;i++){
  await new Promise(function(r){setTimeout(r,10000);});
  var s;try{s=await (await fetch('/api/train/result?domain='+encodeURIComponent(domain)+'&jobtag='+encodeURIComponent(jobtag),{credentials:'include'})).json();}catch(e){continue;}
  if(s&&s.status==='done'){var m=s.metrics||{};var ks=Object.keys(m);
    msg.textContent='\\u2705 training done \\u2014 '+(ks.length?ks.map(function(k){return k+': '+m[k];}).join(', '):'no metric')+(s.model?(' ('+s.model+')'):'');
    if(typeof loadRounds==='function')loadRounds(); return;}
  msg.textContent='\\u23f3 training on the cluster\\u2026 metric pending ('+(i+1)+')';
 }
 msg.textContent='\\u23f3 training still running \\u2014 metric will appear on the round when done.';
}
// v3.0.177: submit is async — poll for the real job result so the button never hangs.
async function pollSubmit(sid,msg,label){
 for(var i=0;i<80;i++){
  await new Promise(function(r){setTimeout(r,2500);});
  var s;try{s=await (await fetch('/api/submit/status?id='+encodeURIComponent(sid),{credentials:'include'})).json();}catch(e){continue;}
  if(s.status==='done'){var r=s.result||{};msg.textContent=r.ok?('\\u2705 '+label+' job submitted \\u2014 '+(r.msg||'')+(r.task?(' ('+r.task+')'):'')):('\\u274c '+(r.error||r.msg||'failed'));if(typeof loadRounds==='function')loadRounds();return r;}
  if(s.status==='failed'){msg.textContent='\\u274c '+(s.error||'failed');return null;}
  msg.textContent='\\u23f3 staging data to the cluster + submitting\\u2026 ('+(i+1)+')';
 }
 msg.textContent='\\u23f3 still submitting \\u2014 check the console for the job.';
 return null;
}
// v3.0.190 (P4 part 2): after an eval job lands, poll its metrics and record them
// on the round (server-side writeback) — the compounding feedback loop closes here.
async function pollEvalResult(domain,jobtag,msg){
 for(var i=0;i<120;i++){
  await new Promise(function(r){setTimeout(r,10000);});
  var s;try{s=await (await fetch('/api/eval/result?domain='+encodeURIComponent(domain)+'&jobtag='+encodeURIComponent(jobtag),{credentials:'include'})).json();}catch(e){continue;}
  if(s&&s.status==='done'){var m=s.metrics||{};var ks=Object.keys(m);
    msg.textContent='\\u2705 eval done \\u2014 '+(ks.length?ks.map(function(k){return k+': '+m[k];}).join(', '):'no metrics')+(s.model?(' ('+s.model+')'):'');
    if(typeof loadRounds==='function')loadRounds(); return;}
  msg.textContent='\\u23f3 eval running on the cluster\\u2026 metrics pending ('+(i+1)+')';
 }
 msg.textContent='\\u23f3 eval still running \\u2014 metrics will appear on the round when done.';
}
async function submitEval(){
 var sel=document.getElementById('tr-ds'),msg=document.getElementById('tr-msg'),go=document.getElementById('ev-go');
 var slug=sel.value;if(!slug){msg.textContent='\\u26a0 choose a dataset to evaluate';return;}
 var msz=(document.getElementById('tr-model')||{}).value||'auto';
 if(!confirm('Evaluate on "'+slug+'" (runs model.val on its val split; model: '+msz+' \\u2014 auto uses this project\\u2019s latest trained model, else a baseline)?'))return;
 go.disabled=true;msg.textContent='\\u23f3 submitting eval\\u2026';
 try{var d=await (await fetch('/api/eval/submit',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__',slug:slug,model_size:msz})})).json();
  if(d&&d.pending&&d.submit_id){var r=await pollSubmit(d.submit_id,msg,'eval');
    if(r&&r.ok&&r.jobtag){pollEvalResult('__DOM__',r.jobtag,msg);}}
  else{msg.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}}
 catch(e){msg.textContent='\\u274c '+e;}finally{go.disabled=false;}
}
async function saveCap(){
 var el=document.getElementById('cap'),m=document.getElementById('cap-msg'),b=document.getElementById('cap-save');
 var cap=parseInt(el.value,10);if(!cap||cap<1){m.textContent='\\u26a0 enter a number';return;}
 b.disabled=true;m.textContent='\\u23f3 saving\\u2026';
 try{var d=await (await fetch('/api/domain/push_cap',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({domain:'__DOM__',cap:cap})})).json();
  if(d&&d.ok){el.value=d.cap;m.textContent='\\u2705 saved (cap '+d.cap+')';}else{m.textContent='\\u274c '+((d&&(d.detail||d.msg))||'failed');}
 }catch(e){m.textContent='\\u274c '+e;}finally{b.disabled=false;}
}
loadCap();
</script></body></html>''')
    page = page.replace("__DOM__", domain_id)
    try:
        _cur_icon = _clean_project_icon(d.get("icon"))
    except ValueError:
        _cur_icon = ""
    page = page.replace("__ICON_JS__", json.dumps(_cur_icon))
    return HTMLResponse(page)


@app.get("/console", response_class=HTMLResponse)
def console_page():
    """v3.0.66 — unified single-page command center.

    v3.0.100: moved from "/" to "/console". "/" is now the Agent Launcher
    (clean entry) and /agent/weed is the per-agent Mission Control. This page
    is preserved BYTE-FOR-BYTE as the advanced/classic console — all existing
    action buttons + logic intact (user: do NOT change functionality).

    User feedback 2026-05-31: previously / was a hub of card-links to
    other pages. User clicking those from github.io got 404 because
    github.io has no routes for subpaths. Plus they wanted everything
    'on ONE page'. Now / loads ALL pipeline state in panels with
    auto-refresh:

      - Top banner: live agent + registry + Roboflow + disk in one row
      - Action grid: every cluster_action button inline (no /control hop)
      - Live SLURM queue
      - Recent agent task log (from logs/agent_tasks/ via /api/recent_jobs)
      - Roboflow workspace state (from /api/roboflow_status)
      - CWD12 per-species snapshot

    Drill-down /classes /slugs /roboflow stay accessible from header nav."""
    return HTMLResponse('''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>🌱 Weed-detection — Framework Controller</title>
<style>
  body { font-family: -apple-system, "PingFang SC", sans-serif;
         max-width: 1400px; margin: 16px auto; padding: 1rem; color: #1a1a1d;
         background: #f2f3f7; }
  h1 { margin: 0 0 6px 0; font-size: 22px; }
  .sub { color: #666; margin-bottom: 22px; font-size: 14px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
          gap: 14px; margin-bottom: 22px; }
  .card { background: #fff; padding: 16px 18px; border-radius: 10px;
          box-shadow: 0 1px 3px rgba(0,0,0,0.06);
          text-decoration: none; color: inherit; transition: transform 0.1s; }
  .card:hover { transform: translateY(-2px);
                box-shadow: 0 4px 12px rgba(0,0,0,0.10); }
  .card .icon { font-size: 28px; margin-bottom: 8px; }
  .card .title { font-size: 16px; font-weight: 600; margin-bottom: 6px;
                 color: #06c; }
  .card .desc { font-size: 13px; color: #555; line-height: 1.45; }
  .card.new { border-left: 4px solid #38a169; }
  .card.old { border-left: 4px solid #888; }
  .card.api { border-left: 4px solid #06c; background: #f6f9ff; }
  .section-h { color: #555; font-size: 13px; text-transform: uppercase;
               letter-spacing: 0.5px; margin: 18px 0 8px 0; }
  .footer { color: #999; font-size: 12px; margin-top: 30px; text-align: center; }
  .live-banner { background: linear-gradient(90deg, #2a7 0%, #28a 100%);
                 color: #fff; padding: 10px 16px; border-radius: 8px;
                 margin-bottom: 14px; font-size: 13px;
                 display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
  .live-banner.idle { background: linear-gradient(90deg, #888 0%, #aaa 100%); }
  .live-banner .pulse { width: 8px; height: 8px; background: #fff;
                        border-radius: 50%; animation: pulse 1.5s infinite; }
  .live-banner.idle .pulse { animation: none; opacity: 0.5; }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }
  .live-banner a { color: #fff; text-decoration: underline; font-weight: 600; }
  /* v3.0.66 unified-controller styles */
  .stat-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
    gap:10px;margin-bottom:14px}
  .stat{background:#fff;border-radius:8px;padding:10px 14px;box-shadow:0 1px 3px rgba(0,0,0,.06)}
  .stat .l{font-size:11px;color:#888;text-transform:uppercase;letter-spacing:.5px}
  .stat .v{font-size:20px;font-weight:600;color:#000;margin-top:2px}
  .stat .v.green{color:#2a7} .stat .v.red{color:#c44}
  .panels{display:grid;grid-template-columns:1.4fr 1fr;gap:14px;margin-bottom:14px}
  @media (max-width:1100px){.panels{grid-template-columns:1fr}}
  .panel{background:#fff;border-radius:10px;padding:14px 16px;
    box-shadow:0 1px 3px rgba(0,0,0,.06);overflow:hidden}
  .panel h2{font-size:14px;margin:0 0 10px 0;color:#444;
    display:flex;align-items:center;justify-content:space-between}
  .panel h2 a{font-size:11px;color:#06c;text-decoration:none;font-weight:400}
  .actions{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:8px}
  .act{background:#f7f7f9;border:1px solid #e0e0e6;padding:8px 10px;border-radius:6px;
    cursor:pointer;font-size:12px;line-height:1.3;transition:all .12s;text-align:left;
    font-family:inherit;color:#222}
  .act:hover{background:#eef4ff;border-color:#06c}
  .act .nm{font-weight:600;color:#06c;font-size:13px}
  .act .ds{color:#666;margin-top:3px;font-size:11px}
  .ord{display:inline-block;min-width:16px;height:16px;line-height:16px;text-align:center;
       background:#0e7c66;color:#fff;border-radius:9px;font-size:10px;font-weight:700;
       margin-right:4px;padding:0 4px}
  .ord.alt{background:#fff;color:#94a3b8;border:1px solid #cbd5e1}
  .act-status{margin-right:3px;font-size:11px}
  .act.dangerous{background:#fff3f0}
  .act.dangerous .nm{color:#c44}
  .log{font-family:ui-monospace,monospace;font-size:11px;background:#fafafa;
    border:1px solid #eee;border-radius:6px;padding:8px;max-height:160px;overflow:auto;
    white-space:pre-wrap;word-break:break-all;color:#333}
  table{width:100%;border-collapse:collapse;font-size:12px}
  th{text-align:left;color:#888;font-weight:500;padding:4px 8px 4px 0;font-size:11px;text-transform:uppercase}
  td{padding:5px 8px 5px 0;border-top:1px solid #f0f0f0}
  td.r{text-align:right;font-variant-numeric:tabular-nums}
  .state-R{color:#2a7;font-weight:600}.state-PD{color:#c70}.state-CD{color:#06c}
  .nav{display:flex;gap:10px;font-size:13px;margin-bottom:12px;flex-wrap:wrap}
  .nav a{color:#06c;text-decoration:none;padding:4px 10px;border-radius:5px;background:#fff}
  .navhelp{color:#16a34a;font-size:11px;font-weight:700;cursor:help;position:relative;
           border:1px solid #bbf7d0;border-radius:50%;padding:0 4px;margin-left:2px;
           background:#f0fdf4}
  .navhelp:hover::after{content:attr(data-tip);position:absolute;left:0;top:150%;
           width:320px;max-width:80vw;white-space:normal;text-align:left;
           background:#0f172a;color:#fff;font-size:12px;font-weight:400;line-height:1.55;
           padding:9px 11px;border-radius:7px;box-shadow:0 6px 20px rgba(0,0,0,.3);
           z-index:1000;pointer-events:none}
  .navhelp:hover::before{content:"";position:absolute;left:8px;top:135%;
           border:6px solid transparent;border-bottom-color:#0f172a;z-index:1000}
  .nav a:hover{background:#eef4ff}
  .live-banner{background:linear-gradient(90deg,#2a7 0%,#28a 100%);color:#fff;
    padding:10px 16px;border-radius:8px;margin-bottom:14px;font-size:13px;
    display:flex;align-items:center;gap:14px;flex-wrap:wrap}
  .live-banner.idle{background:linear-gradient(90deg,#888 0%,#aaa 100%)}
  .live-banner .pulse{width:8px;height:8px;background:#fff;border-radius:50%;
    animation:pulse 1.5s infinite}
  .live-banner.idle .pulse{animation:none;opacity:.5}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}

  /* ============================================================
     v3.0.72 (2026-06-01) — Phase E polish, additive overrides.
     Goal: 'super clean, professional + slick' single-page controller. Keeps
     the same selectors so existing JS works, just upgrades visuals.
  ============================================================ */
  body{background:linear-gradient(180deg,#f6f8fb 0%,#e9eef6 100%) !important;
       min-height:100vh;max-width:none !important;margin:0 !important;padding:0 !important}
  .body-inner{max-width:1400px;margin:0 auto;padding:1rem}
  /* Hero banner replaces plain h1 */
  .hero-bar{background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%);
            color:#fff;padding:1.6rem 2rem 1.4rem;
            box-shadow:0 4px 30px rgba(0,0,0,.15);margin-bottom:0;
            display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem}
  .hero-bar h1{margin:0;color:#fff;font-size:1.75rem;font-weight:700;letter-spacing:-.5px}
  .hero-bar h1 span.v{color:#7dd3c0 !important;font-size:.85rem;font-weight:500;
        background:rgba(125,211,192,.15);padding:.2rem .55rem;border-radius:4px;
        margin-left:.5rem;letter-spacing:.5px}
  .hero-bar .live-indicator{display:inline-flex;align-items:center;gap:.5rem;
        background:rgba(255,255,255,.08);padding:.4rem .9rem;border-radius:20px;font-size:.85rem;color:#9aa5b8}
  .hero-bar .live-indicator .dot{width:8px;height:8px;background:#0a9b7a;
        border-radius:50%;box-shadow:0 0 8px rgba(10,155,122,.5);animation:pulse 1.8s infinite}
  /* Pill nav style */
  .nav{justify-content:center !important;padding:.6rem .8rem !important;
       background:transparent !important;border:none !important;margin-top:.8rem !important}
  .nav a{background:#fff !important;border:1px solid #e2e8f0 !important;
         padding:.4rem .85rem !important;border-radius:18px !important;
         color:#0e7c66 !important;font-weight:500 !important;font-size:13px !important;
         transition:all .15s !important;text-decoration:none !important}
  .nav a:hover{background:#0e7c66 !important;color:#fff !important;
               border-color:#0e7c66 !important;transform:translateY(-1px);
               box-shadow:0 4px 8px rgba(14,124,102,.2) !important}
  /* Stat cards with accent gradient on hover */
  .stat{transition:transform .12s,box-shadow .12s,border-color .12s;
        border-left:3px solid transparent;background:#fff !important;
        box-shadow:0 1px 4px rgba(0,0,0,.05) !important}
  .stat:hover{transform:translateY(-2px);box-shadow:0 6px 16px rgba(0,0,0,.08) !important;
              border-left-color:#0e7c66}
  .stat .v{font-family:ui-monospace,Menlo,monospace !important;font-size:24px !important;
           color:#0f172a !important;font-weight:700 !important;letter-spacing:-.5px}
  .stat .v.green{color:#0e7c66 !important}
  /* Panels: deeper shadow + rounded edges */
  .panel{background:#fff !important;border-radius:14px !important;
         box-shadow:0 2px 8px rgba(15,23,42,.05),0 1px 3px rgba(15,23,42,.04) !important;
         border:1px solid #f0f4f8}
  .panel h2{font-size:15px !important;color:#0f172a !important;
            font-weight:600 !important;border-bottom:1px solid #f0f4f8;
            padding-bottom:.5rem !important;margin-bottom:.8rem !important}
  .panel h2 a{color:#0e7c66 !important;font-weight:500 !important}
  /* Action buttons: brighter on hover, gradient on dangerous */
  .act{border-radius:8px !important;transition:all .15s !important;
       border:1px solid #e2e8f0 !important;background:#f7f9fc !important}
  .act:hover{background:#fff !important;border-color:#0e7c66 !important;
             box-shadow:0 4px 12px rgba(14,124,102,.12) !important;
             transform:translateY(-1px)}
  .act .nm{color:#0e7c66 !important;font-weight:600 !important}
  .act.dangerous{background:linear-gradient(135deg,#fff5f5 0%,#fee 100%) !important;
                 border-color:#fecaca !important}
  .act.dangerous .nm{color:#c53030 !important}
  /* Live banner deeper gradient */
  .live-banner{background:linear-gradient(135deg,#0e7c66 0%,#0a9b7a 100%) !important;
               box-shadow:0 4px 12px rgba(14,124,102,.25) !important;
               border-radius:10px !important}
  .live-banner.idle{background:linear-gradient(135deg,#64748b 0%,#94a3b8 100%) !important;
                    box-shadow:0 4px 12px rgba(100,116,139,.2) !important}
  /* SLURM state badges */
  .state-R{background:#f0fff4 !important;color:#0e7c66 !important;
           padding:1px 7px !important;border-radius:4px !important;
           font-size:11px !important;font-weight:600 !important}
  .state-PD{background:#fff8e0 !important;color:#c70 !important;
            padding:1px 7px !important;border-radius:4px !important;
            font-size:11px !important;font-weight:600 !important}
  /* Smooth fade-in for table updates */
  table tbody tr{transition:background-color .2s}
  /* Log block monospace polish */
  .log{font-size:12px !important;border-radius:8px !important;
       background:#0f172a !important;color:#7dd3c0 !important;
       border:1px solid #1e293b !important;padding:12px !important}
  /* Footer */
  .footer{padding:1.5rem 1rem 2rem;text-align:center;font-size:12px;color:#94a3b8}
  .footer a{color:#0e7c66 !important;text-decoration:none;margin:0 .35rem}
  /* Hover ripple on stats and panels */
  .panel,.stat{will-change:transform,box-shadow}
  /* Count-up animation hook */
  .stat .v.flash{animation:flash .4s ease-out}
  @keyframes flash{0%{transform:scale(1)}50%{transform:scale(1.08);color:#0a9b7a !important}100%{transform:scale(1)}}
</style>
</head><body>
<div class="hero-bar">
  <h1>🌱 Weed-detection framework controller <span class="v">v3.0.79 · Mongo Phase 1</span></h1>
  <div class="live-indicator"><span class="dot"></span> auto-refresh ON</div>
</div>
<div class="body-inner">
<div class="nav">
  <a href="/">🏠 hub <span class="navhelp" data-tip="Home command center. Stat cards (slugs/images/Roboflow/storage backend) + 27 agent action buttons + live SLURM queue + Roboflow panel + per-species pipeline stats, all auto-refreshing. The entry page for every operation.">ⓘ</span></a>
  <a href="/manual" style="background:linear-gradient(135deg,#fef3c7,#fde68a) !important;color:#c70 !important;border-color:#fbbf24 !important;font-weight:600 !important">📖 manual <span class="navhelp" data-tip="Manual page. Dual-agent architecture diagram + the full 8-stage data pipeline + what each button does + current real progress + an honest data status (e.g. 8/12 species missing training data). Docs for new users and the professor.">ⓘ</span></a>
  <a href="/rounds" style="background:linear-gradient(135deg,#dbeafe,#bfdbfe) !important;color:#1d4ed8 !important;border-color:#60a5fa !important;font-weight:600 !important">🔄 rounds <span class="navhelp" data-tip="Review by harvest round. Each harvest round = a versioned data snapshot; the round's datasets are grouped by class name / bbox status, and you triage each one with ✓ keep / ✗ delete / 🔄 relabel. Humans promote good data to gold.">ⓘ</span></a>
  <a href="/classes">📋 classes <span class="navhelp" data-tip="Weed class browser. One card per class name + real image thumbnails; filter & search by topic (weed/disease/pest/crop); click a card for detail to see all images of the class, change its topic, or mark images as exemplars. The only page where you review images.">ⓘ</span></a>
  <a href="/slugs">📦 slugs <span class="navhelp" data-tip="Dataset-level cleanup. One row per dataset (slug) showing class names / image count / status; mark ✓ keep / ✗ junk / 🤔 unsure for whole-dataset triage. ✗ datasets are hidden from /classes and excluded from training. Faster than per-image review.">ⓘ</span></a>
  <a href="/roboflow">📊 roboflow <span class="navhelp" data-tip="Our Roboflow project status (shows only our 4: cwd12 gold + agent v1/v2/v3; unrelated old projects filtered out). Images/boxes/classes per project + a link to Roboflow to draw boxes for precise labeling.">ⓘ</span></a>
  <a href="/annotate">🏷️ annotate <span class="navhelp" data-tip="Labeling guide: for each collected dataset → whether its classes are real names / numeric placeholders / generic / CWD12, and how to label it (just verify / re-upload with names / judge species per box / label each image). Answers 'how do I label this messy data, and what's in v2/v3/v4'.">ⓘ</span></a>
  <a href="/labeling">🎯 labeling <span class="navhelp" data-tip="Labeling console (the professor's human-in-the-loop): for each dataset you decide how many images to push to Roboflow for human labeling (agent recommends a sample) → label → export back to the cluster → delete to save quota → push more. Mongo tracks counts (collected / agent-labeled / human-labeled / human-verified) + history.">ⓘ</span></a>
  <a href="/api/cluster_status">📥 JSON <span class="navhelp" data-tip="Raw status API (machine-readable JSON) that the dashboard panels poll: job queue, registry stats, ollama, verdict counts, etc. For developer debugging; not needed in normal use.">ⓘ</span></a>
</div>

<div class="live-banner idle" id="live-banner">
  <span class="pulse"></span>
  <span id="live-banner-text">loading status…</span>
</div>

<!-- ───── STAT ROW ───── -->
<div class="stat-row">
  <div class="stat"><div class="l">📦 Registry slugs</div><div class="v" id="stat-slugs">…</div></div>
  <div class="stat"><div class="l">⬇️ Downloaded</div><div class="v green" id="stat-downloaded">…</div></div>
  <div class="stat"><div class="l">🖼️ Total images</div><div class="v" id="stat-imgs">…</div></div>
  <div class="stat"><div class="l">🏷️ Topic overrides</div><div class="v" id="stat-topic">…</div></div>
  <div class="stat"><div class="l">📡 Roboflow imgs</div><div class="v green" id="stat-rf-imgs">…</div></div>
  <div class="stat"><div class="l">📐 Roboflow boxes</div><div class="v green" id="stat-rf-boxes">…</div></div>
  <div class="stat" title="MongoDB migration Phase 1 — is tools.db serving from Mongo or the JSON fallback?">
    <div class="l">🗄️ Storage backend</div>
    <div class="v" id="stat-db-backend">…</div>
    <div class="l" id="stat-db-detail" style="margin-top:2px;font-size:.7rem">…</div>
  </div>
</div>

<!-- ───── ACTIONS ───── -->
<div class="panel" style="margin-bottom:14px">
  <h2>🤖 Agent actions <span><a href="/control">/control full controls →</a></span></h2>
  <div style="font-size:11px;color:#666;margin:-4px 0 8px;line-height:1.7">
    <span class="ord">1</span> green = <b>recommended order</b> (click by number) ·
    <span class="ord alt">1</span> gray = alternatives/variants ·
    <b>no number</b> = tools · <b>④</b> = human (draw boxes in Roboflow) ·
    status ⏳ running ✅ success ❌ failed
  </div>
  <div class="actions" id="actions">loading…</div>
  <h2 style="margin-top:10px">📜 last action output</h2>
  <div class="log" id="action-log">click an action above to fire it</div>
</div>

<!-- ───── PANELS: SLURM | Roboflow ───── -->
<div class="panels">
  <div class="panel">
    <h2>📋 SLURM queue <span id="squeue-time">…</span></h2>
    <table>
      <thead><tr><th>jobid</th><th>name</th><th>st</th><th>time</th><th>reason</th></tr></thead>
      <tbody id="squeue-body"><tr><td colspan="5" style="color:#888">loading…</td></tr></tbody>
    </table>
  </div>
  <div class="panel">
    <h2>📡 Roboflow workspace <span><a href="/roboflow">details →</a></span></h2>
    <div id="rf-summary">loading…</div>
  </div>
</div>

<div class="panel" style="margin-bottom:14px">
  <h2>🌿 CWD12 species snapshot (Roboflow boxes per class)</h2>
  <div id="cwd12-row" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px">loading…</div>
</div>

<!-- v3.0.72 Phase D — per-species pipeline stats panel -->
<div class="panel" style="margin-bottom:14px">
  <h2>📊 Per-species pipeline state <span><a href="/api/per_species_stats">JSON →</a></span></h2>
  <div style="font-size:11px;color:#888;margin-bottom:6px">
    auto-refresh every 30s · gold = Roboflow cwd12 verified · auto = downloaded with YOLO labels ·
    unlabeled = single-class slug with no label files · owl = OWL red proposals · exemplars = object_bank samples
  </div>
  <div id="per-species" style="overflow-x:auto">loading…</div>
</div>

<div class="panel">
  <h2>🐛 Recent agent task runs <span><a href="/api/recent_jobs">JSON →</a></span></h2>
  <div id="recent-jobs">loading…</div>
</div>

<script>
function fmtN(n){return (n==null)?'?':n.toLocaleString()}

async function loadStatus(){
  try{
    const d = await (await fetch('/api/cluster_status')).json();
    const reg = d.registry || {};
    document.getElementById('stat-slugs').textContent = fmtN(reg.n_slugs);
    document.getElementById('stat-downloaded').textContent = fmtN(reg.n_downloaded);
    document.getElementById('stat-imgs').textContent = fmtN(reg.total_imgs);
    document.getElementById('stat-topic').textContent = fmtN(d.n_topic_overrides);
    // live banner
    const jobs = d.jobs || [];
    const agentJob = jobs.find(j => j.state==='RUNNING' &&
      !['v3030_dS'].includes(j.name||''));
    const banner = document.getElementById('live-banner');
    const txt = document.getElementById('live-banner-text');
    if(agentJob){
      banner.classList.remove('idle');
      txt.innerHTML = `🤖 <strong>${agentJob.name}</strong> RUNNING (${agentJob.time}) on ${agentJob.nodelist||'?'}`;
    }else{
      banner.classList.add('idle');
      txt.innerHTML = `💤 idle (no agent jobs) — registry ${reg.n_downloaded}/${reg.n_slugs} downloaded`;
    }
    // squeue table
    const tb = document.getElementById('squeue-body');
    if(!jobs.length){
      tb.innerHTML = '<tr><td colspan="5" style="color:#888">empty</td></tr>';
    }else{
      tb.innerHTML = jobs.map(j =>
        `<tr><td>${j.jobid}</td><td>${j.name||'?'}</td>`
        +`<td class="state-${j.state||'?'}">${j.state||'?'}</td>`
        +`<td>${j.time||'?'}</td><td>${j.nodelist||'?'}</td></tr>`).join('');
    }
    document.getElementById('squeue-time').textContent =
      new Date().toLocaleTimeString();
  }catch(e){
    document.getElementById('live-banner-text').innerHTML = 'cluster_status err: ' + e;
  }
}

// v3.0.96: canonical pipeline. Each action → {n: step label, k: 'p'(primary,
// green = the recommended one button for that step) | 'a'(alt/variant, gray)}.
// Sub-steps use letters (5a→5b→5c, 7a→7b). Utilities have no entry. Step ④ is
// human (Roboflow labeling) — no button. See /manual.
const ACTION_ORDER = {
  brain_harvest:{n:'1',k:'p'},            // ① collect (primary)
  start_new_round:{n:'1',k:'a'},          //   variant: just create round/RF project
  harvest_full_round_e2e:{n:'1·3',k:'a'}, //   variant: one-click collect+sync
  audit_registry_garbage:{n:'2',k:'p'},   // ② clean (dry-run primary)
  audit_registry_garbage_APPLY:{n:'2',k:'a'}, //   variant: actually delete
  build_buckets:{n:'2',k:'a'},            //   variant: bucket audit
  sync_newest_slugs:{n:'3',k:'p'},        // ③ upload to Roboflow (primary)
  sync_all_to_roboflow:{n:'3',k:'a'},
  roboflow_sync_cwd12_v1:{n:'3',k:'a'},
  roboflow_sync_agent_v1:{n:'3',k:'a'},
  roboflow_move_agent_to_folder:{n:'3',k:'a'},
  export_owl_exemplars:{n:'5a',k:'p'},    // ⑤ OWL auto-label (3 sub-steps)
  owl_preannotate_one:{n:'5b',k:'p'},
  owl_upload_proposals:{n:'5c',k:'p'},
  dinov2_curate_registry:{n:'6',k:'p'},   // ⑥ DINOv2 quality (primary)
  dinov2_filter_round_1:{n:'6',k:'a'},
  dinov2_route_classes:{n:'6',k:'a'},
  roboflow_generate_versions:{n:'7a',k:'p'}, // ⑦ pull back (2 sub-steps)
  roboflow_download_merge:{n:'7b',k:'p'},
  train_yolo_round_1:{n:'8',k:'p'},       // ⑧ train
};
function ordBadge(k){
  const e = ACTION_ORDER[k];
  if(!e) return '';
  return `<span class="ord${e.k==='a'?' alt':''}">${e.n}</span>`;
}
function stSpan(k){ return `<span class="act-status" data-st-for="${k}"></span>`; }

async function loadActions(){
  try{
    const acts = await (await fetch('/api/cluster_actions')).json();
    const html = Object.entries(acts).map(([k,v]) => {
      const danger = k.includes('restart') || k.includes('download_known') ? ' dangerous' : '';
      const label = (v.label||'').slice(0,90);
      // v3.0.68: brain_harvest gets an inline form (time / strict / max_new)
      if(k === 'brain_harvest'){
        return `<div class="act" data-action="brain_harvest" style="background:#fff8e0;border-color:#c70;padding:10px">
          <div class="nm" style="color:#c70">${ordBadge('brain_harvest')}${stSpan('brain_harvest')}🧠 brain_harvest</div>
          <div class="ds" style="margin-bottom:6px">${label}</div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;font-size:11px;color:#444;align-items:center">
            <label>Duration:
              <select id="bh-time" style="font-size:11px">
                <option value="1">1h</option>
                <option value="2">2h</option>
                <option value="4" selected>4h</option>
                <option value="6">6h</option>
              </select>
            </label>
            <label>max_new:
              <input id="bh-maxnew" type="number" value="5" min="1" max="50" style="width:48px;font-size:11px">
            </label>
            <label style="display:flex;align-items:center;gap:3px">
              <input id="bh-strict" type="checkbox" checked> strict weed/crop
            </label>
            <button onclick="triggerBrain()" style="background:#c70;color:#fff;border:0;padding:4px 10px;border-radius:4px;cursor:pointer;font-size:11px">▶ run</button>
          </div></div>`;
      }
      return `<button class="act${danger}" data-action="${k}" onclick="trigger('${k}')">
                <div class="nm">${ordBadge(k)}${stSpan(k)}${k}</div><div class="ds">${label}</div></button>`;
    }).join('');
    document.getElementById('actions').innerHTML = html;
    loadActionStatus();  // paint real per-button status right after render
  }catch(e){
    document.getElementById('actions').innerHTML = 'actions err: ' + e;
  }
}

async function trigger(name, body){
  if(name === 'restart_dashboard' &&
     !confirm('Restart dashboard? This page will reconnect in ~90s (github.io auto-redirects to the new URL).')) return;
  const log = document.getElementById('action-log');
  // v3.0.99.47: per-button feedback so SSH-backed actions (2-5s) never feel "hung".
  const btn = document.querySelector('[data-action="'+name+'"]');
  let orig = null;
  if(btn && !btn.dataset.busy){
    orig = btn.textContent; btn.dataset.busy='1';
    btn.disabled = true; btn.style.opacity='0.6'; btn.textContent='⏳ Running…';
  }
  log.textContent = `→ triggering ${name} …`;
  try{ log.scrollIntoView({behavior:'smooth', block:'nearest'}); }catch(e){}
  const restore = (mark)=>{ if(btn && orig!==null){ btn.textContent=mark+orig;
    setTimeout(()=>{ btn.textContent=orig; btn.disabled=false; btn.style.opacity='';
      delete btn.dataset.busy; }, 2500); } };
  try{
    const opts = {method:'POST'};
    if(body){
      opts.headers = {'Content-Type':'application/json'};
      opts.body = JSON.stringify(body);
    }
    const r = await fetch('/api/cluster_action/' + name, opts);
    const d = await r.json();
    log.textContent = JSON.stringify(d, null, 2);
    restore(d && d.ok===false ? '❌ ' : '✅ ');
    if(name !== 'restart_dashboard') loadStatus();
  }catch(e){ log.textContent = 'error: ' + e; restore('❌ '); }
}

// v3.0.68: brain_harvest form-driven trigger
async function triggerBrain(){
  const body = {
    time_h: parseInt(document.getElementById('bh-time').value, 10),
    max_new: parseInt(document.getElementById('bh-maxnew').value, 10),
    strict: document.getElementById('bh-strict').checked,
  };
  return trigger('brain_harvest', body);
}

async function loadRoboflow(){
  try{
    const d = await (await fetch('/api/roboflow_status')).json();
    if(!d.ok){
      document.getElementById('rf-summary').innerHTML =
        '<span style="color:#c44">RF err: '+d.error+'</span>';
      return;
    }
    const master = d.projects.find(p => p.role === 'cwd12_master');
    if(master){
      document.getElementById('stat-rf-imgs').textContent = fmtN(master.images);
      document.getElementById('stat-rf-boxes').textContent = fmtN(master.boxes_total);
    }
    let html = `<div style="font-size:12px;color:#666;margin-bottom:8px">`
      +`workspace <code>${d.workspace}</code> · ${d.n_projects} projects (weed_crop_agent_dataset)</div>`;
    if(master){
      const ann = master.annotated||0, tot = master.total||0;
      const annPct = Math.max(0,Math.min(100,master.annotated_pct||0));
      html += `<div style="background:#f4faf4;border-left:3px solid #38a169;padding:8px 12px;border-radius:4px;font-size:13px">`
        + `<strong>${master.slug}</strong> (main project)<br>`
        + `📐 ${master.n_classes} classes · 📦 ${master.boxes_total} boxes<br>`
        + `🏷️ annotated ${ann}/${tot} (${annPct}%) · ⏳ ${master.pending||0} pending · 🗂️ ${master.versions} versions`
        + `</div>`;
    }
    // v3.0.91: list ALL our projects (incl. agent v1/v2/v3) so the folder's
    // contents are visible — unrelated workspace projects are already filtered.
    const roleLbl = {cwd12_master:'🥇 gold', agent:'🤖 agent', cwd12_species:'species', other:''};
    html += `<div style="margin-top:8px;font-size:12px">`
      + d.projects.map(p => `<div style="display:flex;justify-content:space-between;`
        + `padding:4px 8px;border-bottom:1px solid #f0f0f0">`
        + `<span>${p.error?'⚠️ ':''}<strong>${p.slug}</strong> `
        + `<span style="color:#999">${roleLbl[p.role]||''}</span></span>`
        + `<span style="color:#666">${p.error?p.error:('📷 '+(p.images||0)+' · 📦 '+(p.boxes_total||0)+' boxes')}</span>`
        + `</div>`).join('')
      + `</div>`;
    // CWD12 per-class breakdown
    if(master && master.boxes_per_class){
      // v3.60.0: tiles are the cwd12 species; the gold project still names
      // them with the legacy labels, shown second.
      const cwd12 = d.cwd12_species || [];
      const perSp = {};
      for(const c of (master.class_labels||[])){
        if(c.species) perSp[c.species] = (perSp[c.species]||0) + (c.count||0);
      }
      const max = Math.max(...Object.values(perSp).concat([1]));
      const cwd12html = cwd12.map(row => {
        const n = perSp[row.key]||0; const pct = (100*n/max).toFixed(0);
        return `<div style="background:#fff;border:1px solid #eee;border-radius:6px;padding:6px 10px;font-size:11px">
                  <div style="font-weight:600">${row.common}</div>
                  <div style="color:#999">Roboflow label: ${row.legacy}</div>
                  <div style="color:#666">${n} boxes</div>
                  <div style="background:#e0e0e6;height:4px;border-radius:2px;margin-top:4px">
                    <div style="background:#38a169;width:${pct}%;height:100%;border-radius:2px"></div>
                  </div>
                </div>`;
      }).join('');
      document.getElementById('cwd12-row').innerHTML = cwd12html;
    }
    document.getElementById('rf-summary').innerHTML = html;
  }catch(e){
    document.getElementById('rf-summary').innerHTML = 'RF err: ' + e;
  }
}

async function loadRecentJobs(){
  try{
    const d = await (await fetch('/api/recent_jobs?n=12')).json();
    const jobs = d.jobs || [];
    if(!jobs.length){
      document.getElementById('recent-jobs').innerHTML =
        '<div style="color:#888;font-size:12px">no jobs yet</div>';
      return;
    }
    document.getElementById('recent-jobs').innerHTML =
      '<table><thead><tr><th>jobid</th><th>name</th><th>finished</th><th class="r">size</th><th>log</th></tr></thead><tbody>'
      + jobs.map(j =>
        `<tr><td>${j.jobid}</td><td>${j.name}</td><td>${j.mtime_h}</td>`
        +`<td class="r">${(j.size/1024).toFixed(1)} KB</td>`
        +`<td><a href="/api/job_log/${j.jobid}?tail=200" target="_blank">📜</a></td></tr>`).join('')
      + '</tbody></table>';
  }catch(e){
    document.getElementById('recent-jobs').innerHTML = 'recent-jobs err: ' + e;
  }
}

// v3.0.72 Phase D — per-species pipeline state
async function loadPerSpecies(){
  try {
    const r = await fetch('/api/per_species_stats');
    const d = await r.json();
    const per = d.per_species || {};
    const totals = d.totals || {};
    // v3.60.0: rows are the cwd12 species, in cwd12 id order, from the API
    const cwd12 = (d.species || []).map(r => r.key);
    const common = {};
    for(const r of (d.species || [])) common[r.key] = r.common;
    // Find max for bar scaling
    const allVals = [];
    for(const sp of cwd12){
      const r = per[sp] || {};
      allVals.push(r.gold||0, r.auto||0, r.unlabeled||0, r.owl||0);
    }
    const maxVal = Math.max(...allVals, 1);
    const bar = (v,color) => {
      const pct = (100*v/maxVal).toFixed(1);
      return `<div style="display:flex;align-items:center;gap:4px">
        <span style="min-width:32px;font-variant-numeric:tabular-nums;font-size:11px;color:#333">${v}</span>
        <div style="flex:1;background:#eef2f6;height:5px;border-radius:3px;min-width:24px">
          <div style="background:${color};width:${pct}%;height:100%;border-radius:3px"></div>
        </div></div>`;
    };
    let html = '<table style="width:100%;border-collapse:collapse;font-size:12px">';
    html += '<thead><tr style="background:#f7f9fc;color:#555">'
         + '<th style="text-align:left;padding:6px 10px;font-weight:600">Species</th>'
         + '<th style="text-align:left;padding:6px 10px;font-weight:600">🟢 gold</th>'
         + '<th style="text-align:left;padding:6px 10px;font-weight:600">⚙️ auto-on-download</th>'
         + '<th style="text-align:left;padding:6px 10px;font-weight:600">⚪ unlabeled</th>'
         + '<th style="text-align:left;padding:6px 10px;font-weight:600">🎯 OWL proposed</th>'
         + '<th style="text-align:left;padding:6px 10px;font-weight:600">🧬 exemplars</th>'
         + '</tr></thead><tbody>';
    for(const sp of cwd12){
      const r = per[sp] || {gold:0,auto:0,unlabeled:0,owl:0,exemplars:0};
      html += `<tr style="border-top:1px solid #eee">
        <td style="padding:5px 10px;font-weight:600;color:#333">${common[sp]||sp}</td>
        <td style="padding:5px 10px">${bar(r.gold||0,'#38a169')}</td>
        <td style="padding:5px 10px">${bar(r.auto||0,'#3b82f6')}</td>
        <td style="padding:5px 10px">${bar(r.unlabeled||0,'#9ca3af')}</td>
        <td style="padding:5px 10px">${bar(r.owl||0,'#ef4444')}</td>
        <td style="padding:5px 10px">${bar(r.exemplars||0,'#a855f7')}</td>
      </tr>`;
    }
    html += `<tr style="background:#f7f9fc;font-weight:700;border-top:2px solid #ddd">
      <td style="padding:6px 10px">Total</td>
      <td style="padding:6px 10px;color:#38a169">${totals.gold||0}</td>
      <td style="padding:6px 10px;color:#3b82f6">${totals.auto||0}</td>
      <td style="padding:6px 10px;color:#888">${totals.unlabeled||0}</td>
      <td style="padding:6px 10px;color:#ef4444">${totals.owl||0}</td>
      <td style="padding:6px 10px;color:#a855f7">${totals.exemplars||0}</td>
    </tr>`;
    html += '</tbody></table>';
    document.getElementById('per-species').innerHTML = html;
  } catch(e){
    document.getElementById('per-species').innerHTML =
      '<span style="color:#c44">per_species err: '+e+'</span>';
  }
}

// v3.0.79 — MongoDB Phase 1 storage-backend card
async function loadDbStatus(){
  const elB = document.getElementById('stat-db-backend');
  const elD = document.getElementById('stat-db-detail');
  if(!elB) return;
  try {
    const r = await fetch('/api/db_status');
    const d = await r.json();
    if(d.available){
      elB.innerHTML = '<span style="color:#16a34a">🟢 Mongo</span>';
      const c = d.counts || {};
      elD.textContent = `${d.registry_datasets??c.slugs??0} slugs · ${c.classes??0} classes`;
      elD.title = d.url || '';
    } else {
      elB.innerHTML = '<span style="color:#d97706">🟡 JSON</span>';
      elD.textContent = `${d.registry_datasets??0} slugs (fallback)`;
      elD.title = d.error || 'mongo unavailable';
    }
  } catch(e){
    elB.innerHTML = '<span style="color:#c44">err</span>';
    elD.textContent = String(e).slice(0,40);
  }
}

// v3.0.95: paint each action button with its REAL last-run status (from P0
// /api/action_history): ⏳ running / ✅ succeeded / ❌ failed / 🚀 launched.
async function loadActionStatus(){
  try{
    const d = await (await fetch('/api/action_history?n=80')).json();
    const latest = {};
    for(const ev of (d.history||[])){ if(ev.action) latest[ev.action] = ev.status || 'unknown'; }
    const icon = {succeeded:'✅', running:'⏳', failed:'❌', launched:'🚀', unknown:''};
    document.querySelectorAll('.act-status').forEach(el=>{
      const a = el.dataset.stFor; const st = latest[a];
      el.textContent = st ? (icon[st]||'') : '';
      el.title = st ? ('Last run: '+st) : 'never run';
    });
  }catch(e){}
}

// Initial load + poll
loadStatus(); loadActions(); loadRoboflow(); loadRecentJobs(); loadPerSpecies(); loadDbStatus();
setInterval(loadStatus, 6000);
setInterval(loadRecentJobs, 15000);
setInterval(loadRoboflow, 60000);
setInterval(loadPerSpecies, 30000);
setInterval(loadDbStatus, 20000);
setInterval(loadActionStatus, 12000);
</script>

</div><!-- /.body-inner -->
<div class="footer">
  <div style="margin-bottom:.4rem">
    v3.0.72 · all panels auto-refresh · 📖 see
    <a href="/manual">/manual</a> for the full pipeline guide
  </div>
  <div style="opacity:.7">
    Legacy:
    <a href="/dashboard/index.html">stats</a> ·
    <a href="/dashboard/datasets.html">datasets</a> ·
    <a href="/dashboard/categories.html">categories</a> ·
    <a href="/dashboard/progress.html">progress</a>
    &nbsp;|&nbsp; API:
    <a href="/api/state">state</a> ·
    <a href="/api/per_species_stats">per_species_stats</a> ·
    <a href="/api/exemplars_export">exemplars</a> ·
    <a href="/api/slug_verdicts">verdicts</a> ·
    <a href="/healthz">healthz</a>
  </div>
</div>
</body></html>''')


@app.get("/dashboard/{page}")
def dashboard_page(page: str):
    if not re.match(r"^[A-Za-z0-9_.-]+$", page):
        raise HTTPException(400, "bad page name")
    fp = DOCS_DIR / page
    if not fp.is_file():
        # try regenerate on the fly
        try:
            from weed_optimizer_framework.tools.dashboard_generator import (
                build_index, build_datasets, build_categories, build_progress,
            )
            state = get_state()
            mapping = {
                "index.html":      ("Home",  build_index),
                "datasets.html":   ("Datasets", build_datasets),
                "categories.html": ("Categories", build_categories),
                "progress.html":   ("Progress", build_progress),
            }
            if page in mapping:
                _, fn = mapping[page]
                html = fn(state)
                # Rewrite static image links to /api/sample/{slug}/{file}
                html = html.replace('src="samples/', 'src="/api/sample/')
                html = html.replace('href="samples/', 'href="/api/sample/')
                return HTMLResponse(html)
        except Exception as e:
            log.error(f"page regen failed: {e}")
        raise HTTPException(404, f"page not found: {page}")
    text = fp.read_text()
    # Rewrite static image paths to live endpoint
    text = text.replace('src="samples/', 'src="/api/sample/')
    text = text.replace('href="samples/', 'href="/api/sample/')
    return HTMLResponse(text)


@app.get("/api/state")
def api_state():
    return JSONResponse(get_state())


@app.get("/api/sample/{slug}/{filename}")
def api_sample(slug: str, filename: str):
    """On-demand bbox-rendered thumbnail. Disk-cached."""
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    if not re.match(r"^[A-Za-z0-9_. -]+\.(jpg|jpeg|png|JPG|JPEG|PNG)$", filename):
        raise HTTPException(400, "bad filename")

    # Cache key includes slug + filename so updates don't collide.
    # v3.60.0: a cwd12 copy's key also names its species labelling, so thumbs
    # drawn with the legacy names are not served again.
    key_src = f"{slug}/{filename}" + ("#species" if slug in CWD12_ID_SPACE else "")
    key = hashlib.sha1(key_src.encode()).hexdigest()
    cache_p = CACHE_DIR / f"{key}.jpg"
    if cache_p.is_file():
        # Serve from cache; cluster-side TTL via mtime check could be added later
        return FileResponse(cache_p, media_type="image/jpeg")

    # Find the actual image
    found = find_image_in_slug(slug, filename)
    if not found:
        raise HTTPException(404, f"not found: {slug}/{filename}")
    img_path, slug_root = found
    label_path = find_label_for_image(img_path, slug_root)

    # Class names for this slug
    try:
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
        info = reg["datasets"].get(slug, {})
    except Exception:
        info = {}
    # v3.60.0: a cwd12 copy is labelled by the species of each id in ITS label
    # files (cottonweed_sp8 uses local ids 0-7); a whole legacy list becomes
    # species; any other slug keeps its own real names.
    if slug in CWD12_ID_SPACE:
        class_names = [CWD12_COMMON.get(sp, sp) for sp in CWD12_ID_SPACE[slug]]
    else:
        class_names = species_names_for(info.get("class_names") or ["target"])

    ok = render_with_bbox(img_path, label_path, cache_p, slug,
                          max_width=600, class_names=class_names)
    if not ok:
        # v3.0.126: degrade gracefully instead of 500. Community/manual uploads
        # may carry unusual formats/sizes that the bbox renderer can't process;
        # show the raw image (no overlay) rather than a broken thumbnail.
        if os.path.isfile(img_path):
            ext = os.path.splitext(img_path)[1].lower()
            mt = "image/png" if ext == ".png" else "image/jpeg"
            return FileResponse(img_path, media_type=mt)
        raise HTTPException(500, "render failed")
    return FileResponse(cache_p, media_type="image/jpeg")


@app.get("/api/img/{slug}/{filename}")
def api_img(slug: str, filename: str):
    """Original full-resolution image (no bbox overlay). For zoom-in.

    v3.0.54 (auto-loop iter 14 / Phase E3): refactored to use the
    storage abstraction (`tools/storage.py`). LustreBackend mirrors the
    previous find_image_in_slug behavior exactly, so this is behavior-
    preserving — but path resolution is now in one place, ready for the
    Uni-server migration (per Prof Zhang directive, see
    `docs/mongodb_schema.md`)."""
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    if not re.match(r"^[A-Za-z0-9_. -]+\.(jpg|jpeg|png|JPG|JPEG|PNG)$", filename):
        raise HTTPException(400, "bad filename")
    # v3.0.57 (auto-loop iter 17): LustreBackend now reads registry's
    # local_path (see storage.py v3.0.56), so it handles canonical slugs
    # without the find_image_in_slug bare-fallback. We keep the fallback
    # only for the catastrophic case of the storage module being
    # unimportable — any backend-level miss now means "not found", not
    # "try the legacy path".
    try:
        from weed_optimizer_framework.tools.storage import default_backend
        img_path = default_backend().get_image_path(slug, filename)
    except Exception as e:
        log.warning(f"/api/img storage backend unavailable: {e!r} — fallback")
        found = find_image_in_slug(slug, filename)
        img_path = str(found[0]) if found else None
    if not img_path:
        raise HTTPException(404)
    return FileResponse(img_path, media_type="image/jpeg")


# --------------------------------------------------------------------------- #
# v3.24.10 - raw dataset files: view a CSV in the browser, download the whole
# dataset as a zip. Until now the ONLY window onto a dataset's non-image files
# was the Analyze page's aggregates; a field operator checking "did my data
# actually get collected?" needs to open imu.csv / witimu.csv themselves and
# take the whole session home. Kept deliberately small: top-level files only
# for the raw viewer (frames are in the zip and in the gallery), a 2 GiB cap
# on the zip with an honest 413 above it, and everything behind normal auth.
# --------------------------------------------------------------------------- #
_DSFILE_RE = re.compile(r"^[A-Za-z0-9_. -]+$")
_DSFILE_EXT = (".csv", ".json", ".jsonl", ".yaml", ".yml", ".txt", ".md")
_DSZIP_CAP = 2 * 1024 ** 3


def _dataset_dir(slug: str):
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        return None
    try:
        with open(REGISTRY_PATH) as f:
            local = json.load(f)["datasets"][slug].get("local_path")
    except Exception:
        return None
    if not local or not os.path.isdir(local):
        return None
    return Path(local)


def _dataset_files(root: Path):
    files, frames_n, frames_b = [], 0, 0
    for p in sorted(root.iterdir()):
        if p.is_file():
            files.append({"name": p.name, "bytes": p.stat().st_size,
                          "viewable": p.suffix.lower() in _DSFILE_EXT})
    fr = root / "frames"
    if fr.is_dir():
        for p in fr.iterdir():
            if p.is_file():
                frames_n += 1
                frames_b += p.stat().st_size
    return files, frames_n, frames_b


@app.get("/api/dataset/files/{slug}")
def api_dataset_files(slug: str):
    root = _dataset_dir(slug)
    if root is None:
        raise HTTPException(404, "unknown dataset or no local files")
    files, fn, fb = _dataset_files(root)
    return JSONResponse({"ok": True, "slug": slug, "files": files,
                         "frames": {"count": fn, "bytes": fb},
                         "zip_url": f"/api/dataset/zip/{slug}"})


@app.get("/api/dataset/rawfile/{slug}/{fname}")
def api_dataset_rawfile(slug: str, fname: str, download: int = 0):
    root = _dataset_dir(slug)
    if root is None:
        raise HTTPException(404, "unknown dataset")
    if not _DSFILE_RE.match(fname) or "/" in fname or fname.startswith("."):
        raise HTTPException(400, "bad filename")
    p = root / fname
    if not p.is_file():
        raise HTTPException(404, f"no such file: {fname}")
    if p.suffix.lower() not in _DSFILE_EXT:
        raise HTTPException(415, "only data/text files here - images are in the "
                                 "gallery, everything is in the zip")
    if p.stat().st_size > 100 * 1024 * 1024:
        raise HTTPException(413, "file too large for the browser view - use the zip")
    media = "text/csv" if p.suffix.lower() == ".csv" else "text/plain"
    disp = "attachment" if download else "inline"
    return FileResponse(str(p), media_type=media, headers={
        "Content-Disposition": f'{disp}; filename="{fname}"'})


@app.get("/api/dataset/zip/{slug}")
def api_dataset_zip(slug: str):
    root = _dataset_dir(slug)
    if root is None:
        raise HTTPException(404, "unknown dataset")
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if total > _DSZIP_CAP:
        raise HTTPException(413, f"dataset is {total/1e9:.1f} GB - above the "
                                 f"{_DSZIP_CAP/1e9:.0f} GB zip cap; fetch files "
                                 "individually or ask an admin")
    newest = max((p.stat().st_mtime for p in root.rglob("*") if p.is_file()),
                 default=0)
    zdir = Path(REPO) / "dashboard_cache" / "dszips"
    zdir.mkdir(parents=True, exist_ok=True)
    zp = zdir / f"{slug}-{int(newest)}.zip"
    if not zp.is_file():
        for old in zdir.glob(f"{slug}-*.zip"):
            try:
                old.unlink()
            except Exception:
                pass
        import zipfile
        tmp = zp.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    z.write(p, arcname=str(Path(slug) / p.relative_to(root)))
        tmp.replace(zp)
        log.info(f"[files] built zip for {slug} ({zp.stat().st_size} bytes)")
    return FileResponse(str(zp), media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{slug}.zip"'})


@app.get("/files/{slug}", response_class=HTMLResponse)
def dataset_files_page(slug: str):
    root = _dataset_dir(slug)
    if root is None:
        raise HTTPException(404, "unknown dataset or no local files")
    files, fn, fb = _dataset_files(root)
    rows = []
    for f in files:
        kb = f["bytes"] / 1024
        size = ("%.1f MB" % (kb / 1024)) if kb > 1024 else ("%.0f KB" % kb)
        if f["viewable"]:
            act = ('<a href="/api/dataset/rawfile/{s}/{n}" target="_blank">view</a>'
                   ' &middot; <a href="/api/dataset/rawfile/{s}/{n}?download=1">'
                   'download</a>').format(s=slug, n=f["name"])
        else:
            act = '<span style="color:#94a3b8">in zip</span>'
        rows.append('<tr><td style="font-family:ui-monospace,monospace">%s</td>'
                    '<td style="text-align:right;color:#64748b">%s</td><td>%s</td></tr>'
                    % (f["name"], size, act))
    frames_line = ('<p style="color:#64748b;font-size:13px">camera frames: %d files, '
                   '%.1f MB - browse them in the <a href="/gallery/%s">image '
                   'gallery</a>; all of them are inside the zip.</p>'
                   % (fn, fb / 1e6, slug)) if fn else ""
    css = ('body{font-family:-apple-system,system-ui,sans-serif;margin:0;background:#f5f7fa}'
           '.top{background:#0b1220;padding:10px 16px}'
           '.top a{display:inline-block;text-decoration:none;background:#1e293b;color:#93c5fd;'
           'font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px;margin-right:8px}'
           '.wrap{max-width:760px;margin:0 auto;padding:1.2rem}'
           'table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e3e7ef;'
           'border-radius:12px;overflow:hidden}'
           'td,th{padding:9px 12px;border-bottom:1px solid #eef2f7;font-size:13.5px;text-align:left}'
           '.dl{display:inline-block;background:#059669;color:#fff;font-weight:700;font-size:14px;'
           'padding:10px 18px;border-radius:10px;text-decoration:none;margin:10px 0}')
    return HTMLResponse(
        '<!doctype html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Dataset files</title><style>' + css + '</style></head><body>'
        + '<div class="top"><a href="/dataset/%s">&larr; Analyze</a>'
          '<a href="/gallery/%s">&#128444; Gallery</a></div>' % (slug, slug)
        + '<div class="wrap"><h2 style="margin:8px 0">&#128193; %s</h2>' % slug
        + '<a class="dl" href="/api/dataset/zip/%s">&#11015; Download whole dataset (.zip)</a>' % slug
        + frames_line
        + '<table><tr><th>file</th><th style="text-align:right">size</th><th>open</th></tr>'
        + "".join(rows) + '</table></div></body></html>')


@app.get("/api/slug/{slug}/samples")
def api_slug_samples(slug: str, n: int = 12, offset: int = 0):
    """Return list of filenames for this slug's sample images.

    v3.0.35.1: added `offset` for pagination + raised `n` cap (was 12).
    `n` clamped at 1000 to prevent huge JSON. For all-image listing use the
    /gallery/{slug} HTML endpoint which paginates server-side.
    """
    n = min(max(int(n), 1), 1000)
    offset = max(int(offset), 0)
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    try:
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
        local = reg["datasets"][slug].get("local_path")
    except Exception:
        raise HTTPException(404)
    if not local or not os.path.isdir(local):
        raise HTTPException(404)
    files = []
    skipped = 0
    seen = set()
    for p in sorted(Path(local).rglob("*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
            # Dedup by filename (cwd12 has copies in train/test/valid subdirs)
            if p.name in seen:
                continue
            seen.add(p.name)
            if skipped < offset:
                skipped += 1
                continue
            files.append(p.name)
            if len(files) >= n:
                break
    return {"slug": slug, "samples": files, "offset": offset,
            "returned": len(files)}


@app.get("/api/slug/{slug}/count")
def api_slug_count(slug: str):
    """Total unique image count for this slug (for gallery pagination)."""
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    try:
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
        local = reg["datasets"][slug].get("local_path")
    except Exception:
        raise HTTPException(404)
    if not local or not os.path.isdir(local):
        raise HTTPException(404)
    seen = set()
    for p in Path(local).rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
            seen.add(p.name)
    return {"slug": slug, "total_unique": len(seen)}


@app.get("/guide", response_class=HTMLResponse)
def guide_page():
    """v3.0.167 — friendly onboarding guide for new students (English)."""
    return HTMLResponse('''<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Getting started</title><style>
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;background:#f5f7fa;color:#1a1a1d;line-height:1.6}
 .top{background:#0b1220;padding:10px 16px}.top a{display:inline-block;text-decoration:none;background:#1e293b;color:#93c5fd;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px}
 .hero{background:linear-gradient(135deg,#0f172a,#1e293b);color:#fff;padding:1.6rem 2rem}.hero h1{margin:0 0 .3rem}.hero .sub{opacity:.88;font-size:14px}
 .wrap{padding:1.2rem 2rem;max-width:900px;margin:0 auto}
 .card{background:#fff;border:1px solid #e3e7ef;border-radius:12px;padding:18px 20px;margin-bottom:16px}
 .card h2{margin:0 0 8px;font-size:17px}.card h3{margin:14px 0 4px;font-size:14px;color:#0f172a}
 .step{display:flex;gap:12px;margin:10px 0}.step .n{flex:none;width:26px;height:26px;border-radius:50%;background:#2563eb;color:#fff;font-weight:700;display:flex;align-items:center;justify-content:center;font-size:13px}
 code{background:#f1f5f9;padding:1px 6px;border-radius:4px;font-size:12.5px}
 .pill{display:inline-block;background:#eef2ff;color:#1d4ed8;font-size:12px;font-weight:600;padding:2px 9px;border-radius:20px;margin:2px}
 .cta{display:inline-block;text-decoration:none;background:#2563eb;color:#fff;font-weight:600;font-size:14px;padding:10px 18px;border-radius:9px;margin-top:6px}
 ul{margin:.3rem 0;padding-left:1.2rem}
</style></head><body>
<div class="top"><a href="/">&larr; Projects</a></div>
<div class="hero"><h1>&#128075; Getting started</h1><div class="sub">A 2-minute guide to collecting, analyzing, and training on datasets here.</div></div>
<div class="wrap">
 <div class="card"><h2>The big picture</h2>
   <div class="step"><div class="n">1</div><div><b>Create a project</b> for any research field (any data type). It&rsquo;s your workspace.</div></div>
   <div class="step"><div class="n">2</div><div><b>Add datasets</b> &mdash; upload your own, or add a Collector agent to gather data automatically.</div></div>
   <div class="step"><div class="n">3</div><div><b>Analyze</b> each dataset &mdash; get an instant EDA + an AI review that tells you what&rsquo;s wrong and whether it&rsquo;s ready to train.</div></div>
   <div class="step"><div class="n">4</div><div><b>Train</b> a model on your data (needs cluster access &mdash; an admin grants it, then jobs queue on the GPU).</div></div>
 </div>
 <div class="card"><h2>Uploading a dataset</h2>
   <p>No need to zip anything &mdash; you can <b>drag &amp; drop</b> files, <b>Choose files</b> (many at once), or <b>Choose folder</b>. You can also upload an archive or a single image.</p>
   <h3>Accepted formats</h3>
   <div><span class="pill">.zip</span><span class="pill">.tar / .tar.gz / .tgz</span><span class="pill">a folder</span><span class="pill">multiple images</span><span class="pill">single image</span></div>
   <h3>Layouts we understand</h3>
   <ul>
     <li><b>Classification</b>: put images in class subfolders &mdash; <code>train/&lt;class&gt;/*.jpg</code> and <code>val/&lt;class&gt;/*.jpg</code>.</li>
     <li><b>Detection (YOLO)</b>: images + a <code>labels/</code> folder of <code>.txt</code> files + a <code>data.yaml</code> with class names.</li>
     <li><b>Detection (COCO / Pascal VOC)</b>: include the <code>.json</code> / <code>.xml</code> annotations &mdash; we read the class names automatically.</li>
     <li><b>Just images</b> (no labels yet): totally fine &mdash; upload them and add labels later.</li>
   </ul>
   <h3>Tip: describe the goal</h3>
   <p>When you upload, add a one-line <b>goal</b> (you can type or speak it), e.g. <i>&ldquo;detect 3 weed species in cotton fields for a laser weeder&rdquo;</i>. The AI review then checks whether the dataset actually <b>fits that goal</b> and what&rsquo;s missing.</p>
 </div>
 <div class="card"><h2>What the analysis gives you</h2>
   <ul>
     <li><b>Overview</b>: image count, modality mix, train/val split, size on disk.</li>
     <li><b>Class distribution</b> + image dimension / aspect / file-size histograms + near-duplicate detection.</li>
     <li><b>&#129302; AI review</b>: a plain-English summary, a list of issues (class imbalance, missing labels, tiny images, no validation split&hellip;), recommendations, a <b>fitness-for-goal</b> check, and a <b>ready / not-ready to train</b> verdict.</li>
   </ul>
 </div>
 <div class="card"><h2>&#128172; Ask your data &mdash; and run code on it</h2>
   <p>Every dataset page has an <b>Analysis agent</b> chat box. Type (or &#127908; speak) a question &mdash;
   it picks the right analysis for <i>that</i> question and answers with real computed numbers.</p>
   <h3>Getting plots</h3>
   <p>Ask for one in plain words &mdash; <i>&ldquo;plot a histogram of speed&rdquo;</i>, <i>&ldquo;show the class
   balance as a bar chart&rdquo;</i>. The agent <b>writes Python for your question</b>, runs it in a sandbox on a
   <b>copy</b> of your data, and the figure + numbers appear <b>right in the chat bubble</b>, with the code
   underneath in an editable box.</p>
   <h3>Edit &amp; re-run the code</h3>
   <p>Open <b>&ldquo;View / EDIT the code&rdquo;</b> under any answer, change anything, press <b>&#9654; Run this
   code</b>. Or press <b>&lt;/&gt;</b> for a blank editor and paste code from anywhere (e.g. improved by
   ChatGPT/Gemini). Just plot &mdash; <b>figures are captured automatically</b>; <code>print()</code> your findings
   so they show as text. Your CSVs are staged by name in the working directory; image datasets get a sample in
   <code>./images/</code> (+ YOLO labels in <code>./labels/</code>, open with PIL).</p>
   <h3>Deep mode &amp; notebook export</h3>
   <p><b>&#129504; Deep</b> sends your question to the big open model on the cluster (async &mdash; progress shows in
   the chat; admin/cluster users). <b>&#128211;</b> downloads the whole conversation as a runnable <b>Jupyter
   notebook</b> (.ipynb). The conversation and code persist per dataset &mdash; reload and it&rsquo;s all still
   there.</p>
   <h3>Use your own AI (GPT / Claude / Gemini)</h3>
   <p>The <b>&#129302; model menu</b> in the chat box picks the brain. <b>Local &middot; Qwen Coder</b> is free and needs
   nothing. Choose <b>OpenAI</b>, <b>Anthropic</b> or <b>Google</b> to use a strong commercial model on
   <b>your own account</b>: click the <b>&#128273;</b> button and paste your API key once. It is
   <b>encrypted on our server, used only for your requests, and never shown again</b>. Whichever model you pick,
   it writes the analysis code and <b>the code still runs in our sandbox on your data</b>.</p>
 </div>
 <div class="card"><h2>&#127909; Recordings &mdash; show, don&rsquo;t explain</h2>
   <p>Open <b>Recordings</b> in the top bar to capture <b>your screen</b>, <b>screen + mic</b>, <b>camera</b>, or
   just <b>voice</b> &mdash; a walkthrough, a bug, or a session with an AI. A floating bar shows a red dot, a timer
   and Stop while you work; you preview before anything uploads.</p>
   <ul>
     <li>Press <b>Save</b> and it is <b>transcribed automatically</b> (our own Whisper on the lab GPU).</li>
     <li>Each recording gets a <b>share link</b> &mdash; send it to a teammate or your advisor.</li>
     <li>Clicks you make on the platform while recording become an <b>action trace</b>: a clickable timeline
       on the share page that <b>jumps the video</b> to that moment.</li>
     <li>Worked something out in ChatGPT/Claude/Gemini? Paste its <b>share link</b> to keep it with the project.</li>
   </ul>
 </div>
 <div class="card"><h2>Agents you can add</h2>
   <ul>
     <li><b>Collector</b> &mdash; autonomously finds &amp; pulls datasets.</li>
     <li><b>Filter / QC</b> &mdash; quality-scores &amp; prunes data.</li>
     <li><b>Labeler</b> &mdash; assisted / human-in-the-loop annotation.</li>
     <li><b>Trainer</b> &mdash; trains a model on your dataset.</li>
     <li><b>Evaluator</b> &mdash; benchmarks &amp; reports metrics.</li>
   </ul>
   <p style="color:#64748b;font-size:13px">A project can have any mix of agents &mdash; or none, if you just want a dataset workspace.</p>
 </div>
 <a class="cta" href="/">Create your first project &rarr;</a>
</div></body></html>''')


@app.get("/dataset/{slug}", response_class=HTMLResponse)
def dataset_analysis_page(slug: str):
    """v3.0.161 — deep visual analysis of one dataset (EDA). Charts are
    dependency-free CSS bars; data comes from /api/dataset/analyze."""
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    s = slug   # regex-validated above: no HTML-special chars
    html = '''<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Dataset analysis</title><style>
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;background:#f5f7fa;color:#1a1a1d}
 .top{background:#0b1220;padding:10px 16px}.top a{display:inline-block;text-decoration:none;background:#1e293b;color:#93c5fd;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px;margin-right:8px}
 .hero{background:linear-gradient(135deg,#0f172a,#1e293b);color:#fff;padding:1.2rem 2rem}.hero h1{margin:0 0 .3rem;font-size:20px}.hero .sub{opacity:.85;font-size:13px}
 .wrap{padding:1.2rem 2rem;max-width:1040px;margin:0 auto}
 .cards{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}
 .kpi{background:#fff;border:1px solid #e3e7ef;border-radius:12px;padding:12px 16px;min-width:120px;flex:1}
 .kpi .v{font-size:22px;font-weight:700}.kpi .l{font-size:12px;color:#64748b;margin-top:2px}
 .card{background:#fff;border:1px solid #e3e7ef;border-radius:12px;padding:16px 18px;margin-bottom:14px}
 .card h3{margin:0 0 10px;font-size:14px}
 .bar{display:flex;align-items:center;gap:10px;margin:5px 0;font-size:12.5px}
 .bar .lab{width:150px;text-align:right;color:#334155;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
 .bar .track{flex:1;background:#eef2f7;border-radius:6px;overflow:hidden;height:16px}
 .bar .fill{height:100%;background:#2563eb;border-radius:6px}
 .bar .n{width:70px;color:#64748b}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(96px,1fr));gap:8px}
 .grid figure{margin:0;text-align:center}
 .grid img{width:100%;height:88px;object-fit:cover;border-radius:8px;border:1px solid #e3e7ef;background:#f1f5f9}
 .grid figcaption{font-size:10px;color:#64748b;margin-top:2px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
 .muted{color:#64748b;font-size:13px}.warn{color:#b45309}
 table.mini{border-collapse:collapse;font-size:12.5px}.mini td{padding:2px 10px 2px 0}
 /* v3.10 composer — PyCharm-style: model picker + input in one rounded box */
 .composer{border:1px solid #cbd5e1;border-radius:14px;background:#fff;padding:8px 8px 8px 10px;
   box-shadow:0 1px 2px rgba(15,23,42,.05);transition:border-color .15s,box-shadow .15s}
 .composer:focus-within{border-color:#059669;box-shadow:0 0 0 3px rgba(5,150,105,.12)}
 .composer textarea{width:100%;border:0;outline:0;resize:none;font:inherit;font-size:14px;
   line-height:1.5;background:transparent;color:#0f172a;min-height:24px;max-height:160px;padding:2px 2px 6px}
 .composer textarea::placeholder{color:#94a3b8}
 .cbar{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
 .cbar .grow{flex:1 1 auto}
 .mdl{display:inline-flex;align-items:center;gap:6px;border:1px solid #e2e8f0;background:#f8fafc;
   border-radius:999px;padding:3px 4px 3px 10px;max-width:100%}
 .mdl select{border:0;background:transparent;font-size:12.5px;font-weight:600;color:#334155;
   outline:0;cursor:pointer;max-width:180px;padding:2px 2px}
 .mdl .keybtn{border:0;background:#eef2ff;color:#2563eb;width:24px;height:24px;border-radius:999px;
   cursor:pointer;font-size:12px;display:inline-flex;align-items:center;justify-content:center}
 .mdl .keybtn:hover{background:#dbeafe}
 .iconbtn{border:1px solid #e2e8f0;background:#fff;color:#475569;width:34px;height:34px;border-radius:10px;
   cursor:pointer;font-size:15px;display:inline-flex;align-items:center;justify-content:center;transition:background .12s,border-color .12s}
 .iconbtn:hover{background:#f1f5f9;border-color:#cbd5e1}
 .iconbtn.rec{background:#fee2e2;color:#b91c1c;border-color:#fca5a5}
 .askbtn{border:0;background:#059669;color:#fff;font-weight:700;font-size:14px;padding:0 18px;height:34px;
   border-radius:10px;cursor:pointer;display:inline-flex;align-items:center;gap:6px;transition:background .12s}
 .askbtn:hover{background:#047857}
 .askbtn:disabled{background:#94a3b8;cursor:default}
 .tools{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}
 .toolbtn{border:1px solid #e2e8f0;background:#fff;border-radius:9px;padding:5px 11px;font-size:12px;
   font-weight:600;color:#475569;cursor:pointer;display:inline-flex;align-items:center;gap:5px;transition:background .12s,border-color .12s}
 .toolbtn:hover{background:#f8fafc;border-color:#cbd5e1}
 .toolbtn .em{font-size:13px}
 .badge-key{font-size:10px;font-weight:700;color:#a16207;background:#fef9c3;border-radius:999px;padding:1px 6px;margin-left:2px}
 /* key-manager modal */
 .km-back{position:fixed;inset:0;background:rgba(15,23,42,.55);display:none;align-items:center;
   justify-content:center;z-index:9999;padding:16px}
 .km-back.on{display:flex}
 .km{background:#fff;border-radius:16px;max-width:520px;width:100%;max-height:90vh;overflow:auto;
   box-shadow:0 20px 50px rgba(0,0,0,.3)}
 .km-hd{padding:16px 20px;border-bottom:1px solid #eef1f6;display:flex;align-items:center;justify-content:space-between}
 .km-hd h3{margin:0;font-size:16px}
 .km-x{border:0;background:#f1f5f9;width:30px;height:30px;border-radius:8px;cursor:pointer;font-size:16px;color:#475569}
 .km-bd{padding:16px 20px}
 .prov{border:1px solid #e5e7eb;border-radius:12px;padding:12px 14px;margin-bottom:12px}
 .prov .row{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px}
 .prov .nm{font-weight:700;font-size:14px}
 .pill{font-size:11px;font-weight:700;padding:2px 9px;border-radius:999px}
 .pill.on{background:#dcfce7;color:#166534}.pill.off{background:#f1f5f9;color:#64748b}
 .prov input{width:100%;box-sizing:border-box;border:1px solid #cbd5e1;border-radius:9px;padding:8px 10px;font-size:13px;font-family:ui-monospace,Menlo,monospace}
 .prov .acts{display:flex;gap:8px;margin-top:8px;flex-wrap:wrap}
 .prov .save{border:0;background:#2563eb;color:#fff;font-weight:600;font-size:12.5px;padding:7px 14px;border-radius:8px;cursor:pointer}
 .prov .rm{border:1px solid #fecaca;background:#fff;color:#dc2626;font-weight:600;font-size:12.5px;padding:7px 12px;border-radius:8px;cursor:pointer}
 .prov .mdlname{border:1px solid #e2e8f0;border-radius:8px;padding:6px 8px;font-size:12px;flex:1;min-width:120px}
 @media(max-width:640px){
   .mdl select{max-width:130px}
   .askbtn{padding:0 14px}
   .cbar .grow{flex-basis:100%;order:-1}
 }
</style></head><body>
<div class="top"><a href="/">&larr; Projects</a><a href="/gallery/__SLUG__">&#128444; Image gallery</a><a href="/files/__SLUG__">&#128193; Files &amp; CSV</a><a href="/recordings">&#127909; Recordings</a><a href="#" onclick="load(1);return false">&#8635; Recompute</a></div>
<div class="hero"><h1>&#128202; Dataset analysis</h1><div class="sub"><code>__SLUG__</code> &middot; read-only EDA (no GPU) &middot; <span id="ts"></span></div></div>
<div class="wrap"><div id="body"><div class="muted">analyzing&hellip; (first run on a big dataset can take a moment)</div></div></div>
<script>
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
var SLUG="__SLUG__";
function bars(obj,color){
 var keys=Object.keys(obj||{});if(!keys.length)return '<div class="muted">none</div>';
 var max=Math.max.apply(null,keys.map(k=>obj[k]))||1;
 return keys.map(function(k){var w=Math.round(obj[k]/max*100);
  return '<div class="bar"><div class="lab">'+esc(k)+'</div><div class="track"><div class="fill" style="width:'+w+'%;background:'+(color||'#2563eb')+'"></div></div><div class="n">'+obj[k]+'</div></div>';}).join('');
}
function stat(s){return s?('min '+s.min+' · med '+s.median+' · mean '+s.mean+' · max '+s.max):'—';}
var SEVCOL={high:'#dc2626',medium:'#d97706',low:'#64748b'};
async function editClassNames(){
  var ed=document.getElementById('cn-editor'); if(!ed)return;
  if(ed.style.display!=='none'){ed.style.display='none';return;}
  ed.style.display='block'; ed.innerHTML='&#8987; loading current names&hellip;';
  try{
    var d=await (await fetch('/api/dataset/classnames?slug='+encodeURIComponent(SLUG),{credentials:'include'})).json();
    if(!d.ok){ed.textContent='❌ '+(d.detail||'failed');return;}
    var h='<div class="muted" style="margin-bottom:6px">Name each class (YOLO ids map by position). Saving writes data.yaml + updates the registry.</div>';
    d.names.forEach(function(n,i){
      h+='<div style="display:flex;align-items:center;gap:8px;margin:4px 0"><span class="muted" style="width:52px;font-family:monospace">id '+i+'</span>'
        +'<input class="cn-in" value="'+n.replace(/"/g,'&quot;')+'" style="flex:1;max-width:320px;padding:6px 9px;border:1px solid #cbd5e1;border-radius:7px;font-size:13px"></div>';
    });
    h+='<button onclick="saveClassNames()" style="margin-top:8px;border:0;background:#059669;color:#fff;font-weight:600;font-size:13px;padding:7px 14px;border-radius:8px;cursor:pointer">Save names</button>'
      +' <span class="muted" id="cn-msg"></span>';
    ed.innerHTML=h;
  }catch(e){ed.textContent='❌ '+e;}
}
async function saveClassNames(){
  var names=[].slice.call(document.querySelectorAll('.cn-in')).map(function(x){return x.value.trim();});
  var msg=document.getElementById('cn-msg'); msg.textContent='⏳ saving…';
  try{
    var r=await fetch('/api/dataset/classnames?slug='+encodeURIComponent(SLUG),{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({names:names})});
    var d=await r.json();
    if(r.ok&&d.ok){msg.textContent='✅ saved — refreshing…';setTimeout(function(){location.href=location.pathname+'?refresh=1';},700);}
    else{msg.textContent='❌ '+(d.detail||('HTTP '+r.status));}
  }catch(e){msg.textContent='❌ '+e;}
}
async function loadAI(refresh){
 var out=document.getElementById('aiout'),btn=document.getElementById('aibtn'),hint=document.getElementById('aihint');
 if(!out)return; if(btn)btn.disabled=true; if(hint)hint.style.display='none';
 out.innerHTML='<span class="muted">\\u23f3 the AI is reviewing the dataset\\u2026 (first run loads the model, ~10-20s)</span>';
 try{
  var d=await (await fetch('/api/dataset/analyze/ai?slug='+encodeURIComponent(SLUG)+(refresh?'&refresh=1':''),{credentials:'include'})).json();
  if(btn)btn.disabled=false;
  if(!d.ok){out.innerHTML='<span class="warn">'+esc(d.error||d.detail||'AI review failed')+'</span>';return;}
  AIREV=d;
  out.innerHTML=renderReview(d);
 }catch(e){ if(btn)btn.disabled=false; out.innerHTML='<span class="warn">'+esc(e)+'</span>'; }
}
var AGENT_HISTORY=[],AGENT_EDN=0;
function runUserCode(eid){
  var ta=document.getElementById(eid); if(!ta)return;
  var log=document.getElementById("agentLog");
  var wait=document.createElement("div"); wait.className="muted"; wait.textContent="running your code in the sandbox...";
  log.appendChild(wait); log.scrollTop=log.scrollHeight;
  fetch("/api/dataset/run_code",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({slug:SLUG,code:ta.value})})
   .then(function(r){return r.json();})
   .then(function(o){ wait.remove();
     if(o&&(o.mode==="codegen"||o.code)){ o.mode="codegen"; log.insertAdjacentHTML("beforeend",renderAgentOut(o)); }
     else { log.insertAdjacentHTML("beforeend",'<div style="color:#dc2626;margin:6px 0">'+esc((o&&o.error)||"run failed")+'</div>'); }
     log.scrollTop=log.scrollHeight; })
   .catch(function(e){ wait.remove(); log.insertAdjacentHTML("beforeend",'<div style="color:#dc2626">error: '+esc(String(e))+'</div>'); });
}
function labelVerdict(file,verdict,cid){
  fetch("/api/dataset/label_verdict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({slug:SLUG,file:file,verdict:verdict,cid:(cid==null||cid==="")?null:String(cid)})})
   .then(function(r){return r.json();}).then(function(d){
     var td=document.getElementById("lv_"+file);
     if(td&&d&&d.ok){ td.innerHTML=(verdict==="keep")?'<span style="color:#059669;font-weight:700">kept</span>':'<span style="color:#dc2626;font-weight:700">marked bad'+(d.forwarded?' &rarr; curation':'')+'</span>'; }
   }).catch(function(){});
}
function agentWorkbench(){
  var log=document.getElementById("agentLog"); if(!log)return;
  var tpl="import pandas as pd\\nimport matplotlib.pyplot as plt\\n\\n# The working directory holds COPIES of this dataset:\\n#   - tabular files: ./<name>.csv (same names as the dataset)\\n#   - image datasets: a sample in ./images/ (+ YOLO labels in ./labels/), open with PIL.Image\\n# Just plot \\u2014 figures are captured automatically (savefig not required).\\n# print() your findings so they show up as text.\\n\\n";
  log.insertAdjacentHTML("beforeend",renderAgentOut({ok:true,mode:"codegen",user_code:true,answer:"",code:tpl,plot_url:null}));
  log.scrollTop=log.scrollHeight;
}
function agentNotebook(){ window.location="/api/dataset/export_ipynb?slug="+encodeURIComponent(SLUG); }
var _DEEPON=false;
function agentDeep(){
  if(_DEEPON)return;
  var i=document.getElementById("agentIn"), log=document.getElementById("agentLog");
  var goal=(i&&i.value||"").trim();
  if(!goal){ if(i){ i.placeholder="type the question first, then press \\ud83e\\udde0 Deep"; i.focus(); } return; }
  log.insertAdjacentHTML("beforeend",'<div style="margin:8px 0 2px"><b>You:</b> '+esc(goal)+' <span class="muted">(deep &mdash; big model on the cluster)</span></div>');
  i.value="";
  var st=document.createElement("div"); st.className="muted"; st.textContent="submitting to the cluster...";
  log.appendChild(st); log.scrollTop=log.scrollHeight; _DEEPON=true;
  fetch("/api/dataset/codegen_deep/submit",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({slug:SLUG,goal:goal})})
   .then(function(r){return r.json().then(function(d){return {code:r.status,d:d};});})
   .then(function(x){
     if(x.code!==200||!x.d.ok){ _DEEPON=false; st.remove(); log.insertAdjacentHTML("beforeend",'<div style="color:#dc2626;margin:6px 0">'+esc((x.d&&(x.d.detail||x.d.error))||"submit failed")+'</div>'); return; }
     var sid=x.d.submit_id;
     var tick=setInterval(function(){
       fetch("/api/submit/status?id="+sid,{credentials:"include"}).then(function(r){return r.json();}).then(function(s){
         var pg=(s&&s.progress)||{};
         st.textContent="deep analysis: "+(pg.stage||s.status||"running")+(pg.pct?(" \\u00b7 "+pg.pct+"%"):"");
         if(s.status==="done"||s.status==="failed"){
           clearInterval(tick); _DEEPON=false; st.remove();
           if(s.status==="done"&&s.result){ log.insertAdjacentHTML("beforeend",renderAgentOut(s.result)); }
           else { log.insertAdjacentHTML("beforeend",'<div style="color:#dc2626;margin:6px 0">deep analysis failed: '+esc(s.error||"unknown")+'</div>'); }
           log.scrollTop=log.scrollHeight;
         }
       }).catch(function(){});
     },5000);
   })
   .catch(function(e){ _DEEPON=false; st.remove(); log.insertAdjacentHTML("beforeend",'<div style="color:#dc2626">error: '+esc(String(e))+'</div>'); });
}
function agentHydrate(){
  var log=document.getElementById("agentLog"); if(!log||log.childElementCount)return;
  fetch("/api/dataset/chat_history?slug="+encodeURIComponent(SLUG),{credentials:"include"})
   .then(function(r){return r.json();}).then(function(d){
     (d&&d.turns||[]).forEach(function(t){
       if(t.goal)log.insertAdjacentHTML("beforeend",'<div style="margin:8px 0 2px"><b>You:</b> '+esc(t.goal)+'</div>');
       if(t.kind==="codegen"||t.kind==="run_code"){ log.insertAdjacentHTML("beforeend",renderAgentOut({ok:true,mode:"codegen",user_code:(t.kind==="run_code"),answer:t.answer||"",code:t.code||"",plot_url:(t.plot_id?("/api/dataset/codegen_plot?slug="+encodeURIComponent(SLUG)+"&pid="+t.plot_id):null),error:(t.ok===false?(t.error||"failed"):null)})); }
       else if(t.answer){ log.insertAdjacentHTML("beforeend",'<div style="margin:2px 0 10px;padding:6px 10px;border-left:3px solid #059669;background:rgba(255,255,255,.05);border-radius:6px"><b>Agent:</b> '+esc(t.answer)+'</div>'); }
     });
     if(d&&d.turns&&d.turns.length)log.insertAdjacentHTML("beforeend",'<div class="muted" style="font-size:11px;margin:4px 0 8px">&#8635; restored earlier conversation for this dataset</div>');
   }).catch(function(){});
}
function agentKeydown(e){ if(e.key==="Enter"&&!e.shiftKey){ e.preventDefault(); agentSend(); } }
function agentSend(){ var i=document.getElementById("agentIn"); if(!i)return; agentAsk(i.value); i.value=""; agentGrow(i); }
function agentGrow(t){ if(!t)return; t.style.height="auto"; t.style.height=Math.min(t.scrollHeight,160)+"px"; }
function agentModelVal(){ var s=document.getElementById("agentModel"); return s?s.value:"local"; }
var LLM_KEYS={};
function agentModelChange(){
  var v=agentModelVal(), f=document.getElementById("agentFoot");
  try{ localStorage.setItem("agentModel_"+SLUG, v); }catch(e){}
  if(!f)return;
  if(v==="local"){ f.innerHTML="Grounded: the local model picks which tools to run; numbers are computed by code, never invented. Commercial models (menu) write the analysis code with your own key — still sandboxed."; }
  else {
    var nm={openai:"OpenAI GPT-4o",anthropic:"Anthropic Claude",gemini:"Google Gemini"}[v]||v;
    f.innerHTML="<b>"+esc(nm)+"</b> writes the analysis code using <b>your API key</b>, and it runs in <b>our sandbox on your data</b>. "
      +(LLM_KEYS[v]?"":"<span style=\\"color:#b45309;font-weight:600\\">No key yet &mdash; click &#128273; to add one.</span>");
  }
}
function keyBoot(){
  var sel=document.getElementById("agentModel");
  if(sel){ try{ var sv=localStorage.getItem("agentModel_"+SLUG); if(sv)sel.value=sv; }catch(e){} }
  fetch("/api/user/llm_keys",{credentials:"include"}).then(function(r){return r.json();}).then(function(d){
    var p=(d&&d.providers)||{}; LLM_KEYS={};
    ["openai","anthropic","gemini"].forEach(function(k){ if(p[k]&&p[k].configured)LLM_KEYS[k]=1; });
    agentModelChange();
  }).catch(function(){ agentModelChange(); });
}
function keyModalOpen(){ var b=document.getElementById("kmBack"); if(b){ b.classList.add("on"); keyRenderProviders(); } }
function keyModalClose(){ var b=document.getElementById("kmBack"); if(b)b.classList.remove("on"); }
function keyRenderProviders(){
  var box=document.getElementById("kmProviders"); if(!box)return;
  box.innerHTML='<div class="muted">loading&hellip;</div>';
  fetch("/api/user/llm_keys",{credentials:"include"}).then(function(r){return r.json();}).then(function(d){
    var p=(d&&d.providers)||{}; LLM_KEYS={};
    var order=[["openai","OpenAI &middot; GPT"],["anthropic","Anthropic &middot; Claude"],["gemini","Google &middot; Gemini"]];
    box.innerHTML=order.map(function(pr){ var k=pr[0], info=p[k]||{}; if(info.configured)LLM_KEYS[k]=1;
      return '<div class="prov"><div class="row"><span class="nm">'+pr[1]+'</span>'
        +'<span class="pill '+(info.configured?"on":"off")+'">'+(info.configured?"configured":"not set")+'</span></div>'
        +'<input id="ki_'+k+'" type="password" autocomplete="off" placeholder="'+(info.configured?"key saved \\u2014 paste a new one to replace":"paste your API key")+'">'
        +'<div class="acts"><input class="mdlname" id="km_'+k+'" value="'+esc(info.model||"")+'" placeholder="model id (optional)" title="Override the exact model id if you like">'
        +'<button class="save" onclick="keySave(&quot;'+k+'&quot;)">Save</button>'
        +(info.configured?('<button class="rm" onclick="keyRemove(&quot;'+k+'&quot;)">Remove</button>'):"")
        +'</div></div>';
    }).join(""); agentModelChange();
  }).catch(function(){ box.innerHTML='<div class="warn">could not load key status</div>'; });
}
function keySave(prov){
  var ki=document.getElementById("ki_"+prov), km=document.getElementById("km_"+prov);
  var kv=(ki&&ki.value||"").trim(), mv=(km&&km.value||"").trim();
  if(!kv&&!mv){ alert("Paste your API key first."); return; }
  fetch("/api/user/llm_key",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({provider:prov,key:kv,model:mv})})
   .then(function(r){return r.json().then(function(d){return {ok:r.ok,d:d};});})
   .then(function(x){ if(x.ok&&x.d&&x.d.ok){ keyRenderProviders(); } else { alert((x.d&&(x.d.detail||x.d.error))||"save failed"); } })
   .catch(function(e){ alert(""+e); });
}
function keyRemove(prov){
  if(!confirm("Remove your saved "+prov+" key?"))return;
  fetch("/api/user/llm_key/delete",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({provider:prov})})
   .then(function(r){return r.json();}).then(function(){ keyRenderProviders(); }).catch(function(){});
}
function agentJump(){ var a=document.getElementById("agentIn"); if(a){ a.scrollIntoView({behavior:"smooth",block:"center"}); try{a.focus();}catch(e){} } }
// Progressive (streaming) voice: while recording, every ~2.8s the accumulated audio
// is re-transcribed on the lab GPU and the live text is shown in the box as you speak;
// on stop, a final pass runs and the agent analyzes the question. Same pattern as the
// project-creation "Speak" button, now in the analysis chat.
var _agRec=null,_agChunks=[],_agOn=false,_agSeq=0,_agTimer=null,_agBusy=false,_agSent=0;
function agentMic(){
  var btn=document.getElementById("agentMic"), inp=document.getElementById("agentIn");
  if(_agOn&&_agRec){ _agRec.stop(); return; }
  if(!(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia&&window.MediaRecorder)){ alert("Voice input is not supported in this browser."); return; }
  navigator.mediaDevices.getUserMedia({audio:true}).then(function(stream){
    _agRec=new MediaRecorder(stream); _agChunks=[]; _agSeq++; var gen=_agSeq; _agSent=0; _agBusy=false;
    _agRec.ondataavailable=function(e){ if(e.data&&e.data.size)_agChunks.push(e.data); };
    _agRec.onstart=function(){ _agOn=true; btn.innerHTML="&#9209;"; btn.classList.add("rec"); inp.value=""; inp.placeholder="listening\\u2026 your words appear live \\u2014 click \\u23f9 to run";
      _agTimer=setInterval(function(){
        if(!_agOn||_agBusy||_agChunks.length<=_agSent)return;    // nothing new to send
        _agBusy=true; var sent=_agChunks.length;
        fetch("/api/voice/transcribe",{method:"POST",credentials:"include",headers:{"Content-Type":"application/octet-stream"},body:new Blob(_agChunks.slice(0),{type:"audio/webm"})})
         .then(function(r){return r.json();}).then(function(d){
           if(_agOn&&gen===_agSeq&&d&&d.ok&&(d.text||"").trim()){ inp.value=d.text.trim(); _agSent=sent; }  // live preview
           _agBusy=false;
         }).catch(function(){ _agBusy=false; });
      },2800);
    };
    _agRec.onstop=function(){ _agOn=false; clearInterval(_agTimer); btn.innerHTML="&#127908;"; btn.classList.remove("rec"); inp.placeholder="finalizing\\u2026";
      try{stream.getTracks().forEach(function(t){t.stop();});}catch(e){}
      fetch("/api/voice/transcribe",{method:"POST",credentials:"include",headers:{"Content-Type":"application/octet-stream"},body:new Blob(_agChunks,{type:"audio/webm"})})
       .then(function(r){return r.json();}).then(function(d){
         inp.placeholder="e.g. which signal is noisiest, and when did things go wrong?";
         var q=(d&&d.ok&&(d.text||"").trim())?d.text.trim():(inp.value||"").trim();  // fall back to the live text
         if(q){ inp.value=q; agentAsk(q); inp.value=""; } else { inp.placeholder="(could not transcribe \\u2014 try again or type)"; }
       }).catch(function(){ var q=(inp.value||"").trim(); if(q){ agentAsk(q); inp.value=""; } else { inp.placeholder="(transcription error \\u2014 type instead)"; } });
    };
    _agRec.start(1000);        // timeslice so chunks accumulate for the live passes
  }).catch(function(){ alert("Microphone permission was denied."); });
}
function agentAsk(goal){
  goal=(goal||"").trim(); if(!goal)return;
  var log=document.getElementById("agentLog"); if(!log)return;
  var mv=agentModelVal();
  var mtag={local:"",openai:"OpenAI GPT-4o",anthropic:"Anthropic Claude",gemini:"Google Gemini"}[mv]||"";
  log.insertAdjacentHTML("beforeend",'<div style="margin:8px 0 2px"><b>You:</b> '+esc(goal)+(mtag?(' <span class="muted" style="font-size:11px">&middot; '+esc(mtag)+'</span>'):"")+'</div>');
  var wait=document.createElement("div"); wait.className="muted";
  wait.innerHTML='<span class="spin"></span>'+(mv==="local"?"analyzing this data for your question…":(esc(mtag)+" is writing analysis code…"));
  log.appendChild(wait); log.scrollTop=log.scrollHeight;
  AGENT_HISTORY.push({role:"user",content:goal});
  fetch("/api/dataset/analyze_goal",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({slug:SLUG,goal:goal,history:AGENT_HISTORY,model:mv})})
   .then(function(r){return r.json();})
   .then(function(o){ wait.remove();
     if(o&&o.need_key){ log.insertAdjacentHTML("beforeend",'<div style="margin:4px 0;padding:8px 10px;border-left:3px solid #d97706;background:rgba(245,158,11,.13);border-radius:6px;font-size:13px;color:#fde68a">'+esc(o.error)+'</div>'); log.scrollTop=log.scrollHeight; keyModalOpen(); return; }
     log.insertAdjacentHTML("beforeend",renderAgentOut(o)); if(o&&o.answer)AGENT_HISTORY.push({role:"assistant",content:String(o.answer).slice(0,600)}); log.scrollTop=log.scrollHeight; })
   .catch(function(e){ wait.remove(); log.insertAdjacentHTML("beforeend",'<div style="color:#dc2626">error: '+esc(String(e))+'</div>'); });
}
function renderAgentOut(o){
  if(!o||!o.ok)return '<div style="color:#dc2626;margin:6px 0">'+esc((o&&o.error)||"analysis failed")+'</div>';
  if(o.mode==="clarify"){
    var qs=(o.questions||[]).map(function(q){return '<button onclick="agentAsk(this.textContent)" style="display:block;text-align:left;width:100%;margin:4px 0;border:1px solid #fcd34d;background:rgba(255,255,255,.05);color:#e2e8f4;border-radius:8px;padding:7px 10px;font-size:13px;cursor:pointer">'+esc(q)+'</button>';}).join("");
    return '<div style="margin:2px 0 14px;padding:8px 10px;border-left:3px solid #d97706;background:rgba(255,255,255,.05);border-radius:6px"><div style="margin-bottom:6px"><b>Agent:</b> I can dig into this a few ways &mdash; which do you want? (or type your own)</div>'+qs+'</div>';
  }
  if(o.mode==="codegen"){
    var outLines=(o.answer||"").split("\\n").filter(function(x){return x.trim();}).map(function(x){return esc(x);}).join("<br>");
    var eid="ed"+(++AGENT_EDN);
    var who=o.user_code?"Your code ran in the sandbox":(((o.deep||o.byok)?(esc(o.model||"The model")+" wrote and ran analysis code for this"):"I wrote and ran analysis code for this")+(o.attempts>1?(" (self-repaired, attempt "+o.attempts+")"):""));
    var emptyNote=(!o.error&&!outLines&&!o.plot_url)?'<div style="font-size:12.5px;background:rgba(245,158,11,.13);border:1px solid rgba(245,158,11,.35);border-radius:6px;color:#fde68a;padding:8px 10px">The code ran, but it printed nothing and made no figure &mdash; so there is nothing to show. Add <b>print(...)</b> lines for findings, or just create a plot: <b>figures are captured automatically</b> (no savefig needed).</div>':"";
    return '<div style="margin:2px 0 14px;padding:8px 10px;border-left:3px solid #7c3aed;background:rgba(255,255,255,.05);border-radius:6px">'
      +'<div style="margin-bottom:6px"><b>Agent:</b> '+who+':</div>'
      +(o.error?('<div class="mono" style="font-size:12.5px;background:rgba(220,38,38,.16);color:#fca5a5;border-radius:6px;padding:8px 10px">'+esc(o.error)+'</div>'):"")
      +emptyNote
      +(outLines?('<div class="mono" style="font-size:13px;background:rgba(139,92,246,.16);border-radius:6px;padding:8px 10px">'+outLines+'</div>'):"")
      +(o.plot_url?('<img src="'+o.plot_url+'&v='+Date.now()+'" style="max-width:100%;border:1px solid #e5e7eb;border-radius:8px;margin-top:8px" alt="generated plot">'):"")
      +'<details style="margin-top:8px"'+(o.user_code?' open':'')+'><summary style="cursor:pointer;font-size:12.5px;color:#7c3aed;font-weight:600">View / EDIT the code &amp; re-run (sandboxed)</summary>'
      +'<textarea id="'+eid+'" spellcheck="false" style="width:100%;min-height:220px;font-family:ui-monospace,Menlo,monospace;font-size:11.5px;background:#1e1b2e;color:#e2e8f0;padding:10px;border-radius:8px;border:1px solid #4c1d95;margin-top:6px;box-sizing:border-box">'+esc(o.code||"")+'</textarea>'
      +'<div style="display:flex;gap:8px;align-items:center;margin-top:6px"><button onclick="runUserCode(&quot;'+eid+'&quot;)" style="border:0;background:#7c3aed;color:#fff;font-weight:600;padding:7px 14px;border-radius:8px;cursor:pointer">&#9654; Run this code</button>'
      +'<span class="muted" style="font-size:11.5px">Edit it here &mdash; or paste code optimized by ChatGPT / Gemini &mdash; and it runs in our sandbox on this dataset.</span></div></details>'
      +'<div class="muted" style="font-size:11px;margin-top:6px">Runs in a sandbox: whitelisted libraries (pandas/numpy/scipy/sklearn/matplotlib/seaborn/PIL), no network, no file writes except the plot, resource limits. Tabular data as CSVs in ./ ; image datasets as a sample in ./images/ (+ ./labels/). Figures are auto-captured.</div></div>';
  }
  if(o.mode==="unsupported"){
    var qs2=(o.questions||[]).map(function(q){return '<button onclick="agentAsk(this.textContent)" style="display:block;text-align:left;width:100%;margin:4px 0;border:1px solid #cbd5e1;background:rgba(255,255,255,.05);color:#e2e8f4;border-radius:8px;padding:7px 10px;font-size:13px;cursor:pointer">'+esc(q)+'</button>';}).join("");
    return '<div style="margin:2px 0 14px;padding:8px 10px;border-left:3px solid #64748b;background:rgba(255,255,255,.05);border-radius:6px"><div style="margin-bottom:6px"><b>Agent:</b> I can\\u2019t do <b>'+esc(o.method)+'</b> yet &mdash; that\\u2019s not in the analysis library. Rather than run something misleading, here\\u2019s what I <i>can</i> dig into on this data:</div>'+qs2+'</div>';
  }
  var chosen=(o.plan||[]).map(function(s){return esc(s.tool)+(s.why?' <span class="muted">('+esc(s.why)+')</span>':"");}).join(", ");
  var facts=(o.results||[]).map(renderAgentResult).join("");
  var recs=(o.recommendations||[]).map(function(x){var hi=x.level==='high';return '<li style="margin:2px 0;color:'+(hi?'#b45309':'#475569')+'">'+(hi?'&#9888;&#65039; ':'&#8226; ')+esc(x.text)+'</li>';}).join("");
  var recHtml=recs?('<div style="margin-top:8px"><div style="font-size:12px;font-weight:600;color:#334">Suggestions</div><ul style="margin:2px 0 0;padding-left:18px;font-size:12.5px">'+recs+'</ul></div>'):"";
  return '<div style="margin:2px 0 14px;padding:8px 10px;border-left:3px solid #059669;background:rgba(255,255,255,.05);border-radius:6px">'
    +'<div style="margin-bottom:6px"><b>Agent:</b> '+esc(o.answer||"")+'</div>'
    +(chosen?('<div class="muted" style="font-size:12px">ran: '+chosen+'</div>'):"")
    +(o.plot_url?('<img src="'+o.plot_url+'&v='+Date.now()+'" style="max-width:100%;border:1px solid #e5e7eb;border-radius:8px;margin-top:8px" alt="tool image">'):"")
    +facts+recHtml+'</div>';
}
function renderAgentResult(r){
  var k=r.kind;
  if(k==="noise")return '<table class="mini" style="margin-top:6px"><tr><td><b>signal</b></td><td><b>noise%</b></td><td><b>SNR</b></td></tr>'+(r.rows||[]).slice(0,8).map(function(x){return '<tr><td>'+esc(x.file)+":"+esc(x.signal)+'</td><td>'+esc(x.noise_pct)+'%</td><td>'+esc(x.snr_db)+' dB</td></tr>';}).join("")+'</table>';
  if(k==="anomalies")return '<div class="muted" style="margin-top:4px">anomalies: '+esc(r.total)+' &mdash; '+(r.files||[]).map(function(f){return esc(f.file)+" "+esc(JSON.stringify(f.by_type));}).join("; ")+'</div>';
  if(k==="cross")return '<div class="muted" style="margin-top:4px">correlated moments: '+esc(r.n_correlated)+((r.correlated&&r.correlated.length)?(' &mdash; '+r.correlated.map(function(c){return "t="+esc(c.t)+"s("+esc(c.n_files)+" sensors)";}).join(", ")):"")+'</div>';
  if(k==="segments"){ if(r.note)return '<div class="muted" style="margin-top:4px">'+esc(r.note)+'</div>'; var mk=function(o){return Object.keys(o||{}).slice(0,4).map(function(s){return esc(s)+" mean="+esc(o[s].mean)+" std="+esc(o[s].std);}).join(", ");}; return '<div class="muted" style="margin-top:4px">turns = '+esc(Math.round((r.turn_fraction||0)*100))+'% of run (split on '+esc(r.segmented_on)+')<br>in turns: '+mk(r.in_turns)+'<br>in straights: '+mk(r.in_straights)+'</div>'; }
  if(k==="focus"){ if(r.note)return '<div class="muted" style="margin-top:4px">'+esc(r.note)+'</div>'; var rows=(r.per_file||[]).map(function(p){return Object.keys(p.signals||{}).slice(0,6).map(function(s){var v=p.signals[s];return '<tr><td>'+esc(p.file)+":"+esc(s)+'</td><td>'+esc(v.window_mean)+'</td><td>'+esc(v.delta)+'</td></tr>';}).join("");}).join(""); var ah=(r.anomalies_here||[]).map(function(e){return esc(e.type)+(e.signal?(" "+esc(e.signal)):"")+" @"+esc(e.time)+"s";}).join(", "); return '<div class="muted" style="margin-top:4px">around t='+esc(r.center)+'s (&plusmn;'+esc(r.radius_s)+'s):</div><table class="mini" style="margin-top:4px"><tr><td><b>signal</b></td><td><b>window mean</b></td><td><b>vs overall</b></td></tr>'+rows+'</table>'+(ah?'<div class="muted" style="margin-top:4px">anomalies here: '+ah+'</div>':"")+((r.correlated_here&&r.correlated_here.length)?'<div class="muted">cross-sensor here: '+r.correlated_here.map(function(c){return "t="+esc(c.t)+"s";}).join(", ")+'</div>':""); }
  if(k==="stats")return '<table class="mini" style="margin-top:6px"><tr><td><b>signal</b></td><td><b>min</b></td><td><b>mean</b></td><td><b>max</b></td></tr>'+(r.rows||[]).slice(0,8).map(function(x){return '<tr><td>'+esc(x.signal)+'</td><td>'+esc(x.min)+'</td><td>'+esc(x.mean)+'</td><td>'+esc(x.max)+'</td></tr>';}).join("")+'</table>';
  if(k==="compare"){ if(r.note)return '<div class="muted" style="margin-top:4px">'+esc(r.note)+'</div>'; var rows=(r.signals||[]).slice(0,10).map(function(s){return '<tr><td>'+esc(s.signal)+'</td><td>'+esc(s.a_mean)+'</td><td>'+esc(s.b_mean)+'</td><td>'+esc(s.delta)+'</td></tr>';}).join(""); return '<table class="mini" style="margin-top:6px"><tr><td><b>signal</b></td><td><b>'+esc(r.window_a)+'</b></td><td><b>'+esc(r.window_b)+'</b></td><td><b>change</b></td></tr>'+rows+'</table>'; }
  if(k==="class_dist"){ if(r.note)return '<div class="muted" style="margin-top:4px">'+esc(r.note)+'</div>'; var rows=(r.classes||[]).slice(0,12).map(function(c){return '<tr><td>'+esc(c.name)+'</td><td>'+esc(c.count)+'</td><td>'+esc(c.pct)+'%</td></tr>';}).join(""); return '<div class="muted" style="margin-top:4px">'+esc(r.n_classes)+' classes ('+esc(r.count_kind||"")+'), imbalance '+esc(r.imbalance_ratio)+'&times; (most:least)</div><table class="mini" style="margin-top:4px"><tr><td><b>class</b></td><td><b>count</b></td><td><b>share</b></td></tr>'+rows+'</table>'; }
  if(k==="img_dims"){ if(r.note)return '<div class="muted" style="margin-top:4px">'+esc(r.note)+'</div>'; function st(o){return o?(esc(o.min)+" / "+esc(o.mean)+" / "+esc(o.max)):"—";} return '<table class="mini" style="margin-top:6px"><tr><td><b>metric</b></td><td><b>min / mean / max</b></td></tr><tr><td>width</td><td>'+st(r.width)+'</td></tr><tr><td>height</td><td>'+st(r.height)+'</td></tr><tr><td>aspect</td><td>'+st(r.aspect)+'</td></tr><tr><td>file KB</td><td>'+st(r.filesize_kb)+'</td></tr></table>'; }
  if(k==="coverage")return '<div class="muted" style="margin-top:4px">labeled: '+esc(r.labeled_images)+'/'+esc(r.n_images)+' ('+esc(r.pct_labeled)+'%), type '+esc(r.annotation_type)+', near-duplicates '+esc(r.near_duplicates)+'</div>';
  if(k==="box_stats"){ if(r.note)return '<div class="muted" style="margin-top:4px">'+esc(r.note)+'</div>'; var bpi=r.boxes_per_image||{}; return '<div class="muted" style="margin-top:4px">'+esc(r.label_files)+' label files, '+esc(r.total_boxes)+' boxes &middot; per image '+esc(bpi.min)+'/'+esc(bpi.mean)+'/'+esc(bpi.max)+' (min/mean/max)<br>empty label files: '+esc(r.empty_label_files)+', tiny boxes (&lt;1% area): '+esc(r.tiny_boxes)+'</div>'; }
  if(k==="suspicious"){ if(r.note)return '<div class="muted" style="margin-top:4px">'+esc(r.note)+'</div>';
    var rows=(r.worst||[]).map(function(w){
      var cid=(w.class==null)?"":String(w.class);
      var cn=w.class_name||(cid?("class "+cid):"");
      var vid="lv_"+esc(w.file);
      var badge=w.verdict==="keep"?'<span style="color:#059669;font-weight:700">kept</span>':(w.verdict==="bad"?'<span style="color:#dc2626;font-weight:700">marked bad</span>':"");
      return '<tr><td>'+esc(w.file)+'</td><td>'+esc(cn||'—')+'</td><td>'+esc(w.why)+'</td>'
        +'<td id="'+vid+'" style="white-space:nowrap">'+(badge||('<button onclick="labelVerdict(&quot;'+esc(w.file)+'&quot;,&quot;keep&quot;,&quot;'+esc(cid)+'&quot;)" title="Label is fine" style="border:1px solid #86efac;background:#f0fdf4;border-radius:6px;padding:2px 8px;cursor:pointer">&#10003;</button> '
        +'<button onclick="labelVerdict(&quot;'+esc(w.file)+'&quot;,&quot;bad&quot;,&quot;'+esc(cid)+'&quot;)" title="Bad label - exclude/fix" style="border:1px solid #fca5a5;background:#fef2f2;border-radius:6px;padding:2px 8px;cursor:pointer">&#10007;</button>'))+'</td></tr>';}).join("");
    return '<div class="muted" style="margin-top:4px"><b>'+esc(r.n_flagged)+'</b> flagged of '+esc(r.n_boxes_scanned)+' scanned (montage above, red box = the label) &middot; your &#10003;/&#10007; verdicts feed the curation loop</div>'+(rows?('<table class="mini" style="margin-top:4px"><tr><td><b>image</b></td><td><b>class</b></td><td><b>why suspicious</b></td><td><b>verdict</b></td></tr>'+rows+'</table>'):""); }
  if(k==="duplicates"){ if(r.note)return '<div class="muted" style="margin-top:4px">'+esc(r.note)+'</div>'; var gs=(r.groups||[]).map(function(g){return "["+g.map(esc).join(", ")+"]";}).join("<br>"); return '<div class="muted" style="margin-top:4px">scanned '+esc(r.scanned)+' images &middot; '+esc(r.n_groups)+' duplicate group(s), '+esc(r.n_duplicate_images)+' redundant'+(gs?'<br>'+gs:"")+'</div>'; }
  if(k==="img_quality"){ if(r.note)return '<div class="muted" style="margin-top:4px">'+esc(r.note)+'</div>'; var ls=(r.least_sharp||[]).map(function(x){return esc(x.file)+" ("+esc(x.sharpness)+(x.flagged?", soft":"")+")";}).join(", "); return '<div class="muted" style="margin-top:4px">sampled '+esc(r.sampled)+' images &middot; median sharpness '+esc(r.median_sharpness)+' (lower = softer, relative to content), median brightness '+esc(r.median_brightness)+'/255<br><b>'+esc(r.n_soft)+'</b> notably softer than the median (candidates for blur), '+esc(r.n_dark)+' dark, '+esc(r.n_overexposed)+' overexposed'+(ls?'<br>least sharp: '+ls:"")+(r.soft_caveat?'<br><span style="font-size:11px">'+esc(r.soft_caveat)+'</span>':"")+'</div>'; }
  if(k==="error")return '<div class="muted" style="color:#dc2626;margin-top:4px">'+esc(r.tool)+": "+esc(r.error)+'</div>';
  return "";
}
function renderReview(d){
  var tr=d.training_readiness||{};
  var badge=tr.ready?'<span style="background:#dcfce7;color:#166534;font-weight:700;font-size:12px;padding:3px 10px;border-radius:20px">\\u2705 Ready to train</span>'
                    :'<span style="background:#fef3c7;color:#92400e;font-weight:700;font-size:12px;padding:3px 10px;border-radius:20px">\\u26a0 Not ready yet</span>';
  var where=(d.model_place==='cluster')?' on cluster':'';
  var srcTag=(d.source==='ai')?('<span class="muted"> \\u00b7 by '+esc(d.model||'AI')+where+'</span>')
                              :'<span class="muted"> \\u00b7 rules-only (no AI model reachable)</span>';
  var h='<div style="margin-bottom:10px">'+badge+srcTag+'</div>';
  h+='<div style="font-size:13.5px;line-height:1.6;margin-bottom:10px">'+esc(d.summary||'')+'</div>';
  if(d.goal){ h+='<div class="muted" style="margin-bottom:8px"><b>Stated goal:</b> '+esc(d.goal)+'</div>'; }
  if(d.fitness){ var fc=d.fitness.matches_goal?'#166534':'#b45309';
   h+='<div style="margin-bottom:10px;font-size:13px"><b style="color:'+fc+'">Fitness for goal: '+(d.fitness.matches_goal?'\\u2705 matches':'\\u26a0 gaps')+'</b> <span class="muted">'+esc(d.fitness.note||'')+'</span></div>'; }
  h+='<div class="muted" style="margin-bottom:10px"><b>Training readiness:</b> '+esc(tr.reason||'')+(tr.suggested_task?(' <span style="color:#475569">(suggested task: '+esc(tr.suggested_task)+')</span>'):'')+'</div>';
  var iss=d.issues||[];
  if(iss.length){ h+='<div style="font-weight:600;font-size:13px;margin:6px 0 4px">Issues</div>';
   h+=iss.map(function(i){var c=SEVCOL[i.severity]||'#64748b';
     return '<div style="border-left:3px solid '+c+';padding:4px 0 4px 10px;margin:5px 0;font-size:12.5px"><b style="color:'+c+'">['+esc(i.severity||'')+']</b> '+esc(i.title||'')+' \\u2014 <span class="muted">'+esc(i.detail||'')+'</span></div>';}).join('');
  } else { h+='<div class="muted">No significant issues detected.</div>'; }
  var rec=d.recommendations||[];
  if(rec.length){ h+='<div style="font-weight:600;font-size:13px;margin:10px 0 4px">Recommendations</div><ul style="margin:.2rem 0;padding-left:1.1rem;font-size:12.5px;color:#334155">'+rec.map(function(r){return '<li>'+esc(r)+'</li>';}).join('')+'</ul>'; }
  h+='<div style="margin-top:12px;border-top:1px solid #e5e7eb;padding-top:10px">'
    +'<button onclick="deepAnalyze()" id="deepbtn" style="border:1px solid #c7d2fe;background:#eef2ff;color:#2563eb;font-weight:600;font-size:12.5px;padding:6px 12px;border-radius:8px;cursor:pointer">&#129504; Re-review with a big model on the cluster</button>'
    +'<span class="muted" style="margin-left:8px;font-size:11.5px">smarter open model on the GPU (async, queues \\u2014 not realtime)</span>'
    +'<div id="deepbar" style="display:none;margin-top:10px;height:8px;background:#eef2ff;border-radius:6px;overflow:hidden"><div id="deepfill" style="height:100%;width:0;background:#6366f1;transition:width .4s"></div></div>'
    +'<div id="deepout" style="margin-top:8px"></div></div>';
  return h;
}
var AIREV=null,EDAD=null;
// v3.0.188 (prof direction): re-review the dataset with a BIG OPEN model on the
// CLUSTER, async, with a live progress bar. Uses the server-side modality-aware
// facts (same as the instant review) + returns the SAME structured review, so a
// sensor dataset is reviewed as sensor data, not "missing images".
async function deepAnalyze(){
 var out=document.getElementById('deepout'),btn=document.getElementById('deepbtn');
 var bar=document.getElementById('deepbar'),fill=document.getElementById('deepfill');
 btn.disabled=true; if(bar)bar.style.display='block';
 var setBar=function(pct,stage){ if(fill)fill.style.width=(pct||0)+'%';
   out.innerHTML='<span class="muted">\\u23f3 '+esc(stage||'submitting\\u2026')+'</span>'; };
 setBar(5,'submitting a cluster GPU job\\u2026');
 try{
  var s=await (await fetch('/api/dataset/analyze/ai/submit',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({slug:SLUG})})).json();
  if(!s||!s.ok){ if(bar)bar.style.display='none'; out.innerHTML='<span class="warn">'+esc((s&&(s.detail||s.msg))||'could not submit')+'</span>';btn.disabled=false;return;}
  setBar(15,'queued on the cluster ('+esc(s.model||'model')+')\\u2026');
  var sid=s.submit_id,tries=0;
  var iv=setInterval(async function(){tries++;
   try{var rr=await (await fetch('/api/submit/status?id='+encodeURIComponent(sid),{credentials:'include'})).json();
    var pg=rr.progress||{};
    if(rr.status==='done'){clearInterval(iv);btn.disabled=false; if(fill)fill.style.width='100%';
      var res=rr.result||{};
      if(bar)setTimeout(function(){bar.style.display='none';},500);
      if(res.source==='ai'){ AIREV=res; var aout=document.getElementById('aiout'); if(aout)aout.innerHTML=renderReview(res);
        // scroll the fresh cluster review into view
        var nb=document.getElementById('deepbar'); }
      else { out.innerHTML='<span class="warn">\\u26a0 '+esc(res.llm_error||'the cluster model did not return a usable review')+' \\u2014 showing the instant review above.</span>'; }
    }
    else if(rr.status==='failed'){clearInterval(iv);btn.disabled=false; if(bar)bar.style.display='none'; out.innerHTML='<span class="warn">\\u274c '+esc(rr.error||'failed')+'</span>';}
    else{ setBar(pg.pct||20, pg.stage||('running on the GPU\\u2026 ('+tries+')')); }
   }catch(e){}
   if(tries>100){clearInterval(iv);btn.disabled=false; out.innerHTML='<span class="muted">\\u23f3 still running on the cluster \\u2014 check back later.</span>';}
  },6000);
 }catch(e){ if(bar)bar.style.display='none'; out.innerHTML='<span class="warn">'+esc(e)+'</span>';btn.disabled=false;}
}
function modalityDetail(md){
 var keys=Object.keys(md||{});if(!keys.length)return '';
 var h='';
 if(md.video){var v=md.video;var rows=(v.per||[]).map(function(x){return '<tr><td>'+esc(x.file)+'</td><td>'+x.dur_s+'s</td><td>'+x.fps+'fps</td><td>'+x.frames+'f</td><td>'+x.w+'×'+x.h+'</td></tr>';}).join('');
  h+='<div class="card"><h3>&#127909; Video ('+v.n+' files, sampled '+(v.sampled||0)+')</h3><div class="muted">total sampled duration: '+(v.total_duration_s||0)+'s</div>'
    +(rows?'<table class="mini" style="margin-top:6px"><tr><td><b>file</b></td><td><b>dur</b></td><td><b>fps</b></td><td><b>frames</b></td><td><b>res</b></td></tr>'+rows+'</table>':'')+'</div>';}
 if(md.audio){var a=md.audio;
  h+='<div class="card"><h3>&#127925; Audio ('+a.n+' files)</h3><div class="muted">'
    +(a.sampled?('.wav sampled '+a.sampled+' · total '+a.wav_dur_s+'s · '+(a.rate||'?')+'Hz · '+(a.channels||'?')+'ch'):esc(a.note||''))+'</div></div>';}
 if(md.sensor&&md.sensor.signal_quality){var sq=md.sensor.signal_quality;
   var _lc=sq.overall_noise_level==='low'?'#059669':(sq.overall_noise_level==='moderate'?'#d97706':'#dc2626');
   var nrows=(md.sensor.tables||[]).map(function(tb){if(!tb.noise)return '';
     return Object.keys(tb.noise).map(function(c){var z=tb.noise[c];
       var _cc=z.noise_pct<2?'#059669':(z.noise_pct<8?'#d97706':'#dc2626');
       return '<tr><td>'+esc(tb.file)+'</td><td>'+esc(c)+'</td><td style="color:'+_cc+';font-weight:600">'+z.noise_pct+'%</td><td>'+(z.snr_db!=null?z.snr_db+' dB':'\\u2014')+'</td></tr>';}).join('');}).join('');
   h+='<div class="card"><h3>&#128266; Signal quality &mdash; noise level</h3>'
     +'<div style="margin:4px 0 10px">Overall: <b style="color:'+_lc+'">'+esc(String(sq.overall_noise_level).toUpperCase())+'</b> <span class="muted">&middot; median '+sq.median_noise_pct+'% of range &middot; '+sq.n_signals+' signals</span></div>'
     +'<table class="mini"><tr><td><b>file</b></td><td><b>signal</b></td><td><b>noise (% of range)</b></td><td><b>SNR</b></td></tr>'+nrows+'</table>'
     +'<div class="muted" style="font-size:11px;margin-top:6px">'+esc(sq.method)+'. Lower % / higher dB = cleaner. A near-constant signal (e.g. gravity on the Z axis) reads as high noise because it carries little real variation.</div></div>';}
 if(md.sensor&&md.sensor.anomalies){var an=md.sensor.anomalies;
   var _al=an.overall_level==='clean'?'#059669':(an.overall_level==='minor'?'#d97706':'#dc2626');
   var erows=(an.files||[]).map(function(f){return (f.events||[]).slice(0,8).map(function(e){
     var det=e.type==='sudden_change'?('\\u0394'+e.delta+' ('+e.sigma+'\\u03c3)'):
             e.type==='gps_jump'?(e.jump_m+'m @ '+e.implied_mps+' m/s'):
             e.type==='time_gap'?(e.gap_s+'s gap ('+e.x_median+'\\u00d7 median)'):
             e.type==='flatline'?('stuck '+e.length+' samples @ '+e.value):'';
     return '<tr><td>'+esc(f.file)+'</td><td>'+esc(e.type.replace(/_/g,' '))+'</td><td>'+(e.signal?esc(e.signal):'\\u2014')+'</td><td>'+(e.time!=null?e.time+'s':'\\u2014')+'</td><td class="muted">'+esc(det)+'</td></tr>';}).join('');}).join('');
   h+='<div class="card"><h3>&#9888;&#65039; Anomalies detected</h3>'
     +'<div style="margin:4px 0 8px">Overall: <b style="color:'+_al+'">'+esc(String(an.overall_level).toUpperCase())+'</b> <span class="muted">&middot; '+an.total_events+' event(s)</span></div>'
     +(an.total_events?('<table class="mini"><tr><td><b>file</b></td><td><b>type</b></td><td><b>signal</b></td><td><b>time</b></td><td><b>detail</b></td></tr>'+erows+'</table>'):'<div class="muted">No abnormal events found &mdash; signals stay within expected bounds.</div>')
     +'<div class="muted" style="font-size:11px;margin-top:6px">Rapid-change events (robust z-score), GPS jumps, sampling gaps, and stuck-sensor flatlines; marked with a red \\u2715 on the plot above. Note: an expected sharp turn also registers as a rapid-change event.</div></div>';}
 if(md.sensor&&md.sensor.cross_modal){var cm=md.sensor.cross_modal;
   var crows=(cm.correlated||[]).map(function(c){
     var who=(c.involved||[]).map(function(i){return esc(i.file)+(i.signal?(' \\u00b7 '+esc(i.signal)):'')+' ('+esc(String(i.type).replace(/_/g,' '))+')';});
     var uniq=[];who.forEach(function(w){if(uniq.indexOf(w)<0)uniq.push(w);});
     var vf=(cm.video&&cm.video.frame_at&&cm.video.frame_at[String(c.t)]!=null)?('<br><span class="muted">\\u2192 video frame \\u2248 '+cm.video.frame_at[String(c.t)]+'</span>'):'';
     return '<tr><td><b>t='+c.t+'s</b></td><td>'+c.n_files+' sensors</td><td>'+uniq.join('<br>')+vf+'</td></tr>';}).join('');
   h+='<div class="card"><h3>&#128279; Cross-sensor timeline &mdash; correlated moments</h3>'
     +'<div class="muted" style="margin:2px 0 8px">Every sensor\\u2019s events on one shared time axis. A <b style="color:#dc2626">red dashed line</b> marks an instant where <b>two or more sensors flagged at once</b> \\u2014 that is far more likely a real physical event (a pothole jolts the IMU and wobbles the GPS together) than a single-sensor glitch.</div>'
     +(cm.has_plot?('<div style="overflow-x:auto"><img src="/api/dataset/timeline?slug='+encodeURIComponent(SLUG)+'&v='+Date.now()+'" style="max-width:100%;border:1px solid var(--line,#e5e7eb);border-radius:8px"/></div>'):'')
     +'<div style="margin:8px 0 4px"><b>'+(cm.n_correlated||0)+'</b> correlated moment(s) '+(cm.video?'<span class="muted">&middot; video frames mapped ('+esc(cm.video.note||'')+')</span>':'')+'</div>'
     +((cm.correlated&&cm.correlated.length)?('<table class="mini"><tr><td><b>time</b></td><td><b>sensors</b></td><td><b>what fired together</b></td></tr>'+crows+'</table>'):'<div class="muted">No cross-sensor coincidences \\u2014 each sensor\\u2019s events stand alone.</div>')
     +'<div class="muted" style="font-size:11px;margin-top:6px">Aligned on '+esc(cm.basis||'')+'. Coincidence window 1.0s.</div></div>';}
 if(md.sensor){var s=md.sensor;var t=(s.tables||[]).map(function(tb){
    var nums=Object.keys(tb.numeric||{}).map(function(c){var st=tb.numeric[c];return '<tr><td>'+esc(c)+'</td><td>'+st.min+'</td><td>'+st.mean+'</td><td>'+st.max+'</td></tr>';}).join('');
    return '<div style="margin-top:8px"><b>'+esc(tb.file)+'</b> <span class="muted">· '+tb.rows+' rows · '+ (tb.cols||[]).length +' cols</span>'
      +'<div class="muted" style="font-size:11px">cols: '+(tb.cols||[]).map(esc).join(', ')+'</div>'
      +(nums?'<table class="mini" style="margin-top:4px"><tr><td><b>numeric col</b></td><td><b>min</b></td><td><b>mean</b></td><td><b>max</b></td></tr>'+nums+'</table>':'')+'</div>';}).join('');
  h+='<div class="card"><h3>&#128225; Sensor / tabular ('+s.n+' files)</h3>'+(t||'<div class="muted">non-tabular sensor files (counted only)</div>')+'</div>';}
 if(md.pointcloud){var pc=md.pointcloud;var rows=(pc.files||[]).map(function(x){return '<tr><td>'+esc(x.file)+'</td><td>'+(x.points!=null?x.points+' pts':'—')+'</td></tr>';}).join('');
  h+='<div class="card"><h3>&#127756; Point cloud ('+pc.n+' files)</h3><table class="mini">'+rows+'</table></div>';}
 if(md.text){var tx=md.text;
  h+='<div class="card"><h3>&#128196; Text ('+tx.n+' docs)</h3><div class="muted">total '+tx.total_kb+' KB · avg '+tx.avg_chars+' chars/doc (sampled '+tx.sampled+')</div></div>';}
 return h;
}
async function load(refresh){
 var b=document.getElementById('body');b.innerHTML='<div class="muted">analyzing&hellip;</div>';
 try{
  var d=await (await fetch('/api/dataset/analyze?slug='+encodeURIComponent(SLUG)+(refresh?'&refresh=1':''),{credentials:'include'})).json();
  if(!d.ok){b.innerHTML='<div class="card warn">'+esc(d.error||d.detail||'analysis failed')+'</div>';return;}
  EDAD=d;
  document.getElementById('ts').textContent='computed '+esc(d.computed_at||'');
  var a=d.annotations||{};
  var kpis=[['n_images',d.n_images],['total files',d.total_files],['size (MB)',d.total_size_mb],
            ['annotation',a.type],['classes',(a.classes||[]).length],['near-dupes',d.near_duplicates]];
  var html='<div class="cards">'+kpis.map(function(k){return '<div class="kpi"><div class="v">'+esc(k[1])+'</div><div class="l">'+esc(k[0])+'</div></div>';}).join('')+'</div>';
  // v3.6.4: point users to the goal-driven / voice analysis. Prof feedback: he recorded
  // audio explaining his intent, clicked Analyze, and "no updates" — because the
  // intent-driven analysis lives in the chat box below, not in the fixed charts.
  var _pm=Object.keys(d.modality||{})[0]||((d.modality_detail&&d.modality_detail.sensor)?"sensor":"");
  var _agentOK=(_pm==="sensor")||(d.modality_detail&&d.modality_detail.sensor)||(_pm==="image")||(_pm==="video")||(d.n_images>0);
  if(_agentOK){
    html+='<div class="card" style="border:1px solid #86efac;background:#f2fdf6;display:flex;align-items:center;gap:14px;flex-wrap:wrap">'
      +'<div style="flex:1;min-width:260px"><b>&#127908; Want the analysis to follow YOUR question?</b> The charts on this page are a fixed <i>standard read</i>. To ask this dataset anything &mdash; <b>by voice or text</b> &mdash; and get an analysis tailored to your question, use the <b>Analysis agent</b> just below.</div>'
      +'<button onclick="agentJump()" style="border:0;background:#059669;color:#fff;font-weight:600;padding:9px 16px;border-radius:8px;cursor:pointer;white-space:nowrap">Ask by voice or text &darr;</button></div>';
  }
  // AI review card (on-demand — the smart summary + readiness verdict)
  html+='<div class="card" style="border-color:#c7d2fe;background:#f5f8ff"><h3>&#129302; AI review &amp; training readiness</h3>'
    +'<div class="muted" id="aihint">A local AI model reviews this dataset: plain-English summary, data issues, recommendations, and whether it&rsquo;s ready to train.</div>'
    +'<button onclick="loadAI(1)" id="aibtn" style="margin-top:8px;border:0;cursor:pointer;background:#2563eb;color:#fff;font-weight:600;font-size:13px;padding:8px 14px;border-radius:8px">Analyze with AI</button>'
    +'<div id="aiout" style="margin-top:12px"></div></div>';
  // v3.3.0: goal-driven analysis AGENT (chat) — sensor datasets. The user asks; an
  // LLM planner picks which grounded tools to run for THAT question. Different
  // question -> different analysis. The fixed charts below remain the default read.
  if(_agentOK){
    var chips=(_pm==="image"||_pm==="video"||d.n_images>0&&_pm!=="sensor")
      ? ['Show the class distribution — is it balanced?','Are any images blurry or too dark?','Is this dataset ready to train?']
      : ['How noisy is each sensor, and which is least reliable','Focus on the turns, not the straight sections','Where do GPS and IMU flag the same moment'];
    html+='<div class="card" style="border-color:#86efac;background:#f2fdf6"><h3>&#128172; Analysis agent &mdash; ask about this data</h3>'
      +'<div class="muted">Tell it what you care about &mdash; type or <b>&#127908; speak</b> your question and it chooses the right analysis for THIS question, answering with real numbers. A different question runs a different analysis; the charts below stay as the standard read.</div>'
      +'<div style="margin:8px 0;display:flex;flex-wrap:wrap;gap:6px">'+chips.map(function(q){return '<button onclick="agentAsk(this.textContent)" style="border:1px solid #86efac;background:#fff;border-radius:14px;padding:4px 10px;font-size:12px;cursor:pointer">'+esc(q)+'</button>';}).join("")+'</div>'
      +'<div id="agentLog" style="margin-top:4px;max-height:440px;overflow:auto"></div>'
      +'<div class="composer" style="margin-top:8px">'
      +'<textarea id="agentIn" rows="1" placeholder="Ask about this data — e.g. plot speed over time, or which sensor is noisiest…" oninput="agentGrow(this)" onkeydown="agentKeydown(event)"></textarea>'
      +'<div class="cbar">'
      +'<span class="mdl" title="Which AI writes the analysis. Local is free and grounded; commercial models use YOUR own API key and still run their code in our sandbox on your data.">'
      +'<span style="font-size:13px">&#129302;</span>'
      +'<select id="agentModel" onchange="agentModelChange()">'
      +'<option value="local">Local &middot; Qwen Coder &middot; free</option>'
      +'<option value="openai">OpenAI &middot; GPT-4o</option>'
      +'<option value="anthropic">Anthropic &middot; Claude</option>'
      +'<option value="gemini">Google &middot; Gemini</option>'
      +'</select>'
      +'<button class="keybtn" onclick="keyModalOpen()" title="Manage your API keys (bring your own key)">&#128273;</button>'
      +'</span>'
      +'<span class="grow"></span>'
      +'<button onclick="agentMic()" id="agentMic" class="iconbtn" title="Ask by voice (speak your question)">&#127908;</button>'
      +'<button onclick="agentSend()" id="agentAskBtn" class="askbtn">Ask &#8593;</button>'
      +'</div></div>'
      +'<div class="tools">'
      +'<button class="toolbtn" onclick="agentWorkbench()" title="Blank code editor: write or paste analysis code (e.g. from ChatGPT/Gemini) and run it in the sandbox"><span class="em">&lt;/&gt;</span> Workbench</button>'
      +'<button class="toolbtn" onclick="agentDeep()" title="Deep analysis on the cluster big model (async, with progress). Admin / cluster-granted users."><span class="em">&#129504;</span> Deep (cluster)</button>'
      +'<button class="toolbtn" onclick="agentNotebook()" title="Download this whole conversation as a Jupyter notebook (.ipynb)"><span class="em">&#128211;</span> Notebook</button>'
      +'</div>'
      +'<div class="muted" id="agentFoot" style="font-size:11px;margin-top:8px">Grounded: the local model picks which tools to run; numbers are computed by code, never invented. Pick a commercial model and it writes the analysis code — which still runs in our sandbox, on your data.</div>'
      +'<div class="km-back" id="kmBack" onclick="if(event.target===this)keyModalClose()">'
      +'<div class="km"><div class="km-hd"><h3>&#128273; Your model API keys</h3><button class="km-x" onclick="keyModalClose()">&times;</button></div>'
      +'<div class="km-bd"><div class="muted" style="margin-bottom:12px">Use strong commercial models from inside this chat, on <b>your own account</b>. Your key is <b>encrypted on our server</b>, used only for your own requests, and <b>never shown again</b>. The model writes the analysis code; it still runs in our sandbox on your data — nothing leaves the platform except your prompt.</div>'
      +'<div id="kmProviders"><div class="muted">loading&hellip;</div></div>'
      +'<div class="muted" style="font-size:11px;margin-top:6px">Where to get a key: OpenAI &rarr; platform.openai.com &middot; Anthropic &rarr; console.anthropic.com &middot; Google &rarr; aistudio.google.com</div>'
      +'</div></div></div>'
      +'</div>';
  }
  // modality + splits
  html+='<div class="card"><h3>Modality mix</h3>'+bars(d.modality,'#0e7c66')+'</div>';
  // v3.1.4: sensor visualization — trajectory (GPS) or time-series (IMU/other)
  if(d.sensor_viz){
    var sv=d.sensor_viz;
    html+='<div class="card"><h3>'+(sv.kind==='trajectory'?'Trajectory — route shape':'Sensor signals over time')
      +' <span class="muted">('+esc(sv.file)+', '+esc(sv.n_points)+' points)</span></h3>'
      +'<img src="/api/dataset/sensorviz?slug='+encodeURIComponent(SLUG)+'&v='+Date.now()+'" '
      +'style="max-width:100%;border:1px solid #e3e7ef;border-radius:10px" alt="sensor visualization">'
      +(sv.kind==='trajectory'?'<div class="muted" style="margin-top:6px">Path drawn from lat/lon columns; color = speed where available; &#9679; start, &#9632; end.</div>':'')
      +'</div>';
  }
  if(d.splits&&Object.keys(d.splits).length)html+='<div class="card"><h3>Train / val / test split (images)</h3>'+bars(d.splits,'#7c3aed')+'</div>';
  // class distribution
  if(a.per_class&&Object.keys(a.per_class).length){
    html+='<div class="card"><h3>Class distribution <span class="muted">('+esc(a.count_kind||'')+', '+esc(a.type)+')</span>'
      +' <button onclick="editClassNames()" style="float:right;border:1px solid #c7d2fe;background:#eef2ff;color:#2563eb;font-size:12px;font-weight:600;padding:4px 10px;border-radius:7px;cursor:pointer">&#9998; Edit class names</button></h3>'
      +bars(a.per_class,'#2563eb')
      +'<div class="muted" style="margin-top:6px">labeled images: '+esc(a.labeled_images)+'</div>'
      +'<div id="cn-editor" style="display:none;margin-top:10px;border-top:1px dashed #cbd5e1;padding-top:10px"></div></div>';
  }else if((a.classes||[]).length){
    html+='<div class="card"><h3>Classes ('+esc(a.type)+')</h3><div class="muted">'+a.classes.map(esc).join(', ')+'</div>'
      +'<button onclick="editClassNames()" style="margin-top:8px;border:1px solid #c7d2fe;background:#eef2ff;color:#2563eb;font-size:12px;font-weight:600;padding:4px 10px;border-radius:7px;cursor:pointer">&#9998; Edit class names</button>'
      +'<div id="cn-editor" style="display:none;margin-top:10px;border-top:1px dashed #cbd5e1;padding-top:10px"></div></div>';
  }else{
    html+='<div class="card"><h3>Annotations</h3><div class="muted">none detected — this dataset has no labels yet (upload YOLO labels/ + data.yaml, COCO/VOC, or class subfolders to see class distribution).</div></div>';
  }
  // image stats
  var im=d.images||{};
  if(im.ok){
   html+='<div class="card"><h3>Image dimensions <span class="muted">(sampled '+esc(im.sampled)+')</span></h3>'
     +'<table class="mini"><tr><td><b>width</b></td><td>'+stat(im.width)+'</td></tr>'
     +'<tr><td><b>height</b></td><td>'+stat(im.height)+'</td></tr>'
     +'<tr><td><b>aspect (w/h)</b></td><td>'+stat(im.aspect)+'</td></tr>'
     +(im.filesize_kb?'<tr><td><b>file KB</b></td><td>'+stat(im.filesize_kb)+'</td></tr>':'')+'</table>'
     +'<div style="margin-top:10px"><b style="font-size:12px">Resolution (max side)</b>'+bars(im.resolution_hist,'#0891b2')+'</div>'
     +'<div style="margin-top:8px"><b style="font-size:12px">Aspect ratio</b>'+bars(im.aspect_hist,'#ca8a04')+'</div></div>';
  }
  // non-image modality details (video / audio / sensor / pointcloud / text)
  html+=modalityDetail(d.modality_detail||{});
  // sample grid
  if((d.sample_grid||[]).length){
   html+='<div class="card"><h3>Samples</h3><div class="grid">'+d.sample_grid.map(function(s){
     var u='/api/sample/'+encodeURIComponent(SLUG)+'/'+encodeURIComponent(s.file);
     return '<figure><a href="/api/img/'+encodeURIComponent(SLUG)+'/'+encodeURIComponent(s.file)+'" target="_blank"><img loading="lazy" src="'+u+'"></a><figcaption>'+esc(s.cls||s.file)+'</figcaption></figure>';
   }).join('')+'</div></div>';
  }
  b.innerHTML=html;
  agentHydrate();   // v3.8: restore this dataset's saved analysis conversation
  keyBoot();        // v3.10: restore model choice + which BYO keys are configured
 }catch(e){b.innerHTML='<div class="card warn">'+esc(e)+'</div>';}
}
load(0);
</script></body></html>'''
    # v3.8: no-store — the page ships its JS inline; a cached copy on a phone kept
    # rendering new API responses with old JS (prof saw missing plots/code blocks).
    return HTMLResponse(html.replace("__SLUG__", s),
                        headers={"Cache-Control": "no-store, max-age=0"})


@app.get("/gallery/{slug}", response_class=HTMLResponse)
def gallery(slug: str, page: int = 1, per_page: int = 24):
    """v3.0.35.1: Full-gallery view of all images in a slug, paginated.

    Each thumbnail is the bbox-rendered version (uses /api/sample/...).
    Click → opens the original full-res image via /api/img/...
    """
    if not re.match(r"^[A-Za-z0-9_.-]+$", slug):
        raise HTTPException(400, "bad slug")
    per_page = min(max(int(per_page), 1), 200)
    page = max(int(page), 1)
    offset = (page - 1) * per_page

    # Get registry info
    try:
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
        info = reg["datasets"].get(slug, {})
        local = info.get("local_path")
    except Exception:
        raise HTTPException(404)
    if not local or not os.path.isdir(local):
        raise HTTPException(404, f"slug {slug} has no local_path")

    # Collect all unique filenames
    all_files = []
    seen = set()
    for p in sorted(Path(local).rglob("*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
            if p.name not in seen:
                seen.add(p.name)
                all_files.append(p.name)
    total = len(all_files)
    n_pages = max(1, (total + per_page - 1) // per_page)
    page = min(page, n_pages)
    offset = (page - 1) * per_page
    page_files = all_files[offset:offset + per_page]

    # Build HTML
    annot = info.get("annotation", "?")
    src = info.get("source", "?")
    cards = []
    for fname in page_files:
        thumb_url = f"/api/sample/{slug}/{fname}"
        full_url  = f"/api/img/{slug}/{fname}"
        cards.append(f'''
        <div class="card">
          <a href="{full_url}" target="_blank">
            <img src="{thumb_url}" alt="{fname}" loading="lazy"/>
          </a>
          <div class="caption">{fname}</div>
        </div>''')

    # Pagination links
    def page_link(p):
        return f'<a href="/gallery/{slug}?page={p}&per_page={per_page}">{p}</a>'
    nav_pages = []
    # Show: 1, prev, current-2..current+2, next, last
    show_set = {1, n_pages, page}
    for p in range(max(1, page-2), min(n_pages, page+2)+1):
        show_set.add(p)
    sorted_pages = sorted(show_set)
    prev_p = None
    nav = []
    for p in sorted_pages:
        if prev_p is not None and p - prev_p > 1:
            nav.append('<span class="gap">…</span>')
        if p == page:
            nav.append(f'<span class="current">{p}</span>')
        else:
            nav.append(page_link(p))
        prev_p = p
    nav_html = ' '.join(nav)

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>{slug} — gallery (page {page}/{n_pages})</title>
<style>
  body {{ font-family: -apple-system, sans-serif; margin: 0; padding: 20px; background: #f5f5f7; color: #333; }}
  header {{ background: #fff; padding: 16px 20px; border-radius: 12px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  header h1 {{ margin: 0 0 8px 0; font-size: 22px; }}
  header .meta {{ color: #666; font-size: 14px; }}
  header a {{ color: #06c; text-decoration: none; }}
  header a:hover {{ text-decoration: underline; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 16px; }}
  .card {{ background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.08); transition: transform 0.15s; }}
  .card:hover {{ transform: translateY(-2px); box-shadow: 0 4px 10px rgba(0,0,0,0.12); }}
  .card img {{ width: 100%; height: 180px; object-fit: cover; display: block;
    background: linear-gradient(100deg, #e8e8ee 30%, #f7f7fb 50%, #e8e8ee 70%);
    background-size: 200% 100%; animation: shim 1.1s linear infinite; }}
  .card img.ld {{ animation: none; background: #eee; }}
  @keyframes shim {{ to {{ background-position: -200% 0; }} }}
  .spin {{ display: inline-block; width: 12px; height: 12px; border: 2px solid #c7d2fe;
    border-top-color: #2563eb; border-radius: 50%; animation: sp .8s linear infinite;
    vertical-align: -2px; margin-right: 4px; }}
  @keyframes sp {{ to {{ transform: rotate(360deg); }} }}
  .card .caption {{ padding: 8px 10px; font-size: 11px; color: #888; word-break: break-all; }}
  nav.pagination {{ text-align: center; margin: 24px 0; }}
  nav.pagination a, nav.pagination span {{ display: inline-block; padding: 6px 12px; margin: 0 3px; border-radius: 6px; font-size: 14px; }}
  nav.pagination a {{ background: #fff; color: #06c; text-decoration: none; border: 1px solid #ddd; }}
  nav.pagination a:hover {{ background: #06c; color: #fff; }}
  nav.pagination .current {{ background: #06c; color: #fff; font-weight: 600; }}
  nav.pagination .gap {{ color: #999; }}
</style>
</head>
<body>
<div style="margin:0 0 12px"><a href="/slugs" style="display:inline-block;text-decoration:none;background:#eef2ff;color:#2563eb;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px">&larr; Back to Datasets</a></div>
<header>
  <h1>📂 {slug}</h1>
  <div class="meta">
    {total} unique images · page {page}/{n_pages} ({per_page}/page)
    · annotation: <code>{annot}</code>
    · source: <code>{src}</code>
    · <a href="/slugs">← back to all datasets</a>
  </div>
  <div id="ldbar" class="meta" style="margin-top:6px;color:#2563eb"><span class="spin"></span>
    retrieving thumbnails&hellip; <span id="ldn">0</span>/{len(page_files)}
    <span style="color:#94a3b8">(each preview is rendered with its boxes on first view)</span></div>
</header>

<nav class="pagination">{nav_html}</nav>

<div class="grid">
  {''.join(cards) if cards else '<p>No images on this page.</p>'}
</div>

<nav class="pagination">{nav_html}</nav>
<script>
// v3.9.2 (prof's ask): visible progress while thumbnails are being retrieved.
var _imgs=[].slice.call(document.querySelectorAll('.card img')),_done=0;
function _bump(){{ _done++;
  var n=document.getElementById('ldn'); if(n)n.textContent=_done;
  if(_done>=_imgs.length){{ var b=document.getElementById('ldbar');
    if(b){{ b.innerHTML='&#10003; all '+_imgs.length+' previews loaded';
            setTimeout(function(){{ b.style.display='none'; }},1500); }} }} }}
_imgs.forEach(function(im){{
  if(im.complete&&im.naturalWidth>0){{ im.classList.add('ld'); _bump(); }}
  else {{ im.addEventListener('load',function(){{ im.classList.add('ld'); _bump(); }});
         im.addEventListener('error',function(){{ im.classList.add('ld'); _bump(); }}); }}
}});
</script>
</body>
</html>'''
    return HTMLResponse(html)


# ----------------------------------------------------------------------------
# v3.0.39.x: synthetic-image galleries — direct file serving (no registry slug)
# Serves images generated by synth_cutpaste.py and synth_diffusion.py so the
# user can visually evaluate synthetic quality directly from the dashboard.
# ----------------------------------------------------------------------------
_SYNTH_KINDS = {
    "flux":      REPO / "results" / "framework" / "synth_diffusion" / "images",
    "cutpaste":  REPO / "results" / "framework" / "synth_cutpaste"  / "images",
    # v3.60.0: species-era output (label ids are cwd12 ids named by species);
    # the two dirs above hold legacy-vocabulary output.
    "flux_species":     REPO / "results" / "framework" / "synth_diffusion_species" / "images",
    "cutpaste_species": REPO / "results" / "framework" / "synth_cutpaste" / "composed_species" / "images",
}


@app.get("/synth/raw/{kind}/{filename}")
def synth_raw_image(kind: str, filename: str):
    """Serve a single synthetic image file (full-resolution)."""
    if kind not in _SYNTH_KINDS:
        raise HTTPException(404, f"unknown synth kind {kind!r}")
    if not re.match(r"^[A-Za-z0-9_.-]+\.(jpg|jpeg|png|JPG|JPEG|PNG)$", filename):
        raise HTTPException(400, "bad filename")
    p = _SYNTH_KINDS[kind] / filename
    if not p.is_file():
        raise HTTPException(404)
    return FileResponse(str(p), media_type="image/jpeg")


@app.get("/synth/{kind}", response_class=HTMLResponse)
def synth_gallery(kind: str, page: int = 1, per_page: int = 36):
    """Paginated gallery of synthetic images (FLUX or cut-paste)."""
    if kind not in _SYNTH_KINDS:
        raise HTTPException(404, f"unknown synth kind {kind!r} — "
                                  f"try {list(_SYNTH_KINDS)}")
    per_page = min(max(int(per_page), 1), 200)
    page = max(int(page), 1)
    src_dir = _SYNTH_KINDS[kind]
    if not src_dir.is_dir():
        return HTMLResponse(
            f"<h2>No synthetic images for {kind} yet</h2>"
            f"<p>Expected directory: <code>{src_dir}</code></p>"
            f"<p>Once the corresponding job (v3.0.39 FLUX or v3.0.38 cut-paste) "
            f"writes images here, refresh this page.</p>")

    files = sorted(
        (p.name for p in src_dir.iterdir()
         if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")),
    )
    total = len(files)
    n_pages = max(1, (total + per_page - 1) // per_page)
    page = min(page, n_pages)
    offset = (page - 1) * per_page
    page_files = files[offset:offset + per_page]

    # also surface the corresponding YOLO labels count (sanity check that
    # synth has GT, not just images) and a sample montage if present
    labels_dir = src_dir.parent / "labels"
    n_labels = len(list(labels_dir.glob("*.txt"))) if labels_dir.is_dir() else 0
    montage = src_dir.parent / "sample_montage.jpg"
    montage_card = ""
    if montage.is_file() and offset == 0:
        montage_card = f'''
        <div class="card montage">
          <a href="/synth/raw/{kind}/../sample_montage.jpg" target="_blank">
            <img src="/synth/montage/{kind}" alt="contact sheet"/>
          </a>
          <div class="caption">📊 sample montage (6×6 contact sheet)</div>
        </div>'''

    cards = []
    for fname in page_files:
        url = f"/synth/raw/{kind}/{fname}"
        cards.append(f'''
        <div class="card">
          <a href="{url}" target="_blank">
            <img src="{url}" alt="{fname}" loading="lazy"/>
          </a>
          <div class="caption">{fname}</div>
        </div>''')

    # pagination
    def page_link(p):
        return f'<a href="/synth/{kind}?page={p}&per_page={per_page}">{p}</a>'
    show = sorted({1, n_pages, page} |
                  set(range(max(1, page-2), min(n_pages, page+2)+1)))
    nav = []
    prev = None
    for p in show:
        if prev is not None and p - prev > 1:
            nav.append('<span class="gap">…</span>')
        nav.append(f'<span class="current">{p}</span>' if p == page
                   else page_link(p))
        prev = p
    nav_html = ' '.join(nav)

    kind_pretty = {"flux": "FLUX.1-Fill (v3.0.39 layout-conditioned)",
                   "cutpaste": "Cut-paste (v3.0.38 GT-anchored)"}[kind]
    other = "cutpaste" if kind == "flux" else "flux"

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>synth · {kind} (page {page}/{n_pages})</title>
<style>
  body {{ font-family: -apple-system, sans-serif; margin: 0; padding: 20px; background: #f5f5f7; color: #333; }}
  header {{ background: #fff; padding: 16px 20px; border-radius: 12px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  header h1 {{ margin: 0 0 8px 0; font-size: 22px; }}
  header .meta {{ color: #666; font-size: 14px; }}
  header a {{ color: #06c; text-decoration: none; }}
  header a:hover {{ text-decoration: underline; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 16px; }}
  .card {{ background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.08); transition: transform 0.15s; }}
  .card.montage {{ grid-column: 1 / -1; }}
  .card:hover {{ transform: translateY(-2px); box-shadow: 0 4px 10px rgba(0,0,0,0.12); }}
  .card img {{ width: 100%; height: 240px; object-fit: cover; display: block; background: #eee; }}
  .card.montage img {{ height: auto; max-height: 800px; object-fit: contain; }}
  .card .caption {{ padding: 8px 10px; font-size: 11px; color: #666; word-break: break-all; }}
  nav.pagination {{ text-align: center; margin: 24px 0; }}
  nav.pagination a, nav.pagination span {{ display: inline-block; padding: 6px 12px; margin: 0 3px; border-radius: 6px; font-size: 14px; }}
  nav.pagination a {{ background: #fff; color: #06c; text-decoration: none; border: 1px solid #ddd; }}
  nav.pagination a:hover {{ background: #06c; color: #fff; }}
  nav.pagination .current {{ background: #06c; color: #fff; font-weight: 600; }}
  nav.pagination .gap {{ color: #999; }}
</style>
</head>
<body>
<header>
  <h1>🧪 Synthetic images · {kind_pretty}</h1>
  <div class="meta">
    <strong>{total}</strong> images · {n_labels} YOLO label files · page {page}/{n_pages}
    · <a href="/synth/{other}">switch to {other}</a>
    · <a href="/">← dashboard home</a>
  </div>
</header>

<nav class="pagination">{nav_html}</nav>

<div class="grid">
  {montage_card}{''.join(cards) if cards else '<p>No images on this page.</p>'}
</div>

<nav class="pagination">{nav_html}</nav>
</body>
</html>'''
    return HTMLResponse(html)


@app.get("/synth/montage/{kind}")
def synth_montage(kind: str):
    """Serve the 6x6 sample_montage.jpg produced by the synth scripts."""
    if kind not in _SYNTH_KINDS:
        raise HTTPException(404)
    p = _SYNTH_KINDS[kind].parent / "sample_montage.jpg"
    if not p.is_file():
        raise HTTPException(404, "no montage yet")
    return FileResponse(str(p), media_type="image/jpeg")




# ----------------------------------------------------------------------------
# v3.0.41 Phase 0 — /audit gallery (REDESIGNED 2026-05-25 per user feedback)
# The original /audit served pre-baked 6×N montage JPEGs which crushed
# per-image quality and lacked per-class navigation. This rewrite serves
# every image individually at native resolution and organises navigation
# around the 12 cwd12 species so a reviewer can answer, for each species:
#   1. What does the ORIGINAL cwd12 labelled data look like?
#   2. What did we DO to FLUX for this class (prompt, training, etc.)?
#   3. What did FLUX OUTPUT for this class? Does it match the species?
# ----------------------------------------------------------------------------
import re as _re_audit
from typing import List as _List_audit, Tuple as _Tuple_audit

# v3.0.99.52: class names legitimately contain spaces / dashes / dots / parens
# ("Carpet weed", "Crab Grass", "grass weeds - v2 release"). The old
# ^[A-Za-z0-9_]+$ guard 400'd every such class → the WHOLE view+review workflow
# (detail page /classes/{cls}, /thumb_reg, exemplar POST, exemplars_export) was
# unreachable for multi-word weed classes the agent actually collected — they
# showed on the landing but clicking them returned 400. Relax to an allowlist
# that still bars the only dangerous chars: path separators (/ \) and HTML/quote
# chars (< > "). cls is used ONLY as a single path component (dir/{cls}.jsonl),
# so with no separator no traversal is possible; a bare '..' is a harmless stem.
_RE_CLS_OK = _re_audit.compile(r"^[\w .()\-'&,+]{1,128}$")


def _cls_ok(cls: str) -> bool:
    """Validate a class-name path param (allows spaces; bars separators/HTML)."""
    return bool(cls) and _RE_CLS_OK.match(cls) is not None

# v3.60.0: the cwd12 classes are the twelve species, in cwd12 id order. The
# legacy labels this list used to hold named the ids alphabetically and were
# wrong for every id except PricklySida; /classes, /audit and the stats panels
# joined other datasets' real names onto them, so e.g. real ragweed shared a
# page with cwd12 Sicklepod boxes.
_CWD12 = list(CWD12_SPECIES)
# The botanical binomial for each cwd12 species, shown beside the class name.
_CWD12_BINOMIAL = dict(CWD12_BINOMIAL)
# Legacy labels that are not themselves a species key. As a /classes URL they
# can only be an old dashboard link to a cwd12 class, so they redirect to that
# species when no registered class carries the name.
_LEGACY_ONLY_LABELS = {lab: legacy_to_species(lab) for lab in CWD12_LEGACY_LABELS
                       if lab not in CWD12_SPECIES}


def _species_label(sp: str, legacy: str = "") -> str:
    """Human-facing name of a cwd12 species, with the legacy label secondary."""
    name = CWD12_COMMON.get(sp, sp)
    if legacy and legacy != sp:
        return f"{name} (legacy label: {legacy})"
    return name


# ----------------- registry class index (canonical -> [(slug, cid, raw)]) ----
import re as _re_canon

# v3.0.113: explicit same-species synonyms (alnum-lowercased key → canonical
# class). Consolidates near-duplicates the harvester created from differently
# worded source labels. Keep this list HIGH-CONFIDENCE only (true same
# species), not fuzzy guesses.
# v3.60.0: cwd12 species are matched by species_of (which already folds
# "Carpet weed" into Carpetweed), so the carpetweed entry is gone. Crabgrass
# and nutsedge are not cwd12 species; their spellings used to merge through the
# legacy list and now merge here.
_CLASS_SYNONYMS = {
    "weeds": "Weed",                       # generic plural → generic singular
    "grassweedsv2release": "GrassWeeds",   # Roboflow version-suffix leaked into name
    "partheniumhysterophorous": "Parthenium",
    "crabgrass": "Crabgrass",
    "nutsedge": "Nutsedge",
}


def _canon_class(raw: str) -> str:
    """Normalize a REAL class name from the registry to its canonical form: a
    cwd12 species via species_of, else PascalCase of the input. A cwd12 copy's
    classes never pass through here; _slug_class_entries names them by id."""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    alnum = _re_canon.sub(r'[^A-Za-z0-9]', '', raw).lower()
    if not alnum:
        return ""
    if alnum in _CLASS_SYNONYMS:           # v3.0.113 same-species merge
        return _CLASS_SYNONYMS[alnum]
    sp = species_of(raw)                   # v3.60.0: species, not legacy label
    if sp:
        return sp
    parts = _re_canon.split(r'[^A-Za-z0-9]+', raw)
    return "".join(p[:1].upper() + p[1:].lower() for p in parts if p)


def _slug_class_entries(slug: str, class_names) -> list:
    """[(canon, cid, raw)] for one registry slug, cid being the id IN ITS LABEL
    FILES. v3.60.0: a cwd12 copy is named by its id space (its stored
    class_names are ignored: cottonweed_holdout held four names over twelve-id
    files); a whole legacy list by the species of each id; any other slug by
    its real names."""
    space = CWD12_ID_SPACE.get(slug)
    if space is not None:
        return [(sp, cid, sp) for cid, sp in enumerate(space)]
    names = list(class_names or [])
    out = []
    for cid, raw in enumerate(names):
        canon = class_species(slug, cid, names) or _canon_class(raw)
        out.append((canon, cid, raw))
    return out


# v3.0.43.23 (user request): pseudo-classes that are NOT real species —
# they're PlantVillage image-VARIANT folders (color/grayscale/segmented) or
# junk folder names mis-extracted as class_names by the harvester. They have
# no meaningful per-class thumbnail and pollute /classes. Filtered out of the
# class index entirely. Matched on lowercased-alphanumeric form so case and
# punctuation don't matter. Source data stays on disk; only the bogus
# "class" is hidden.
_JUNK_CLASS_ALNUM = frozenset({
    "color", "grayscale", "segmented", "nonsegmentedv2",
    "cropimages", "somemoreimages", "testcropimage",
})


def _is_junk_class(canon: str) -> bool:
    """True if `canon` is a known non-species pseudo-class to hide."""
    if not canon:
        return False
    # v3.0.113: pure-numeric / single-char names are leftover YOLO class indices
    # (e.g. "0","1","2","3") — never a real species. Hide them from /classes.
    s = canon.strip()
    if s.isdigit() or len(s) <= 1:
        return True
    return _re_canon.sub(r'[^A-Za-z0-9]', '', canon).lower() in _JUNK_CLASS_ALNUM


_registry_index_cache: dict = {}   # v3.0.109: per-domain {domain: {ts, index, empty_slugs}}
_REG_INDEX_TTL = float(os.environ.get("REG_INDEX_TTL_SEC", "15"))

def _load_registry_index(domain: str = "weed") -> dict:
    """Returns {canon_class_name: [(slug, class_id, raw_name), ...]} for `domain`.
    Side-effect populates the per-domain cache's 'empty_slugs' (slugs with local
    data but missing class_names) — surfaces metadata-gap.

    v3.0.109: domain-scoped + per-domain cache (default "weed" = unchanged).
    Source is `db.get_registry(domain=...)` (Mongo authoritative, JSON fallback
    treats untagged slugs as the weed default). Short-TTL cached per domain so a
    single /classes render never re-queries 355×."""
    now = time.time()
    ce = _registry_index_cache.get(domain)
    if ce and (now - ce["ts"]) < _REG_INDEX_TTL and ce["index"]:
        return ce["index"]
    try:
        from . import db as _db
        reg = _db.get_registry(domain=domain)
    except Exception:
        # last-resort direct file read (should rarely happen — db has its own
        # JSON fallback already)
        try:
            with open(REGISTRY_PATH) as f:
                reg = json.load(f)
        except Exception:
            return (ce or {}).get("index", {})
    idx: dict = {}
    empty: list = []
    # v3.0.114: don't nag about junk-verdicted slugs in the metadata-gap banner
    # (a slug the user marked ✗ junk shouldn't demand a backfill).
    try:
        _vd = _slug_verdict_state()
    except Exception:
        _vd = {}
    for slug, info in (reg.get("datasets") or {}).items():
        if _vd.get(slug) == "junk":
            continue
        cn = info.get("class_names") or []
        lp = info.get("local_path") or ""
        has_local = bool(lp and os.path.isdir(lp))
        if not cn and slug not in CWD12_ID_SPACE:
            if has_local:
                empty.append(slug)
            continue
        if not has_local:
            continue
        for canon, cid, raw in _slug_class_entries(slug, cn):
            if not canon:
                continue
            if _is_junk_class(canon):   # v3.0.43.23: hide non-species pseudo-classes
                continue
            idx.setdefault(canon, []).append((slug, cid, raw))
    _registry_index_cache[domain] = {"ts": now, "index": idx, "empty_slugs": empty}
    return idx


def _registry_empty_slugs(domain: str = "weed") -> list:
    _load_registry_index(domain)
    return list((_registry_index_cache.get(domain) or {}).get("empty_slugs", []))


_pool_cache_dir = REPO / "results" / "framework" / "cache" / "class_pool"
# v3.60.0: pools written before the index was keyed by species hold legacy-
# label classes (a pool named Ragweed held cwd12 Sicklepod boxes); entries
# without this marker are rebuilt instead of served.
_POOL_KEY_SPACE = "species"
_pool_cache_dir.mkdir(parents=True, exist_ok=True)


def _scandir_subdirs(d: Path, cap: int = 600) -> list:
    """Return subdirectories of `d`, scanning at most `cap` entries. A flat
    image dir (no subdirs) bails after `cap` os.scandir entries instead of
    enumerating tens of thousands of files — this is the bound that keeps
    folder discovery from stat-storming on Lustre."""
    subs: list = []
    try:
        with os.scandir(d) as it:
            n = 0
            for e in it:
                n += 1
                if n > cap:
                    break
                try:
                    if e.is_dir():
                        subs.append(Path(e.path))
                except Exception:
                    pass
    except Exception:
        pass
    return subs


def _find_class_folder(lpp: Path, raw: str, max_depth: int = 3,
                       max_visit: int = 400):
    """Bounded BFS for a directory named `raw` (case-insensitive) under lpp.
    v3.0.43.22e: replaces the brittle hardcoded-wrapper list (Dataset/,
    PlantVillage/, data/train/, Rice_Image_Dataset/, …). Real slugs nest
    class folders under arbitrary wrapper names (PlantDiseasesDataset/Apple,
    Agricultural-crops/almond, BangladeshiCrops/BangladeshiCrops/Crop___Disease/
    Potato). BFS descends only into container dirs via _scandir_subdirs (so a
    flat image dir is cheap), capped at max_visit dir-stats total."""
    raw_l = raw.lower()
    from collections import deque
    q = deque([(lpp, 0)])
    visited = 0
    while q and visited < max_visit:
        d, depth = q.popleft()
        subs = _scandir_subdirs(d)
        for sd in subs:
            visited += 1
            if sd.name.lower() == raw_l:
                return sd
            if visited >= max_visit:
                return None
        if depth < max_depth:
            # descend breadth-first into the first 40 container dirs
            for sd in subs[:40]:
                q.append((sd, depth + 1))
    return None


def _find_label_dirs(local_p: Path, max_dirs: int = 64) -> list:
    """Return YOLO `labels/` directories under local_p WITHOUT a full-tree
    rglob. v3.0.43.22: the old code did `local_p.rglob('*.txt')` which on
    classification slugs (108K-434K images, NO labels/ at all) walked the
    entire Lustre tree and took 70-85s PER CLASS — prewarm of 267 classes
    took 5-6 hours. Here we probe only the common bounded locations:

        local_p/labels
        local_p/<split>/labels          (train/valid/test/...)
        local_p/<wrapper>/<split>/labels (2-level nesting)

    A classification slug returns [] instantly, so the caller skips it."""
    # v3.0.43.22b: NEVER iterate a dir full of image files. The first cut
    # descended into every depth-1 child, so a flat {lp}/{class}/*.jpg
    # classification slug triggered tens of thousands of .is_dir() stats on
    # Lustre (AppleAppleScab took 5 min). Now: depth-1 checks only
    # {child}/labels (one stat each), and we descend a level deeper ONLY
    # into known split/wrapper dirs (train/valid/data/dataset/…) which hold
    # a handful of subdirs, never raw images.
    _SPLIT_HINTS = {
        "train", "training", "valid", "validation", "val", "test", "testing",
        "images", "data", "dataset", "yolo", "splits", "obj_train_data",
        "obj_val_data", "obj_test_data",
    }
    found: list = []
    d0 = local_p / "labels"
    if d0.is_dir():
        found.append(d0)
    try:
        for child in local_p.iterdir():
            if not child.is_dir() or child.name == "labels":
                continue
            d1 = child / "labels"
            if d1.is_dir():
                found.append(d1)
                if len(found) >= max_dirs:
                    return found
            elif child.name.lower() in _SPLIT_HINTS:
                # cheap descent: split dirs contain few subdirs, not raw imgs
                try:
                    for gchild in child.iterdir():
                        if gchild.is_dir():
                            d2 = gchild / "labels"
                            if d2.is_dir():
                                found.append(d2)
                                if len(found) >= max_dirs:
                                    return found
                except Exception:
                    pass
    except Exception:
        pass
    return found


def _reg_pool_for_class(cls: str, per_slug_cap: int = 200,
                         include_junk: bool = False,
                         max_scan_per_slug: int = 4000) -> list:
    """For each slug containing `cls`, sample up to per_slug_cap images whose
    label has a bbox of that class_id. Cached on disk by registry mtime.

    v3.0.43: by default exclude slugs marked '✗ junk' via /slugs UI.
    Pass include_junk=True to override.

    v3.0.43.22c: max_scan_per_slug bounds how many label .txt files we READ
    per slug before giving up — a per-class-folder detection slug
    (kg_karagwaanntreasure: 23 folders × ~1-2K txt = 20K+ files) otherwise
    made every disease class read tens of thousands of files. The landing
    thumb no longer calls this at all (it uses the class-folder name); this
    cap only protects the class-detail view."""
    idx = _load_registry_index()
    entries = idx.get(cls, [])
    if not entries:
        return []
    if not include_junk:
        verdicts = _slug_verdict_state()
        entries = [(s, c, r) for s, c, r in entries if verdicts.get(s) != "junk"]
        if not entries:
            return []
    try:
        reg_mtime = int(REGISTRY_PATH.stat().st_mtime) if REGISTRY_PATH.exists() else 0
    except Exception:
        reg_mtime = 0
    cache_fp = _pool_cache_dir / f"{cls}.json"
    if cache_fp.is_file():
        try:
            cached = json.loads(cache_fp.read_text())
            if (cached.get("reg_mtime") == reg_mtime and cached.get("cap") == per_slug_cap
                    and cached.get("key_space") == _POOL_KEY_SPACE):
                return cached.get("entries", [])
        except Exception:
            pass
    try:
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
    except Exception:
        return []
    out: list = []
    for slug, cid, _raw in entries:
        info = (reg.get("datasets") or {}).get(slug) or {}
        lp = info.get("local_path")
        if not lp or not os.path.isdir(lp):
            continue
        local_p = Path(lp)
        n_added = 0
        # v3.0.43.22: bounded label-dir probe — NO full-tree rglob. A
        # classification slug (no labels/ anywhere) yields [] instantly.
        label_dirs = _find_label_dirs(local_p)
        if not label_dirs:
            continue
        n_scanned = 0
        try:
            for ldir in label_dirs:
                if n_added >= per_slug_cap or n_scanned >= max_scan_per_slug:
                    break
                try:
                    lbls = sorted(ldir.glob("*.txt"))
                except Exception:
                    continue
                for lbl in lbls:
                    n_scanned += 1
                    if n_scanned >= max_scan_per_slug:
                        break
                    try:
                        txt = lbl.read_text(errors="ignore")
                    except Exception:
                        continue
                    has = False
                    for line in txt.splitlines():
                        p = line.split()
                        if p and p[0].isdigit() and int(p[0]) == cid:
                            has = True
                            break
                    if not has:
                        continue
                    img_path = None
                    for ext in (".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".JPEG"):
                        cand = Path(str(lbl).replace("/labels/", "/images/")).with_suffix(ext)
                        if cand.is_file():
                            img_path = cand
                            break
                    if img_path is None:
                        continue
                    out.append({
                        "kind": "reg", "slug": slug,
                        "fname": img_path.name, "cid": cid,
                    })
                    n_added += 1
                    if n_added >= per_slug_cap:
                        break
        except Exception as e:
            log.warning(f"reg pool walk fail {slug}/{cls}: {e}")
    try:
        cache_fp.write_text(json.dumps({
            "reg_mtime": reg_mtime, "cap": per_slug_cap, "entries": out,
            "key_space": _POOL_KEY_SPACE,
        }))
    except Exception:
        pass
    return out

# FLUX setup as actually used in v3.0.39 (vanilla text-to-image).
# Mirrors weed_optimizer_framework/tools/synth_diffusion.SPECIES_PROMPT.
# v3.60.0: kept as a record, keyed by the legacy label each prompt was written
# for. The images were labelled with that label's position, which is the cwd12
# id of a different species for 11 of the 12 prompts.
_FLUX_SPECIES_PROMPT = {
    "Carpetweeds":    "a carpetweed plant, small green sprawling weed",
    "Crabgrass":      "a crabgrass plant, spreading grassy weed",
    "Eclipta":        "an eclipta weed plant, green leaves",
    "Goosegrass":     "a goosegrass plant, flat rosette grassy weed",
    "Morningglory":   "a morningglory weed, heart-shaped leaves vine",
    "Nutsedge":       "a nutsedge plant, upright grass-like weed",
    "PalmerAmaranth": "a palmer amaranth pigweed plant, broadleaf weed",
    "PricklySida":    "a prickly sida weed plant, broadleaf",
    "Purslane":       "a purslane plant, fleshy red-stemmed weed",
    "Ragweed":        "a ragweed plant, lobed green leaves",
    "Sicklepod":      "a sicklepod weed plant, paired oval leaflets",
    "SpottedSpurge":  "a spotted spurge plant, low mat-forming weed",
}
_FLUX_PROMPT_SUFFIX = (", top-down view, cotton field soil background, daylight, "
                       "photorealistic, sharp focus")
_AUDIT_LEGACY_NOTE = (
    "The crop-bank folders and the FLUX prompts were named with the legacy cwd12 labels, "
    "an alphabetical list that is right only for Prickly sida. Each class here is the "
    "species of a cwd12 id, shown with the legacy label its folder and prompt carry. "
    "Bank crops were filed by name from several datasets, so a folder can also hold "
    "crops of other species.")

# Filesystem roots
_BANK_DIR = REPO / "results" / "framework" / "synth_cutpaste" / "object_bank"
_SPECIES_BANK_DIR = REPO / "results" / "framework" / "synth_cutpaste" / "object_bank_species"
_FLUX_IMG_DIR = REPO / "results" / "framework" / "synth_diffusion" / "images"
_FLUX_LBL_DIR = REPO / "results" / "framework" / "synth_diffusion" / "labels"
_FLUX_SP_IMG_DIR = REPO / "results" / "framework" / "synth_diffusion_species" / "images"
_FLUX_SP_LBL_DIR = REPO / "results" / "framework" / "synth_diffusion_species" / "labels"
_FLUX_SPECIES_PREFIX = "fluxsp_"   # synth_diffusion.FLUX_SPECIES_PREFIX


# v3.60.0: the dashboard shows the bank the pipeline reads
# (synth_cutpaste.default_bank_dir: the species bank once it is marked, else
# the legacy one). Its crops are keyed 'banksp/<species>/<fn>'; 'bank/...'
# always names the legacy object_bank/, so no key is read against the wrong
# bank (crop file names repeat across the two).
def _bank_root() -> Path:
    return bank_in_use(_BANK_DIR, _SPECIES_BANK_DIR)


def _bank_kind(root: Optional[Path] = None) -> str:
    root = _bank_root() if root is None else root
    return "banksp" if Path(root) == _SPECIES_BANK_DIR else "bank"


def _bank_root_for_kind(kind: str) -> Path:
    return _SPECIES_BANK_DIR if kind == "banksp" else _BANK_DIR


def _flux_img_path(fn: str) -> Path:
    """Species-era FLUX files carry _FLUX_SPECIES_PREFIX (v3.60.0)."""
    if fn.startswith(_FLUX_SPECIES_PREFIX):
        return _FLUX_SP_IMG_DIR / fn
    return _FLUX_IMG_DIR / fn


def _bank_dir_name(cls: str):
    """Folder of the bank in use that holds `cls`, or None. v3.60.0: the
    legacy bank's folders are legacy labels, so a species reads its legacy
    folder there and its own name in the species bank. A legacy-only label
    (Crabgrass, Nutsedge, ...) as a real class name gets no folder: its legacy
    folder holds crops of the species it translates to."""
    root = _bank_root()
    if cls in CWD12_SPECIES:
        return bank_folder_for(root, cls)
    if bank_vocabulary(root) == "species":
        return None
    return None if cls in _LEGACY_ONLY_LABELS else cls


def _flux_cid(cls: str):
    """Label id FLUX images use for `cls` (the cwd12 id), or None."""
    return CWD12_SPECIES.index(cls) if cls in CWD12_SPECIES else None


def _bank_files(cls: str) -> _List_audit[str]:
    bdir = _bank_dir_name(cls)
    if bdir is None:
        return []
    root = _bank_root()
    d = root / bdir
    if not d.is_dir():
        return []
    return sorted(p.name for p in d.iterdir()
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def _flux_files_for_class(cls: str) -> _List_audit[_Tuple_audit[str, list]]:
    """List of (filename, [list of (cx,cy,bw,bh) bboxes of this class])."""
    cid = _flux_cid(cls)
    if cid is None:
        return []
    out = []
    # v3.60.0: legacy and species-era output; file names do not collide
    lbls = [lb for d in (_FLUX_LBL_DIR, _FLUX_SP_LBL_DIR) if d.is_dir()
            for lb in sorted(d.glob("*.txt"))]
    for lbl in lbls:
        try:
            content = lbl.read_text().splitlines()
        except Exception:
            continue
        boxes = []
        for line in content:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                lcid = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
            except ValueError:
                continue
            if lcid == cid:
                boxes.append((cx, cy, bw, bh))
        if boxes:
            img_name = lbl.stem + ".jpg"
            if (lbl.parent.parent / "images" / img_name).is_file():
                out.append((img_name, boxes))
    return out


# ---------------------------------------------------------------- raw serving
@app.get("/audit/raw/banksp/{cls}/{filename}")
def audit_raw_banksp(cls: str, filename: str):
    """v3.60.0: a crop of the species bank (object_bank_species/)."""
    return _serve_bank_crop(_SPECIES_BANK_DIR, cls, filename)


@app.get("/audit/raw/bank/{cls}/{filename}")
def audit_raw_bank(cls: str, filename: str):
    return _serve_bank_crop(_BANK_DIR, cls, filename)


def _serve_bank_crop(root: Path, cls: str, filename: str):
    if not _cls_ok(cls):
        raise HTTPException(400, "bad class name")
    if not _re_audit.match(r"^[A-Za-z0-9_.-]+\.(png|jpg|jpeg|PNG|JPG|JPEG)$", filename):
        raise HTTPException(400, "bad filename")
    p = root / cls / filename
    if not p.is_file():
        raise HTTPException(404)
    ext = p.suffix.lower()
    media = "image/png" if ext == ".png" else "image/jpeg"
    return FileResponse(str(p), media_type=media)


@app.get("/audit/raw/flux/{filename}")
def audit_raw_flux(filename: str):
    if not _re_audit.match(r"^[A-Za-z0-9_.-]+\.(jpg|jpeg|JPG|JPEG)$", filename):
        raise HTTPException(400, "bad filename")
    p = _flux_img_path(filename)
    if not p.is_file():
        raise HTTPException(404)
    return FileResponse(str(p), media_type="image/jpeg")


# ---------------------------------------------------------------- HTML shell
_AUDIT_CSS = """
  body { font-family: -apple-system, "PingFang SC", "Helvetica Neue", sans-serif;
         margin: 0; padding: 24px; background: #f4f4f7; color: #1c1c1e; }
  header { background: #fff; padding: 20px 24px; border-radius: 12px;
           margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.07); }
  header h1 { margin: 0 0 4px 0; font-size: 22px; }
  header .sub { color: #666; font-size: 14px; }
  header a { color: #06c; text-decoration: none; }
  header a:hover { text-decoration: underline; }
  .crumbs { color: #888; font-size: 13px; margin-bottom: 10px; }
  .crumbs a { color: #06c; text-decoration: none; }
  section { background: #fff; padding: 20px 24px; border-radius: 12px;
            margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.07); }
  section h2 { margin: 0 0 6px 0; font-size: 18px; }
  section .desc { color: #555; font-size: 13px; margin: 0 0 14px 0; }
  .grid-classes { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
                  gap: 14px; }
  .class-card { background: #fafafa; border-radius: 10px; overflow: hidden;
                box-shadow: 0 1px 2px rgba(0,0,0,0.06); transition: transform 0.15s;
                text-decoration: none; color: inherit; display: block; }
  .class-card:hover { transform: translateY(-2px); box-shadow: 0 4px 10px rgba(0,0,0,0.12); }
  .class-card img { width: 100%; height: 160px; object-fit: cover; display: block; background: #eee; }
  .class-card .name { padding: 8px 12px 4px; font-weight: 600; font-size: 14px; }
  .class-card .zh { padding: 0 12px; color: #666; font-size: 12px; }
  .class-card .counts { padding: 4px 12px 10px; color: #888; font-size: 11px; font-family: ui-monospace, monospace; }
  .grid-imgs { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
               gap: 12px; }
  .img-card { background: #fafafa; border-radius: 8px; overflow: hidden;
              box-shadow: 0 1px 2px rgba(0,0,0,0.06); }
  .img-card a { display: block; }
  .img-card img { width: 100%; height: 240px; object-fit: contain; background: #fff;
                  display: block; cursor: zoom-in; }
  .img-card .meta { padding: 6px 10px; color: #888; font-size: 11px;
                    font-family: ui-monospace, monospace; word-break: break-all; }
  .method-box { background: #fdf6e3; border-left: 4px solid #d4a017;
                padding: 14px 18px; border-radius: 6px; margin-bottom: 16px; }
  .method-box code { background: #fff7e0; padding: 2px 6px; border-radius: 3px;
                     font-size: 13px; }
  .method-row { display: flex; gap: 12px; margin-top: 6px; font-size: 14px; }
  .method-row .k { color: #666; min-width: 110px; }
  .method-row .v { color: #222; font-family: ui-monospace, monospace; }
"""


# ---------------------------------------------------------------- /audit landing
@app.get("/audit", response_class=HTMLResponse)
def audit_landing():
    cards = []
    total_bank = 0
    total_flux = 0
    for cls in _CWD12:
        bank = _bank_files(cls)
        flux = _flux_files_for_class(cls)
        bdir = _bank_dir_name(cls)
        total_bank += len(bank)
        total_flux += len(flux)
        # thumbnail = first bank image if available, else placeholder
        if bank:
            thumb = f"/audit/raw/{_bank_kind()}/{bdir}/{bank[0]}"
        else:
            thumb = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='220' height='160'%3E%3Crect width='220' height='160' fill='%23ccc'/%3E%3Ctext x='50%25' y='50%25' text-anchor='middle' dy='.3em' fill='%23666' font-size='14'%3Eno samples%3C/text%3E%3C/svg%3E"
        zh = _CWD12_BINOMIAL.get(cls, "")
        cards.append(f'''
        <a class="class-card" href="/audit/class/{cls}">
          <img src="{thumb}" alt="{cls}" loading="lazy"/>
          <div class="name">{_species_label(cls)}</div>
          <div class="zh">{zh} · legacy label {bdir}</div>
          <div class="counts">bank {len(bank)}  ·  flux {len(flux)}</div>
        </a>''')

    html = f'''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Audit — cwd12 data and FLUX output</title>
<style>{_AUDIT_CSS}</style>
</head><body>
<header>
  <h1>🔬 Data audit — real cwd12 crops beside FLUX synthetic output</h1>
  <div class="sub">
    <strong>{total_bank}</strong> real crops · <strong>{total_flux}</strong> FLUX synthetic
    with a target class · <strong>{len(_CWD12)}</strong> species
    · <a href="/audit/method">📘 Method — FLUX configuration, training, current status</a>
    · <a href="/">← Dashboard home</a>
  </div>
</header>
<section>
  <h2>Browse by class</h2>
  <p class="desc">Open any class card for its detail view: real cwd12 crops on the left, FLUX output for that class on the right,
     and the prompt and method used for it at the foot. Every image is at native resolution; click to enlarge.</p>
  <p class="desc">{_AUDIT_LEGACY_NOTE}</p>
  <div class="grid-classes">{''.join(cards)}</div>
</section>
</body></html>'''
    return HTMLResponse(html)


# ---------------------------------------------------------------- /audit/method
@app.get("/audit/method", response_class=HTMLResponse)
def audit_method():
    rows = []
    for cid, cls in enumerate(_CWD12):
        legacy = species_to_legacy(cls)
        prompt = _FLUX_SPECIES_PROMPT.get(legacy, "") + _FLUX_PROMPT_SUFFIX
        rows.append(f"<tr><td>{cid}</td><td><strong>{_species_label(cls)}</strong> "
                    f"({_CWD12_BINOMIAL.get(cls,'')})</td><td>{legacy}</td>"
                    f"<td><code>{prompt}</code></td></tr>")
    table = ("<table><tr><th>cwd12 id</th><th>species of the id</th>"
             "<th>legacy label the prompt was written for</th><th>prompt</th></tr>"
             + "".join(rows) + "</table>")

    html = f'''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FLUX methodology</title>
<style>{_AUDIT_CSS}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #eee; }}
  td:first-child {{ width: 200px; }}
  code {{ background: #f4f4f7; padding: 2px 5px; border-radius: 3px; font-size: 12px; }}
  .ko {{ color: #c00; }}
  .ok {{ color: #080; }}
</style>
</head><body>
<header>
  <h1>📘 FLUX methodology and current status</h1>
  <div class="sub"><a href="/audit">← back to audit</a></div>
</header>

<section>
  <h2>Every FLUX attempt in this project</h2>
  <p class="desc">Every FLUX attempt to date and what came of it. Failures are recorded, not hidden.</p>
  <ul>
    <li><strong>v3.0.39</strong> vanilla text-to-image (the prompt list on this page) —
        <span class="ko">falsified visually</span>: a text prompt is not enough for FLUX to produce the correct
        cwd12 species — Goosegrass came out as a cactus, Ragweed as pink flowers.</li>
    <li><strong>v3.0.39.1</strong> CUDA OOM fixed with enable_model_cpu_offload —
        <span class="ko">5 min per image</span>, so 600 images was not viable; killed at 42.</li>
    <li><strong>v3.0.39.2</strong> BioCLIP 2 backbone trialled —
        <span class="ko">classifier-head accuracy 0.615</span>, below general DINOv2 (0.667); hypothesis falsified.</li>
    <li><strong>v3.0.39.3</strong> 2x V100 multi-GPU —
        <span class="ko">failed after 9 minutes</span> on multi-GPU placement.</li>
    <li><strong>v3.0.39.4</strong> bank canonical mapping fix —
        <span class="ok">all 12 bank classes present</span>, but Goosegrass still looks wrong and is under review.
        (The folder is named with the legacy label Goosegrass, cwd12 id 3, which is Spotted spurge.)</li>
    <li><strong>v3.0.41 Phase 0</strong> (current) bank rebuild SLURM job —
        <span class="ok">complete</span>. Phase 1, the LoRA fine-tune, <strong>waits until the bank
        has been reviewed for correctness</strong>.</li>
  </ul>
</section>

<section>
  <h2>The FLUX configuration these runs actually used</h2>
  <div class="method-box">
    <div class="method-row"><span class="k">Model</span>
        <span class="v">black-forest-labs/FLUX.1-Fill-dev (bf16, ~24 GB)</span></div>
    <div class="method-row"><span class="k">Inference mode</span>
        <span class="v">text-to-image with a mask — pseudo-inpainting, repainting inside the mask</span></div>
    <div class="method-row"><span class="k">LoRA fine-tune</span>
        <span class="v ko">none — vanilla weights, which is why the species come out wrong</span></div>
    <div class="method-row"><span class="k">Resolution</span>
        <span class="v">768 x 768</span></div>
    <div class="method-row"><span class="k">Inference steps</span>
        <span class="v">28</span></div>
    <div class="method-row"><span class="k">guidance_scale</span>
        <span class="v">30.0</span></div>
    <div class="method-row"><span class="k">Class sampling</span>
        <span class="v">intended to favour weak classes (cwd12_class_counts.json); measured as
        near-uniform, so it did not take effect</span></div>
  </div>
</section>

<section>
  <h2>The prompt used for each class</h2>
  <p class="desc">Every species prompt is appended with <code>{_FLUX_PROMPT_SUFFIX}</code></p>
  <p class="desc">{_AUDIT_LEGACY_NOTE} Each prompt names the plant of its legacy label, while its box
     carries the cwd12 id, so prompt and label disagree for every row except Prickly sida.
     The v3.0.39 synthetic set is mislabelled by construction and must not be reused.</p>
  {table}
</section>

<section>
  <h2>Planned: Phase 1 LoRA fine-tune, once the bank passes review</h2>
  <p>Following the recipe in the FLORA paper (arXiv 2508.21712):</p>
  <ul>
    <li>30 clean crops per class as the LoRA training set</li>
    <li>rank 32, alpha 16, 5 epochs, attention layers only</li>
    <li>8-bit AdamW, bfloat16, 512 squared, gradient checkpointing</li>
    <li>a class-specific trigger token, e.g. <code>cwd12-Goosegrass</code></li>
    <li>inference: mask a real bbox in a real cwd12 image and inpaint with LoRA + FLUX,
        giving both the right species and pixel-accurate boxes</li>
  </ul>
  <p><em>Not started. It waits until the bank has been confirmed correct on /audit.</em></p>
</section>
</body></html>'''
    return HTMLResponse(html)


# ---------------------------------------------------------------- /audit/class/{name}
@app.get("/audit/class/{cls}", response_class=HTMLResponse)
def audit_class(cls: str):
    if cls not in _CWD12:
        # v3.60.0: an old link names the legacy label; follow it when the label
        # is not itself a species key.
        if cls in _LEGACY_ONLY_LABELS:
            return RedirectResponse(url=f"/audit/class/{_LEGACY_ONLY_LABELS[cls]}")
        raise HTTPException(404, f"unknown cwd12 class {cls!r}")
    bank = _bank_files(cls)
    flux = _flux_files_for_class(cls)
    cid = _CWD12.index(cls)
    zh = _CWD12_BINOMIAL.get(cls, "")
    legacy = species_to_legacy(cls)
    bdir = _bank_dir_name(cls)
    prompt = _FLUX_SPECIES_PROMPT.get(legacy, "") + _FLUX_PROMPT_SUFFIX

    bkind = _bank_kind()
    bank_cards = "".join(
        f'<div class="img-card"><a href="/audit/raw/{bkind}/{bdir}/{fn}" target="_blank">'
        f'<img src="/audit/raw/{bkind}/{bdir}/{fn}" loading="lazy"/></a>'
        f'<div class="meta">{fn}</div></div>'
        for fn in bank)

    flux_cards = "".join(
        f'<div class="img-card"><a href="/audit/raw/flux/{fn}" target="_blank">'
        f'<img src="/audit/raw/flux/{fn}" loading="lazy"/></a>'
        f'<div class="meta">{fn} · {len(boxes)} bbox(es) of {cls}</div></div>'
        for fn, boxes in flux)

    html = f'''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{cls} — audit</title>
<style>{_AUDIT_CSS}</style>
</head><body>
<header>
  <div class="crumbs"><a href="/audit">← All classes</a></div>
  <h1>{_species_label(cls)} <span style="color:#888;font-size:18px;">/ {zh}</span></h1>
  <div class="sub">
    cwd12 class_id <code>{cid}</code>
    · legacy label <code>{legacy}</code>
    · <strong>{len(bank)}</strong> real crops
    · <strong>{len(flux)}</strong> FLUX outputs containing this class
  </div>
</header>

<section>
  <h2>1 · Real cwd12 data — crops cut from human-labelled boxes</h2>
  <p class="desc">{len(bank)} crops of this class, cut from cwd12's own annotated boxes.
     This is the training source for the LoRA fine-tune and for the classifier head, and the
     ground-truth reference the synthetic images are judged against.
     Click any crop for the full-resolution PNG.</p>
  <div class="grid-imgs">{bank_cards or '<p style="color:#888">No crops for this class yet.</p>'}</div>
</section>

<section>
  <h2>2 · What FLUX was asked to do for this class</h2>
  <div class="method-box">
    <div class="method-row"><span class="k">Stage</span>
        <span class="v">v3.0.39 vanilla text-to-image, no LoRA fine-tune</span></div>
    <div class="method-row"><span class="k">Does FLUX know this species?</span>
        <span class="v">No. This is general text-to-image and
        <strong>FLUX was never fine-tuned on cwd12</strong> — it is inferring the plant from the
        prompt text, which is the root cause of v3.0.39's failure.</span></div>
    <div class="method-row"><span class="k">Prompt used</span>
        <span class="v">written for the legacy label {legacy}; the boxes carry id {cid}, which is
        {_species_label(cls)}</span></div>
  </div>
  <pre style="background:#f4f4f7;padding:12px 16px;border-radius:6px;font-size:13px;overflow-x:auto;">{prompt}</pre>
  <p class="desc">Planned next (Phase 1): train a class-specific LoRA on 30 of the real crops in
     section 1, with the trigger token <code>cwd12-{cls}</code>, to teach FLUX this species.
     {_AUDIT_LEGACY_NOTE}
     <a href="/audit/method">Full method →</a></p>
</section>

<section>
  <h2>3 · FLUX output — synthetic images carrying a box of this class</h2>
  <p class="desc">Of the 42 synthetic images v3.0.39 produced, <strong>{len(flux)}</strong> carry a
     <strong>{cls}</strong> box. Each opens at native resolution so you can judge for yourself
     whether what FLUX drew is really {_species_label(cls)}.</p>
  <div class="grid-imgs">{flux_cards or '<p style="color:#888">No FLUX output contains this class — the weak-class sampling bias never took effect, so some classes were not covered.</p>'}</div>
</section>
</body></html>'''
    return HTMLResponse(html)


# ----------------------------------------------------------------------------
# v3.0.42 — /classes Roboflow-Lite human verification UI (2026-05-26)
#
# Per user direction:
#   "我们其实不管做FLUX还是其他的 最重要的问题是先确保该分类的数据集没问题…
#    每次新采集的数据集都按类分类… 可以点进类里面来人眼核实数据集的质量…
#    可以自己选择标注box… 一个小的roboflow私人版本… 最重要的就是这些榜样
#    数据集 因为如果没有确定的高质量对应分类数据集以及标注框的话我们后面的
#    所有都是白做"
#
# v1 (this commit) ships:
#   GET  /classes                — landing page, all known species
#   GET  /classes/{cls}          — per-class viewer with ✓ ✗ buttons + filters
#   POST /api/exemplar/{cls}     — record a verification verdict
#   GET  /api/exemplar/{cls}     — return current verdict map for class
#   GET  /thumb/{kind}/{cls}/{file}?w=256
#                                — cached thumbnail (huge speedup vs raw)
#
# v2 (later) will add in-browser bbox draw/correct.
# ----------------------------------------------------------------------------

import hashlib as _hl
import json as _json
import re as _re_cls
import time as _time_cls
from typing import Dict as _Dict_cls, List as _List_cls

_CLS_EXEMPLAR_DIR = REPO / "results" / "framework" / "class_exemplars"
_CLS_EXEMPLAR_DIR.mkdir(parents=True, exist_ok=True)

# v3.0.43: slug-level verdict log (separate from class-level exemplar log).
# Users can mark whole slugs as ✓ keep / ✗ junk / 🤔 unsure — used to hide
# garbage from /classes by default and speed up audit.
_SLUG_VERDICT_FILE = REPO / "results" / "framework" / "slug_verdicts.jsonl"
_SLUG_VERDICT_FILE.parent.mkdir(parents=True, exist_ok=True)


def _slug_verdict_state() -> dict:
    """Replay slug_verdicts.jsonl → {slug: latest_verdict}.
    verdict ∈ {keep, junk, unsure}. 'clear' removes the slug entry."""
    state: dict = {}
    if not _SLUG_VERDICT_FILE.is_file():
        return state
    try:
        for line in _SLUG_VERDICT_FILE.read_text().splitlines():
            if not line.strip():
                continue
            ev = _json.loads(line)
            slug = ev.get("slug", "")
            v = ev.get("verdict", "")
            if not slug or not v:
                continue
            if v == "clear":
                state.pop(slug, None)
            else:
                state[slug] = v
    except Exception:
        pass
    return state

_THUMB_DIR = REPO / "results" / "framework" / "cache" / "thumbs"
_THUMB_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- thumbnails
def _thumb_path_for(kind: str, cls: str, fname: str, w: int) -> Path:
    safe = _re_cls.sub(r'[^A-Za-z0-9_.-]', '_', f"{kind}__{cls}__{fname}_{w}")
    return _THUMB_DIR / (safe + ".jpg")


def _source_for(kind: str, cls: str, fname: str) -> Optional[Path]:
    """Resolve the underlying source file for a thumbnail request.
    kind = 'bank'   → synth_cutpaste/object_bank/{cls}/{fname}
    kind = 'banksp' → synth_cutpaste/object_bank_species/{cls}/{fname} (v3.60.0)
    kind = 'flux'  → synth_diffusion[_species]/images/{fname}  (cls ignored — just locates file)
    """
    if kind in ("bank", "banksp"):
        p = _bank_root_for_kind(kind) / cls / fname
        return p if p.is_file() else None
    if kind == "flux":
        p = _flux_img_path(fname)
        return p if p.is_file() else None
    return None


@app.get("/thumb/{kind}/{cls}/{filename}")
def thumb_serve(kind: str, cls: str, filename: str, w: int = 256):
    """Serve a cached small thumbnail (default 256px). Huge speedup vs raw on
    /ocean. Cache key includes mtime so source changes invalidate."""
    if kind not in ("bank", "banksp", "flux"):
        raise HTTPException(400)
    if not _cls_ok(cls):
        raise HTTPException(400)
    if not _re_cls.match(r'^[A-Za-z0-9_.-]+\.(png|jpg|jpeg|PNG|JPG|JPEG)$', filename):
        raise HTTPException(400)
    if not 64 <= w <= 1024:
        w = 256
    src = _source_for(kind, cls, filename)
    if src is None:
        raise HTTPException(404)
    cache = _thumb_path_for(kind, cls, filename, w)
    if (not cache.is_file()) or (cache.stat().st_mtime < src.stat().st_mtime):
        try:
            from PIL import Image as _Im
            im = _Im.open(src).convert("RGB")
            im.thumbnail((w, w), _Im.LANCZOS)
            tmp = cache.with_suffix(".tmp.jpg")
            im.save(tmp, "JPEG", quality=86, optimize=True)
            os.replace(tmp, cache)
        except Exception as e:
            log.warning(f"thumb generate fail {src}: {e}")
            return FileResponse(str(src), media_type="image/jpeg")
    return FileResponse(
        str(cache), media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=604800"},
    )


# -------- registry-source thumb / raw with target-class bbox highlighted -----
def _render_class_thumb(img_path: Path, label_path: Optional[Path],
                        target_cid: int, out: Path, max_width: int) -> bool:
    """Draw target class bboxes in red, others in dim gray, then thumbnail."""
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return False
    h, w = img.shape[:2]
    if label_path is not None:
        for cid, (cx, cy, bw, bh) in parse_yolo_labels(label_path):
            x1 = int(max(0, (cx - bw / 2) * w))
            y1 = int(max(0, (cy - bh / 2) * h))
            x2 = int(min(w, (cx + bw / 2) * w))
            y2 = int(min(h, (cy + bh / 2) * h))
            if cid == target_cid:
                color = (0, 0, 220); thick = max(3, w // 150)
            else:
                color = (140, 140, 140); thick = max(1, w // 400)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    if w > max_width * 2:
        scale = (max_width * 2) / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    tmp = out.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    try:
        from PIL import Image as _Im
        im = _Im.open(tmp).convert("RGB")
        im.thumbnail((max_width, max_width), _Im.LANCZOS)
        out.parent.mkdir(parents=True, exist_ok=True)
        im.save(out, "JPEG", quality=86, optimize=True)
    finally:
        try: tmp.unlink()
        except FileNotFoundError: pass
    return True


@app.get("/thumb_reg/{slug}/{cls}/{filename}")
def thumb_reg_serve(slug: str, cls: str, filename: str, w: int = 256):
    """Cached thumb of a registry-slug image with target-class bbox in red."""
    if not _re_cls.match(r'^[A-Za-z0-9_.-]+$', slug):
        raise HTTPException(400, "bad slug")
    if not _cls_ok(cls):
        raise HTTPException(400, "bad cls")
    if "/" in filename or ".." in filename or filename.startswith("."):
        raise HTTPException(400, "bad fname")
    if not 64 <= w <= 1024:
        w = 256
    idx = _load_registry_index()
    pair = next(((s, c) for s, c, _ in idx.get(cls, []) if s == slug), None)
    if pair is None:
        raise HTTPException(404, "class not in this slug")
    _, target_cid = pair
    found = find_image_in_slug(slug, filename)
    if found is None:
        raise HTTPException(404, "image not found")
    img_path, local_p = found
    # v3.60.0: the target id is part of the key, so a thumb cached when this
    # class name meant another id is never served for the new one.
    safe = _re_cls.sub(r'[^A-Za-z0-9_.-]', '_',
                       f"reg__{slug}__{cls}__c{target_cid}__{filename}_{w}")
    cache = _THUMB_DIR / (safe + ".jpg")
    if (not cache.is_file()) or (cache.stat().st_mtime < img_path.stat().st_mtime):
        lbl = find_label_for_image(img_path, local_p)
        ok = _render_class_thumb(img_path, lbl, target_cid, cache, w)
        if not ok:
            return FileResponse(str(img_path), media_type="image/jpeg")
    return FileResponse(
        str(cache), media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=604800"},
    )


@app.get("/raw_reg/{slug}/{cls}/{filename}")
def raw_reg_serve(slug: str, cls: str, filename: str):
    """Full-res image with target-class bbox highlighted (cached on disk)."""
    if not _re_cls.match(r'^[A-Za-z0-9_.-]+$', slug):
        raise HTTPException(400)
    if not _cls_ok(cls):
        raise HTTPException(400)
    if "/" in filename or ".." in filename or filename.startswith("."):
        raise HTTPException(400)
    idx = _load_registry_index()
    pair = next(((s, c) for s, c, _ in idx.get(cls, []) if s == slug), None)
    if pair is None:
        raise HTTPException(404)
    _, target_cid = pair
    found = find_image_in_slug(slug, filename)
    if found is None:
        raise HTTPException(404)
    img_path, local_p = found
    lbl = find_label_for_image(img_path, local_p)
    out_dir = REPO / "results" / "framework" / "cache" / "reg_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = _re_cls.sub(r'[^A-Za-z0-9_.-]', '_',
                       f"{slug}__{cls}__c{target_cid}__{filename}")   # v3.60.0: id in key
    out = out_dir / (safe + ".jpg")
    if (not out.is_file()) or (out.stat().st_mtime < img_path.stat().st_mtime):
        ok = _render_class_thumb(img_path, lbl, target_cid, out, max_width=1600)
        if not ok:
            return FileResponse(str(img_path), media_type="image/jpeg")
    return FileResponse(str(out), media_type="image/jpeg")


# ---------------------------------------------------------------- exemplar log
# v3.60.0: the logs are not rewritten. A log written before v3.60.0 is named by
# the class its /classes page had then (a legacy label for the cwd12 group,
# which mixed species) and its events record only {img, verdict, ts}; each such
# event is re-keyed at read time by the species of its source. Events written
# since record "class" and are taken as they are.
_HOLDOUT_LEGACY_NAMES = list(CWD12_LEGACY_LABELS[2:6])
# ^ the four names cottonweed_holdout was registered with before v3.60.0; the
#   old pool picked holdout boxes by their position (ids 0-3 of the files).


def _exemplar_file(cls: str) -> Path:
    return _CLS_EXEMPLAR_DIR / f"{cls}.jsonl"


def _legacy_entry_class(logged_as: str, img_key: str) -> str:
    """Class of an exemplar event that records no "class": the species of its
    source when that is a cwd12 class, else the name it was logged under."""
    parts = str(img_key).split("/")
    kind = parts[0]
    legacy = logged_as in CWD12_LEGACY_LABELS
    if kind == "banksp" and len(parts) >= 3 and parts[1] in CWD12_SPECIES:
        return parts[1]   # species bank folders are species
    if kind in ("bank", "flux"):
        # bank folders and FLUX label ids use the legacy vocabulary
        if kind == "bank" and len(parts) >= 3 and parts[1] in CWD12_LEGACY_LABELS:
            return legacy_to_species(parts[1])
        return legacy_to_species(logged_as) if legacy else logged_as
    slug = parts[1] if kind == "reg" and len(parts) >= 3 else kind
    if slug == "cottonweed_holdout" and logged_as in _HOLDOUT_LEGACY_NAMES:
        return CWD12_ID_SPACE[slug][_HOLDOUT_LEGACY_NAMES.index(logged_as)]
    if legacy and slug in CWD12_ID_SPACE:
        return legacy_to_species(logged_as)
    if legacy:
        try:
            info = (_get_cached_registry().get("datasets") or {}).get(slug) or {}
        except Exception:
            info = {}
        if is_legacy_label_list(info.get("class_names") or []):
            return legacy_to_species(logged_as)
    # any other slug: the log name was a real name folded onto a legacy label
    return species_of(logged_as) or logged_as


_exemplar_index_cache: dict = {"sig": None, "index": {}}


def _exemplar_index() -> dict:
    """{class: {img_key: (latest verdict, log file stem)}} over every log,
    replayed in time order. Cached until a log file changes."""
    try:
        files = sorted(_CLS_EXEMPLAR_DIR.glob("*.jsonl"))
        sig = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    except Exception:
        return _exemplar_index_cache["index"]
    if sig == _exemplar_index_cache["sig"]:
        return _exemplar_index_cache["index"]
    events = []
    memo: dict = {}
    for fi, fp in enumerate(files):
        logged_as = fp.stem
        try:
            with open(fp) as f:
                for n, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = _json.loads(line)
                    except Exception:
                        continue
                    if "img" not in ev or "verdict" not in ev:
                        continue
                    img = ev["img"]
                    k = ev.get("class")
                    if not k:
                        mk = (logged_as, str(img).split("/", 2)[0],
                              str(img).split("/", 2)[1] if str(img).count("/") >= 2 else "")
                        if mk not in memo:
                            memo[mk] = _legacy_entry_class(logged_as, img)
                        k = memo[mk]
                    try:
                        ts = float(ev.get("ts") or 0)
                    except Exception:
                        ts = 0.0
                    events.append((ts, fi, n, k, img, ev["verdict"], logged_as))
        except Exception:
            continue
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    idx: dict = {}
    for _ts, _fi, _n, k, img, verdict, logged_as in events:
        idx.setdefault(k, {})[img] = (verdict, logged_as)
    _exemplar_index_cache["sig"] = sig
    _exemplar_index_cache["index"] = idx
    return idx


def _exemplar_state(cls: str) -> _Dict_cls[str, str]:
    """Replay the logs -> {img_key: latest verdict} for class `cls`."""
    return {img: v for img, (v, _la) in _exemplar_index().get(cls, {}).items()}


def _exemplar_append(cls: str, events: list) -> int:
    """Append verdict events for `cls` to its log. v3.60.0: every event records
    "class", so the read side never has to guess its vocabulary. A legacy-only
    label (a page opened before v3.60.0) is refused rather than logged as a
    class of its own."""
    if cls in _LEGACY_ONLY_LABELS and cls not in _load_registry_index():
        raise HTTPException(409, f"class {cls!r} is now {_LEGACY_ONLY_LABELS[cls]!r}; "
                                 f"reload /classes/{_LEGACY_ONLY_LABELS[cls]}")
    fp = _exemplar_file(cls)
    fp.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(fp, "a") as f:
        for ev in events:
            f.write(_json.dumps({**ev, "class": cls}) + "\n")
            n += 1
    return n


@app.get("/api/exemplar/{cls}")
def api_exemplar_get(cls: str):
    if not _cls_ok(cls):
        raise HTTPException(400)
    return JSONResponse(_exemplar_state(cls))


@app.post("/api/exemplar/{cls}")
async def api_exemplar_post(cls: str, payload: dict = Body(...)):
    if not _cls_ok(cls):
        raise HTTPException(400)
    img = payload.get("img", "")
    verdict = payload.get("verdict", "")
    if not isinstance(img, str) or not isinstance(verdict, str):
        raise HTTPException(400, "missing img/verdict")
    if verdict not in ("exemplar", "bad", "rebox", "clear"):
        raise HTTPException(400, "verdict must be exemplar|bad|rebox|clear")
    if "/" in img and not _re_cls.match(r'^[A-Za-z0-9_./-]+$', img):
        raise HTTPException(400, "bad img path chars")
    ev = {
        "img": img, "verdict": verdict,
        "ts": _time_cls.time(),
        "ts_h": _time_cls.strftime("%Y-%m-%d %H:%M:%S UTC", _time_cls.gmtime()),
    }
    _exemplar_append(cls, [ev])
    return JSONResponse({"ok": True, **ev})


@app.post("/api/exemplar_bulk/{cls}")
async def api_exemplar_bulk(cls: str, payload: dict = Body(...)):
    """v3.0.111: apply one verdict to MANY images at once (one-click select-all
    for a clean class). Body: {verdict, imgs:[key,...]}. Appends one event per
    img to the same jsonl the per-image endpoint uses (latest-wins replay)."""
    if not _cls_ok(cls):
        raise HTTPException(400)
    verdict = payload.get("verdict", "")
    imgs = payload.get("imgs", [])
    if verdict not in ("exemplar", "bad", "rebox", "clear"):
        raise HTTPException(400, "verdict must be exemplar|bad|rebox|clear")
    if not isinstance(imgs, list) or not imgs:
        raise HTTPException(400, "imgs must be a non-empty list")
    if len(imgs) > 20000:
        raise HTTPException(400, "too many imgs")
    ts = _time_cls.time()
    tsh = _time_cls.strftime("%Y-%m-%d %H:%M:%S UTC", _time_cls.gmtime())
    evs = []
    for img in imgs:
        if not isinstance(img, str) or not img:
            continue
        if "/" in img and not _re_cls.match(r'^[A-Za-z0-9_./-]+$', img):
            continue
        evs.append({"img": img, "verdict": verdict, "ts": ts, "ts_h": tsh})
    n = _exemplar_append(cls, evs)
    return JSONResponse({"ok": True, "verdict": verdict, "count": n})


@app.post("/api/exemplar_markall/{cls}")
async def api_exemplar_markall(cls: str, payload: dict = Body(...)):
    """v3.0.118: mark the ENTIRE class pool with one verdict, server-side.
    Unlike /api/exemplar_bulk (which the client builds from rendered cards),
    this enumerates the full _class_image_pool on the server, so the detail
    page never has to render hundreds of cards just to "select all" — fixes the
    lag the user saw on big classes and guarantees the progress bar reaches
    100%. Body: {verdict}. Returns count actually written."""
    if not _cls_ok(cls):
        raise HTTPException(400)
    verdict = payload.get("verdict", "")
    if verdict not in ("exemplar", "bad", "clear"):
        raise HTTPException(400, "verdict must be exemplar|bad|clear")
    pool = _class_image_pool(cls)
    ts = _time_cls.time()
    tsh = _time_cls.strftime("%Y-%m-%d %H:%M:%S UTC", _time_cls.gmtime())
    evs = []
    for entry in pool:
        try:
            key = _pool_entry_urls(entry, cls)[0]
        except Exception:
            key = None
        if not key or not isinstance(key, str):
            continue
        evs.append({"img": key, "verdict": verdict, "ts": ts, "ts_h": tsh})
    n = _exemplar_append(cls, evs)
    return JSONResponse({"ok": True, "verdict": verdict, "count": n})


# ---- exemplar EXPORT: closes the human-in-loop circle ----
# Human ✓ marks → exportable manifest → downstream LoRA / curator training.

def _exemplar_export_entry(cls: str, img_key: str, logged_as: str = "") -> dict:
    """Resolve an exemplar key into a usable training entry.
    img_key formats:
      'bank/{cls}/{fname}'      → cropped object on transparent bg
      'flux/{fname}'            → FLUX synthetic full scene
      'reg/{slug}/{fname}'      → full real-bbox image
    Returns dict with kind, source_path (absolute), bbox_class_id (if reg),
    and direct URLs for the dashboard.

    v3.60.0: every entry carries "species" (the cwd12 species of `cls`, or
    None) and "logged_as" (the log file the verdict sits in), so a consumer
    can see where an old log's name differs from the species it now counts
    for."""
    tag = {"species": cls if cls in CWD12_SPECIES else None,
           "logged_as": logged_as or cls}
    parts = img_key.split("/", 2)
    if len(parts) < 2:
        return {"key": img_key, "error": "malformed_key", **tag}
    kind = parts[0]
    if kind in ("bank", "banksp") and len(parts) == 3:
        fn = parts[2]
        # 'bank': legacy object_bank folder (legacy label); 'banksp': species
        bdir = parts[1]
        p = _bank_root_for_kind(kind) / bdir / fn
        return {
            "key": img_key, "kind": "bank", "class": cls, "fname": fn,
            "bank": "species" if kind == "banksp" else "legacy",
            "path": str(p) if p.is_file() else None,
            "thumb_url": f"/thumb/{kind}/{bdir}/{fn}?w=256",
            "raw_url": f"/audit/raw/{kind}/{bdir}/{fn}", **tag,
        }
    if kind == "flux" and len(parts) >= 2:
        fn = parts[1] if len(parts) == 2 else parts[2]
        p = _flux_img_path(fn)
        return {
            "key": img_key, "kind": "flux", "class": cls, "fname": fn,
            "path": str(p) if p.is_file() else None,
            "thumb_url": f"/thumb/flux/{cls}/{fn}?w=256",
            "raw_url": f"/audit/raw/flux/{fn}", **tag,
        }
    if kind == "reg" and len(parts) == 3:
        slug = parts[1]
        fn = parts[2]
        # resolve class_id from registry index
        idx = _load_registry_index()
        pair = next(((s, c) for s, c, _ in idx.get(cls, []) if s == slug), None)
        cid = pair[1] if pair else None
        return {
            "key": img_key, "kind": "reg", "class": cls,
            "slug": slug, "fname": fn, "class_id_in_slug": cid,
            "thumb_url": f"/thumb_reg/{slug}/{cls}/{fn}?w=256",
            "raw_url": f"/raw_reg/{slug}/{cls}/{fn}", **tag,
        }
    return {"key": img_key, "error": "unknown_kind", "raw_kind": kind, **tag}


@app.get("/api/exemplars_export/{cls}")
def api_exemplars_export_class(cls: str):
    """Return all ✓ exemplar entries for a class as a usable manifest."""
    if not _cls_ok(cls):
        raise HTTPException(400)
    logged = _exemplar_index().get(cls, {})
    state = {k: v for k, (v, _la) in logged.items()}
    entries = [
        _exemplar_export_entry(cls, k, logged[k][1])
        for k, v in state.items() if v == "exemplar"
    ]
    return JSONResponse({
        "class": cls,
        "species": cls if cls in CWD12_SPECIES else None,
        "n_exemplars": len(entries),
        "n_bad": sum(1 for v in state.values() if v == "bad"),
        "n_rebox": sum(1 for v in state.values() if v == "rebox"),
        "exported_at": _time_cls.strftime(
            "%Y-%m-%d %H:%M:%S UTC", _time_cls.gmtime()),
        "entries": entries,
    })


@app.get("/api/exemplars_export")
def api_exemplars_export_all():
    """Full manifest: every class with at least one ✓ exemplar."""
    out: dict = {"by_class": {}, "total_exemplars": 0,
                 "exported_at": _time_cls.strftime(
                     "%Y-%m-%d %H:%M:%S UTC", _time_cls.gmtime())}
    # v3.60.0: iterate the re-keyed log index, so a class that has verdicts
    # but no longer appears in the registry is still exported.
    for cls, logged in sorted(_exemplar_index().items()):
        ex_keys = [k for k, (v, _la) in logged.items() if v == "exemplar"]
        if not ex_keys:
            continue
        out["by_class"][cls] = {
            "species": cls if cls in CWD12_SPECIES else None,
            "n_exemplars": len(ex_keys),
            "entries": [_exemplar_export_entry(cls, k, logged[k][1]) for k in ex_keys],
        }
        out["total_exemplars"] += len(ex_keys)
    out["n_classes_with_exemplars"] = len(out["by_class"])
    return JSONResponse(out)


# ---- slug-level verdicts: ✓ keep / ✗ junk / 🤔 unsure ----
@app.get("/api/slug_verdicts")
def api_slug_verdicts_all():
    """Return full {slug: verdict} map."""
    state = _slug_verdict_state()
    counts = {"keep": 0, "junk": 0, "unsure": 0}
    for v in state.values():
        counts[v] = counts.get(v, 0) + 1
    return JSONResponse({"verdicts": state, "counts": counts})


@app.post("/api/slug_verdict/{slug}")
def api_slug_verdict_post(slug: str, payload: dict = Body(...)):
    if not _re_cls.match(r'^[A-Za-z0-9_.-]+$', slug):
        raise HTTPException(400, "bad slug chars")
    verdict = payload.get("verdict", "")
    if verdict not in ("keep", "junk", "unsure", "clear"):
        raise HTTPException(400, "verdict must be keep|junk|unsure|clear")
    note = payload.get("note", "")
    if not isinstance(note, str):
        note = ""
    ev = {
        "slug": slug, "verdict": verdict,
        "note": note[:200],
        "ts": _time_cls.time(),
        "ts_h": _time_cls.strftime("%Y-%m-%d %H:%M:%S UTC", _time_cls.gmtime()),
    }
    with open(_SLUG_VERDICT_FILE, "a") as f:
        f.write(_json.dumps(ev) + "\n")
    # v3.0.116: lab-side writes get clobbered by the cluster→lab sync (which
    # pulls the cluster's slug_verdicts.jsonl). Mirror the verdict to the
    # cluster — where the harvest guard reads it (so junk isn't re-harvested)
    # AND where the sync pulls from — so it persists. Fire-and-forget so the
    # verdict button stays instant (don't block on the SSH).
    if _CLUSTER_SSH:
        try:
            import base64 as _b64, subprocess as _sp2
            _b = _b64.b64encode((_json.dumps(ev) + "\n").encode()).decode()
            # ONE remote command string (ssh joins extra argv with spaces, which
            # would break `bash -lc <cmd>`); mirror how _slurm passes it.
            _cmd = ("cd %s 2>/dev/null; echo %s | base64 -d >> results/framework/slug_verdicts.jsonl"
                    % (_shlex.quote(_CLUSTER_REPO), _b))
            _sp2.Popen(_ssh_cluster_prefix() + [_cmd],
                       stdout=_sp2.DEVNULL, stderr=_sp2.DEVNULL,
                       stdin=_sp2.DEVNULL, start_new_session=True)
        except Exception:
            pass
    # Verdict changed → invalidate per-class pool caches so junk slugs vanish
    # from /classes on next load.
    try:
        for p in _pool_cache_dir.glob("*.json"):
            try: p.unlink()
            except Exception: pass
    except Exception:
        pass
    return JSONResponse({"ok": True, **ev})


# ---- topic override: user/Brain corrects misclassified species ----
@app.get("/api/class_topic")
def api_class_topic_list():
    """Return the full override map."""
    return JSONResponse({
        "overrides": _load_topic_overrides(),
        "file": str(_CLASS_TOPIC_OVERRIDES_FILE),
        "valid_topics": ["cwd12", "weed", "disease", "pest", "crop", "other"],
    })


@app.post("/api/class_topic/{cls}")
async def api_class_topic_set(cls: str, payload: dict = Body(...)):
    """Set topic for a specific class.
    Topic must be one of: cwd12 | weed | disease | pest | crop | other | _clear_.
    _clear_ removes the override (falls back to keyword heuristic).

    Future autonomous agent: after Brain LLM classifies a new species, it
    POSTs here to persist. User can override too via /classes UI."""
    if not _cls_ok(cls):
        raise HTTPException(400, "bad class name chars")
    topic = payload.get("topic", "")
    if topic not in ("cwd12", "weed", "disease", "pest", "crop", "other", "_clear_"):
        raise HTTPException(400, "invalid topic")
    ok = _save_topic_override(cls, topic)
    if not ok:
        raise HTTPException(500, "save failed")
    return JSONResponse({
        "ok": True, "cls": cls, "topic": topic,
        "effective_topic": _class_topic(cls),
    })


# ---- refresh: invalidate all caches so next /classes load re-scans -------
# ===========================================================
# /control — operator-facing cluster control panel (v3.0.43.4)
# ===========================================================
# User asked: don't make me depend on Claude to deploy / restart / browse
# cluster state. Surface everything as a dashboard page that I can hit
# directly with a button.
# ===========================================================

def _shell(cmd: list, timeout: int = 15) -> dict:
    """Run a command, return {ok, stdout, stderr, returncode}."""
    import subprocess
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"ok": r.returncode == 0, "stdout": r.stdout,
                "stderr": r.stderr, "returncode": r.returncode}
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "stderr": "TIMEOUT",
                "returncode": -1}
    except Exception as e:
        return {"ok": False, "stdout": "", "stderr": str(e),
                "returncode": -2}


# v3.0.99.40: lab-server CONTROL mode. When the dashboard runs on the lab server
# (no SLURM), set CLUSTER_SSH so SLURM/cluster commands (sbatch/squeue/sacct/
# scancel) + sbatch scripts + job .out reads run ON the cluster over an SSH key.
# When unset (dashboard hosted on the cluster itself), everything runs locally.
import shlex as _shlex
_CLUSTER_SSH = os.environ.get("CLUSTER_SSH", "")  # e.g. byler@bridges2.psc.edu
_CLUSTER_REPO = os.environ.get(
    "CLUSTER_REPO", "/ocean/projects/cis240145p/byler/harry/weed_llm_benchmark")
_CLUSTER_KEY = os.environ.get(
    "CLUSTER_SSH_KEY", os.path.expanduser("~/.ssh/id_lab2cluster"))


def _ssh_cluster_prefix() -> list:
    # v3.0.99.41: Bridges-2 does NOT honor user-added authorized_keys (resets them)
    # → use PASSWORD auth via SSH_ASKPASS (env set in the service) + ControlMaster
    # multiplexing: the FIRST connection authenticates (password), all subsequent
    # commands reuse the persistent socket → no repeated auth → no login throttle
    # + fast. No -i/IdentitiesOnly/BatchMode (those would block password fallback).
    cm = os.path.expanduser("~/.ssh/cm-%r@%h:%p")
    return ["ssh", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=25", "-o", "ControlMaster=auto",
            "-o", f"ControlPath={cm}", "-o", "ControlPersist=12h", _CLUSTER_SSH]


def _slurm(cmd: list, timeout: int = 15) -> dict:
    """Run a SLURM/cluster command locally, or ON the cluster via SSH key when
    CLUSTER_SSH is set (lab-server control mode). cmd is an argv list."""
    if not _CLUSTER_SSH:
        return _shell(cmd, timeout)
    remote = "cd %s 2>/dev/null; %s" % (
        _shlex.quote(_CLUSTER_REPO),
        " ".join(_shlex.quote(a) for a in cmd))
    return _shell(_ssh_cluster_prefix() + [remote], timeout=max(timeout + 20, 35))


# v3.61.0: the Slurm names of an INC experiment's own runs and build (the
# driver's inc_<exp>_NNNN arrays, run_inc_build.sh's inc_build_<exp>;
# remote.exp_job_re). Stopping those is scancel of an experiment, R3
# (docs/INC_AUTOPILOT.md (d)): it goes through the policy gate and the
# executor (POST /api/inc/action/cancel), never through the route below.
_INC_EXP_JOB_RE = _re_cls.compile(
    r"^inc_(build_[A-Za-z0-9][A-Za-z0-9_-]{0,63}|[A-Za-z0-9][A-Za-z0-9_-]{0,63}_[0-9]{4})$")


@app.post("/api/cancel_job/{jobid}")
def api_cancel_job(jobid: str, request: Request):
    """Cancel a SLURM job by ID. Only allow cancelling job names we recognize
    as 'safe to interrupt' (agent jobs, not the dashboard itself)."""
    if not _re_cls.match(r'^[0-9]+$', jobid):
        raise HTTPException(400, "bad jobid")
    # Check job name to prevent self-killing
    sq = _slurm(["squeue", "-j", jobid, "-h", "-o", "%j"], timeout=8)
    name = (sq["stdout"] or "").strip()
    if not name:
        return JSONResponse({"ok": False, "msg": f"job {jobid} not in queue"})
    # Whitelist: agent jobs only. Don't cancel the dashboard from /control
    # (use restart_dashboard action for that instead).
    # v3.25.0: the round scheduler's own job names are on the list too. Its steps
    # were the only jobs the UI could not stop, so on 2026-08-29 two train steps
    # ran the full 12 h into a TIMEOUT that was diagnosable at epoch 3 and there
    # was no way to cancel them short of a shell on the cluster. A supervisor
    # that can detect a doomed step must be able to end it.
    # v3.61.0: the INC jobs too (inc_audit_<exp>, inc_relevance, inc_verify,
    # inc_plan), from a person with cluster access, recorded with their name.
    # An experiment's own runs and build are refused here: that is scancel of
    # an experiment (R3), which goes through the executor (_INC_EXP_JOB_RE).
    SAFE_PREFIXES = ("dl_known", "brain_hrv", "topic_bf", "smoke", "lora_",
                     "s2_dino", "rndtrain", "m1_merged", "brain_", "llm_",
                     "supervisor_", "vllm_", "inc_")
    if not any(name.startswith(p) for p in SAFE_PREFIXES):
        return JSONResponse({"ok": False, "msg":
            f"refuse to cancel {name!r} — only agent jobs cancellable from UI"})
    actor = None
    if name.startswith("inc_"):
        actor = _actor_from_request(request, trust_x_user=False)
        if not _can_use_cluster(actor):
            return JSONResponse({"ok": False, "msg":
                "cancelling an INC job needs cluster access"}, status_code=403)
        if _INC_EXP_JOB_RE.match(name):
            return JSONResponse({"ok": False, "msg":
                f"{name!r} is a run or the build of an INC experiment: stopping it is "
                f"scancel of an experiment (R3), which goes through the policy gate and "
                f"is recorded. Use the INC page's 'Pause and kill' (POST "
                f"/api/inc/action/cancel)."}, status_code=409)
    r = _slurm(["scancel", jobid], timeout=8)
    out = {"ok": r["ok"], "jobid": jobid, "name": name,
           "msg": r["stdout"] or r["stderr"] or "cancelled"}
    if actor is not None:
        _log_action("cancel_job", dict(out, actor=actor))
    return JSONResponse(out)


# Cluster-actions history log (append-only)
_ACTIONS_LOG = REPO / "results" / "framework" / "cluster_actions.jsonl"
_ACTIONS_LOG.parent.mkdir(parents=True, exist_ok=True)


def _log_action(action: str, result: dict):
    """Persist a /control action invocation for the history panel."""
    try:
        ev = {
            "ts": time.time(),
            "ts_h": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "action": action,
            "result": result,
        }
        with open(_ACTIONS_LOG, "a") as f:
            f.write(_json.dumps(ev) + "\n")
    except Exception as e:
        log.warning(f"action log fail: {e}")


# v3.0.84 (P0 — honesty instrumentation): resolve the REAL outcome of an action,
# not just "launched ok". sbatch → sacct/squeue; subprocess → pid liveness + log
# failure markers; refresh/restart → the immediate ok flag.
_action_status_cache: dict = {}   # jobid → terminal status (never changes once terminal)
_SACCT_TERMINAL = {
    "COMPLETED": "succeeded", "FAILED": "failed", "TIMEOUT": "failed",
    "CANCELLED": "failed", "OUT_OF_MEMORY": "failed", "NODE_FAIL": "failed",
    "DEADLINE": "failed", "PREEMPTED": "failed", "BOOT_FAIL": "failed",
}
_SACCT_ACTIVE = {"RUNNING", "PENDING", "REQUEUED", "RESIZING", "SUSPENDED", "COMPLETING"}
_LOG_FAIL_MARKERS = ("Traceback (most recent", "No module named", "command not found",
                     "FATAL", "FAILED", " Error:", "Killed", "OOM",
                     "raise ", "Exception:", "Errno")


def _sacct_state(jobid: str) -> str:
    """Main job-step State from sacct (e.g. COMPLETED/FAILED/TIMEOUT). '' if unknown."""
    r = _slurm(["sacct", "-j", jobid, "--format=State", "--noheader", "-P"], timeout=10)
    if not r["ok"]:
        return ""
    for ln in r["stdout"].splitlines():
        tok = ln.strip().split()
        if tok:
            return tok[0].upper()   # "CANCELLED by 123" → CANCELLED
    return ""


def _batch_sacct(jobids: list) -> dict:
    """v3.0.99.46: ONE sacct call for MANY jobids → {jobid: status}. Replaces the
    per-action SSH loop that made /api/action_history take ~19s in lab-control mode
    (30 actions × per-job SSH). status ∈ {succeeded, failed, running}; jobs not in
    sacct output are omitted (caller treats as 'launched')."""
    ids = sorted({str(j) for j in jobids if j})
    if not ids:
        return {}
    r = _slurm(["sacct", "-j", ",".join(ids),
                "--format=JobID,State", "--noheader", "-P"], timeout=20)
    if not r["ok"]:
        return {}
    out: dict = {}
    seen: set = set()
    tasks: dict = {}      # array base id -> [status or None per task row]
    for ln in r["stdout"].splitlines():
        parts = ln.split("|")
        if len(parts) < 2:
            continue
        jid = parts[0].split(".")[0].strip()   # main step (drop .batch/.extern)
        if not jid or jid in seen:
            continue
        seen.add(jid)
        state = parts[1].strip().upper().split()[0] if parts[1].strip() else ""
        st = (_SACCT_TERMINAL.get(state) or
              ("running" if state in _SACCT_ACTIVE else None))
        if st:
            out[jid] = st
        # v3.61.0: an array job is printed per task, "<id>_<task>" (a pending
        # range as "<id>_[2-9%2]"), never as the bare id that "Submitted batch
        # job N" names, so an array stayed "launched" for ever. Fold the tasks
        # into the base id: running while any task runs or waits, failed when
        # any failed, succeeded only when every task did; a task whose state is
        # neither leaves the whole array unresolved.
        base, sep, _task = jid.partition("_")
        if sep and base:
            tasks.setdefault(base, []).append(st)
    for base, sts in tasks.items():
        if base in out:
            continue
        if "running" in sts:
            out[base] = "running"
        elif None in sts:
            continue
        elif "failed" in sts:
            out[base] = "failed"
        else:
            out[base] = "succeeded"
    return out


def _pid_alive_nonzombie(pid) -> bool:
    """True only if pid exists AND is not a zombie. On Linux read /proc/<pid>/stat
    (state field after the ')'); 'Z' = zombie (exited, un-reaped) → treat as done.
    Falls back to os.kill(pid,0) where /proc is unavailable."""
    try:
        pid = int(pid)
    except (ValueError, TypeError):
        return False
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        state = st.rsplit(") ", 1)[1].split(" ", 1)[0]
        return state != "Z"
    except Exception:
        pass
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True


def _resolve_action_real_status(result: dict, state_map: dict = None) -> str:
    """One of: launched | running | succeeded | failed | unknown. Real, not just ok.
    state_map (v3.0.99.46): optional {jobid: status} from a batched sacct so the
    sbatch branch needs ZERO per-call SSH (avoids the 19s action_history hang)."""
    if not isinstance(result, dict):
        return "unknown"
    # --- subprocess: pid + log_path ---
    pid = result.get("pid")
    log_path = result.get("log_path")
    if pid and log_path:
        tail = ""
        try:
            p = Path(log_path)
            if p.is_file():
                sz = p.stat().st_size
                with open(p, "rb") as f:
                    f.seek(max(0, sz - 8192))
                    tail = f.read().decode("utf-8", "replace")
        except Exception:
            pass
        # v3.0.99: authoritative exit-code marker appended by the bash wrapper.
        mrc = re.search(r"__ACTION_RC__=(-?\d+)", tail)
        if mrc:
            return "succeeded" if mrc.group(1) == "0" else "failed"
        # No marker yet → still going IF the pid is alive AND not a zombie.
        # (Un-reaped children show as zombies; os.kill(zombie,0) lies "alive".)
        if _pid_alive_nonzombie(pid):
            return "running"
        # pid gone, no RC marker (killed / pre-v3.0.99 launch) → fall back to markers
        if any(m in tail for m in _LOG_FAIL_MARKERS):
            return "failed"
        return "succeeded"
    # --- sbatch: parse "Submitted batch job N" ---
    text = f"{result.get('stdout','')} {result.get('msg','')}"
    m = re.search(r"Submitted batch job (\d+)", text)
    if m:
        jid = m.group(1)
        if jid in _action_status_cache:
            return _action_status_cache[jid]
        # v3.0.99.46: use the batched sacct map first → no per-action SSH.
        if state_map is not None and jid in state_map:
            s = state_map[jid]
            if s in ("succeeded", "failed"):
                _action_status_cache[jid] = s
            return s
        if state_map is not None:
            # batched but this jobid wasn't in sacct (purged/too new) → don't SSH again
            return "launched"
        st = _sacct_state(jid)
        if st in _SACCT_TERMINAL:
            _action_status_cache[jid] = _SACCT_TERMINAL[st]
            return _action_status_cache[jid]
        if st in _SACCT_ACTIVE:
            return "running"
        sq = _slurm(["squeue", "-j", jid, "-h", "-o", "%T"], timeout=6)
        if sq["ok"] and sq["stdout"].strip():
            return "running"
        return "launched"             # submitted but unresolvable (purged/too new)
    # --- refresh / restart_self / immediate ---
    if "ok" in result:
        return "succeeded" if result.get("ok") else "failed"
    return "unknown"


@app.get("/api/action_history")
def api_action_history(n: int = 50, resolve: int = 1):
    """Last N action invocations (from cluster_actions.jsonl). v3.0.84: each row
    gets a real `status` (launched/running/succeeded/failed) unless resolve=0."""
    if not 1 <= n <= 500:
        n = 50
    if not _ACTIONS_LOG.is_file():
        return JSONResponse({"history": []})
    try:
        lines = _ACTIONS_LOG.read_text().splitlines()
        events = []
        for ln in lines[-n:]:
            try: events.append(_json.loads(ln))
            except Exception: pass
        if resolve:
            recent = events[-30:]
            # v3.0.99.46: ONE batched sacct for all sbatch jobids (was 1 SSH/action
            # → ~19s in lab-control mode). Subprocess actions resolve from local logs.
            jids = []
            for ev in recent:
                res = ev.get("result") or {}
                txt = f"{res.get('stdout','')} {res.get('msg','')}"
                mm = re.search(r"Submitted batch job (\d+)", txt)
                if mm and mm.group(1) not in _action_status_cache:
                    jids.append(mm.group(1))
            state_map = _batch_sacct(jids) if jids else {}
            for ev in recent:
                try:
                    ev["status"] = _resolve_action_real_status(
                        ev.get("result") or {}, state_map)
                except Exception:
                    ev["status"] = "unknown"
        return JSONResponse({"history": events})
    except Exception as e:
        return JSONResponse({"error": str(e)})


@app.get("/api/disk_usage")
def api_disk_usage():
    """`df` for /ocean (the data root). Cheap. Lustre du is too slow."""
    r = _shell(["df", "-h", str(REPO)], timeout=6)
    if not r["ok"]:
        return JSONResponse({"error": r["stderr"][:120]}, status_code=500)
    lines = r["stdout"].strip().split("\n")
    if len(lines) < 2:
        return JSONResponse({"raw": r["stdout"]})
    parts = lines[1].split()
    return JSONResponse({
        "filesystem": parts[0] if len(parts) > 0 else "",
        "size":       parts[1] if len(parts) > 1 else "",
        "used":       parts[2] if len(parts) > 2 else "",
        "avail":      parts[3] if len(parts) > 3 else "",
        "use_pct":    parts[4] if len(parts) > 4 else "",
        "mount":      parts[5] if len(parts) > 5 else "",
        "raw": r["stdout"][:400],
    })


@app.get("/api/agent_progress")
def api_agent_progress():
    """Parse the latest agent job (dl_known, brain_hrv, topic_bf) log file
    for progress markers like '[dl_known] [3/8] === deepweeds ==='.

    Returns a structured 'what is the agent currently doing' summary —
    surfaced on /control as a stat card."""
    pat_dir = REPO / "results" / "framework"
    if not pat_dir.is_dir():
        return JSONResponse({"no_agent_jobs": True})

    # Only look at agent-launched jobs (not dashboard self-runs)
    agent_patterns = ("v3_0_43_dl_known", "v3_0_43_brain_harvest",
                       "v3_0_43_topic_backfill", "v3_0_41_brain_harvest")
    candidates = []
    for pat in agent_patterns:
        candidates.extend(pat_dir.glob(f"{pat}_*.out"))
    if not candidates:
        return JSONResponse({"no_agent_jobs": True})
    latest = max(candidates, key=lambda p: p.stat().st_mtime)

    import re as _re
    try:
        size = latest.stat().st_size
        # Tail 64KB to find progress markers
        with open(latest, "rb") as f:
            f.seek(max(0, size - 65536))
            tail = f.read().decode("utf-8", errors="replace")
    except Exception as e:
        return JSONResponse({"error": str(e)})

    # Extract progress markers
    m_jobid = _re.search(r"_(\d+)\.out$", latest.name)
    jobid = m_jobid.group(1) if m_jobid else ""
    # name part = filename minus _jobid.out
    name_part = latest.name[: m_jobid.start()] if m_jobid else latest.stem

    # Try job state
    state = ""
    sq = _slurm(["squeue", "-j", jobid, "-h", "-o", "%T"], timeout=6)
    if sq["ok"] and sq["stdout"].strip():
        state = sq["stdout"].strip()

    # Parse progress like `[dl_known] [3/8] === deepweeds ===`
    progress = None
    for line in tail.splitlines()[::-1]:
        m = _re.search(r"\[(\d+)/(\d+)\][^=]*=== ([^=]+?) ===", line)
        if m:
            progress = {
                "current": int(m.group(1)),
                "total": int(m.group(2)),
                "current_item": m.group(3).strip(),
                "raw_line": line.strip()[:160],
            }
            break

    # Last few non-empty lines for log_tail
    log_tail = [l for l in tail.splitlines()[-15:] if l.strip()][-8:]

    return JSONResponse({
        "job_name": name_part,
        "jobid": jobid,
        "state": state or "FINISHED",
        "log_file": str(latest),
        "log_size": size,
        "progress": progress,
        "log_tail": log_tail,
        "mtime": latest.stat().st_mtime,
    })


_squeue_cache: dict = {"ts": 0.0, "sq": None}   # v3.0.99.46: TTL cache for /control auto-refresh


@app.get("/api/cluster_status")
def api_cluster_status():
    """Return a structured snapshot of cluster state — what /control polls."""
    out: dict = {"generated_at": time.time()}

    # SLURM job queue for our user. v3.0.99.46: 12s TTL cache so the /control
    # auto-refresh (every ~5-30s) doesn't SSH the cluster on every hit.
    _now = time.time()
    if _squeue_cache["sq"] is not None and _now - _squeue_cache["ts"] < 12:
        sq = _squeue_cache["sq"]
    else:
        sq = _slurm(["squeue", "-u", "byler",
                     "-o", "%i\t%j\t%T\t%M\t%R\t%C\t%m"], timeout=10)
        if sq["ok"]:
            _squeue_cache["sq"] = sq
            _squeue_cache["ts"] = _now
    jobs = []
    if sq["ok"]:
        for line in sq["stdout"].strip().split("\n")[1:]:  # skip header
            parts = line.split("\t")
            if len(parts) >= 5:
                jobs.append({
                    "jobid": parts[0].strip(),
                    "name": parts[1].strip(),
                    "state": parts[2].strip(),
                    "time": parts[3].strip(),
                    "reason": parts[4].strip(),
                    "cpus": parts[5].strip() if len(parts) > 5 else "",
                    "mem": parts[6].strip() if len(parts) > 6 else "",
                })
    out["jobs"] = jobs
    out["squeue_ok"] = sq["ok"]

    # Current dashboard job (this process)
    out["my_slurm_job_id"] = os.environ.get("SLURM_JOB_ID", "")

    # Tunnel URL: read from logs/tunnel_${SLURM_JOB_ID}.log (this job)
    jid = out["my_slurm_job_id"]
    tunnel_url = ""
    if jid:
        tlog = REPO / "logs" / f"tunnel_{jid}.log"
        if tlog.exists():
            try:
                content = tlog.read_text()
                import re as _re
                matches = _re.findall(r"https://[a-z][a-z0-9-]+\.trycloudflare\.com",
                                       content)
                # Filter out api.trycloudflare.com (cloudflared metric)
                matches = [m for m in matches if "//api." not in m]
                if matches:
                    tunnel_url = matches[0]
            except Exception:
                pass
    out["tunnel_url"] = tunnel_url

    # Ollama state
    ol_bin = "/ocean/projects/cis240145p/byler/ollama/bin/ollama"
    if os.path.isfile(ol_bin):
        # Check if reachable
        try:
            import urllib.request as _urlreq
            r = _urlreq.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
            ol_data = _json.loads(r.read())
            out["ollama"] = {
                "running": True,
                "models": [m.get("name", "?") for m in ol_data.get("models", [])][:10],
            }
        except Exception as e:
            out["ollama"] = {"running": False, "error": str(e)[:80]}
    else:
        out["ollama"] = {"running": False, "error": "binary not found"}

    # Registry stats
    try:
        with open(REGISTRY_PATH) as f:
            reg = _json.load(f)
        ds = reg.get("datasets", {})
        n_with_classnames = sum(
            1 for v in ds.values() if (v.get("class_names") or []))
        n_downloaded = sum(1 for v in ds.values() if v.get("status") == "downloaded")
        out["registry"] = {
            "n_slugs": len(ds),
            "n_downloaded": n_downloaded,
            "n_with_classnames": n_with_classnames,
            "total_imgs": sum(v.get("local_images", 0) for v in ds.values()),
        }
    except Exception as e:
        out["registry"] = {"error": str(e)[:80]}

    # Topic overrides count
    try:
        out["n_topic_overrides"] = len(_load_topic_overrides())
    except Exception:
        out["n_topic_overrides"] = 0

    # Exemplar marks count
    try:
        n_ex = 0; n_bad = 0
        if _CLS_EXEMPLAR_DIR.is_dir():
            for logged in _exemplar_index().values():
                n_ex += sum(1 for v, _la in logged.values() if v == "exemplar")
                n_bad += sum(1 for v, _la in logged.values() if v == "bad")
        out["exemplars"] = {"n_keep": n_ex, "n_bad": n_bad}
    except Exception:
        out["exemplars"] = {"n_keep": 0, "n_bad": 0}

    # Slug verdicts
    try:
        sv = _slug_verdict_state()
        cnt = {}
        for v in sv.values():
            cnt[v] = cnt.get(v, 0) + 1
        out["slug_verdicts"] = {"counts": cnt, "total": len(sv)}
    except Exception:
        out["slug_verdicts"] = {"counts": {}, "total": 0}

    return JSONResponse(out)


# Map of action_id → (script_path, allowed?). Whitelist.
# The body fields `api_cluster_action` reads. Held here so the policy gate
# authorises exactly what can reach a command line: a field the handler never
# reads cannot change what runs, and refusing a caller for sending one would
# block working buttons without making anything safer.
_CLUSTER_BODY_KEYS = ("dino_min", "domain", "epochs", "time_h")


_CLUSTER_ACTIONS = {
    "restart_dashboard": {
        "type": "restart_self",
        "label": "Restart dashboard server (cancels current job + sbatch new)",
    },
    "brain_harvest": {
        "type": "sbatch",
        "script": "run_v3_0_43_brain_harvest_oneshot.sh",
        "label": "Brain one round: harvest_new_datasets — find + pull NEW datasets (~30 min)",
    },
    "download_known_slugs": {
        "type": "sbatch",
        "script": "run_v3_0_43_download_known_slugs.sh",
        "label": "Download all status=known HF slugs to the /ocean cluster (~30min-2hr)",
    },
    "topic_backfill": {
        "type": "sbatch",
        "script": "run_v3_0_43_topic_backfill.sh",
        "label": "Ollama + topic_backfill_all (1 GPU, ~15 min)",
    },
    "refresh_registry": {
        "type": "refresh",
        "label": "wipe class-pool cache + reload registry index",
    },
    # v3.0.45 (auto-loop iter 2): subprocess actions — local to dashboard
    # node, no sbatch. Logs to shared FS so visible across login nodes.
    # v3.0.60 (2026-05-30): per-species projects deleted (Public Plan cap +
    # user shifted to school workspace a-test-of-will). Replaced with a
    # single multi-class upload to cwd12-multiclass-v1.
    "roboflow_sync_cwd12_v1": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m", "weed_optimizer_framework.tools.roboflow_sync",
            "bulk-upload",
            "--images", "downloads/cottonweeddet12/train/images",
            "--labels", "downloads/cottonweeddet12/train/labels",
            "--split", "train", "--batch", "green",
            "--workers", "8", "--per-species", "50",
            "--project", "cwd12-multiclass-v1",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "Roboflow multi-class upload → cwd12-multiclass-v1 (frozen 598-img benchmark, ~10min)",
    },
    # v3.0.67 (2026-05-31): new agent-harvested target project per user
    # directive — keep frozen cwd12 benchmark separate from autonomous
    # harvest, route all brain-harvested goal-relevant data to
    # weed-crop-agent-dataset (project lives in a-test-of-will workspace;
    # user may drag into "weed_crop_agent_dataset" Project Folder in UI).
    "roboflow_sync_agent_v1": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m", "weed_optimizer_framework.tools.roboflow_sync",
            "bulk-upload",
            "--images", "downloads/cottonweeddet12/train/images",
            "--labels", "downloads/cottonweeddet12/train/labels",
            "--split", "train", "--batch", "green",
            "--workers", "8", "--per-species", "50",
            "--project", "weed-crop-agent-dataset",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "Roboflow upload → weed-crop-agent-dataset (new agent collection pool, ~10min)",
    },
    # v3.0.46 (auto-loop iter 4 / Phase D1): bucket-audit CLI.
    "build_buckets": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m", "weed_optimizer_framework.tools.bucketer",
            "--out", "results/framework/buckets.json",
        ],
        "label": "Bucket audit: each downloaded slug → A/B/C buckets + cwd12 species coverage (~30s)",
    },
    # v3.0.47 (auto-loop iter 5 / Phase C3 skeleton): Roboflow workspace audit.
    "roboflow_state_audit": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m",
            "weed_optimizer_framework.tools.merge_roboflow_projects",
            "--out", "results/framework/roboflow_state.json",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "Roboflow 13-project status audit (imgs/boxes/versions per cwd12-<sp>, ~10s)",
    },
    # v3.0.50 (auto-loop iter 8 / Phase D3): OWL pre-annotate sbatch.
    # Needs an exemplar-config JSON at the default path or env override —
    # the script fails gracefully with usage hint if config missing.
    "owl_preannotate_one": {
        "type": "sbatch",
        "script": "run_v3_0_50_owl_preannotate.sh",
        "label": "OWL pre-annotate 1 species — produces red bbox proposals (~10-30min, needs exemplar JSON)",
    },
    # v3.0.99.30 (D): clean-subset training — quality>quantity probe. Trains on
    # high-DINO clean data only (min_dino_score gate, no 175K loose auto-labels)
    # with cwd12 gold val, then auto-evals mAP50-95 vs the 0.67 noisy baseline.
    # HTTP-triggerable so D can launch without SSH (login-throttle workaround).
    "clean_train_d": {
        "type": "sbatch",
        "script": "run_v3_0_99_clean_train.sh",
        "label": "D clean-subset training (quality>quantity probe: DINO gate + cwd12 gold val + auto-eval, GPU)",
    },
    # v3.0.62 (button-test iter 9, Phase T3): export ✓/object_bank exemplars
    # to JSON configs that owl_preannotate.py consumes. Without this, OWL
    # button just FATALs on missing exemplar config.
    "export_owl_exemplars": {
        "type": "subprocess",
        "needs_cluster": True,  # v3.0.99.49: reads object_bank (cluster-only, not migrated)
        "argv": [
            "python", "-u", "-m",
            "weed_optimizer_framework.tools.export_owl_exemplars",
            "--source", "bank", "--per-species", "5",
        ],
        "label": "Generate per-species exemplar JSON for OWL (reads object_bank, ~3s, 12 files)",
    },
    # v3.0.74 (2026-06-01): round tracking — start a new harvest round.
    # Subsequent brain_harvest calls tag downloaded slugs with the new round.
    "start_new_round": {
        "type": "subprocess",
        # v3.0.99.50: mutates the AUTHORITATIVE registry (current_round). On
        # lab that write is clobbered by the next cluster→lab sync (harvest
        # runs on cluster → cluster registry is current_round's source of
        # truth) → silently reverted + misleads. Route to cluster.
        "needs_cluster": True,
        "argv": [
            "python", "-u", "-m",
            "weed_optimizer_framework.tools.rounds", "start-new",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "▶ Start NEW harvest round (v{N} → v{N+1}); creates RF project but no data yet",
    },
    # v3.0.77 (2026-06-01): ONE-CLICK new harvest round end-to-end.
    # Triggers brain_harvest SBATCH with env vars that:
    #   1. ROUND_BUMP=1 → start_new_round at job-start (new RF project)
    #   2. brain_harvest collects new datasets (4h, loosened strict)
    #   3. AUTO_SYNC=1 → upload survivors to the new round's RF project
    # User clicks ONCE, walks away, comes back to populated v{N+1}.
    "harvest_full_round_e2e": {
        "type": "sbatch",
        "script": "run_v3_0_43_brain_harvest_oneshot.sh",
        "sbatch_extra_args": [
            "--time=04:00:00",
            "--export=ALL,ROUND_BUMP=1,AUTO_SYNC=1,BRAIN_STRICT=1,BRAIN_STRICT_MIN_LABELS=50,BRAIN_MAX_NEW=8,BRAIN_MAX_IMGS=2000",
        ],
        "label": "🚀 ONE-CLICK new round: bump round → harvest 4h → auto-sync to weed-crop-agent-v{N+1}",
    },
    "backfill_round_1": {
        "type": "subprocess",
        "needs_cluster": True,  # v3.0.99.50: mutates authoritative registry (round tags) — cluster is truth
        "argv": [
            "python", "-u", "-m",
            "weed_optimizer_framework.tools.rounds", "backfill",
        ],
        "label": "Backfill harvest_round=1 on pre-v3.0.74 slugs (idempotent, ~3s)",
    },
    # v3.0.74 Stage 4 — DINOv2 filters round N's un-verified slugs and
    # uploads survivors as agent-v{N}-dinov2-v{X.Y}. Auto-bumps sub-version
    # on re-run so you can iterate (v1.0 → v1.1 → v1.2 ...).
    "dinov2_filter_round_1": {
        "type": "subprocess",
        "needs_cluster": True,  # v3.0.99.49: torch/DINOv2 GPU — runs on cluster
        "argv": [
            "python", "-u", "-m",
            "weed_optimizer_framework.tools.dinov2_round_filter",
            "--round", "1", "--threshold", "0.6",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "🧠 DINOv2 filter ROUND 1 → upload survivors as agent-v1-dinov2-v{X.Y} (re-clickable, ~10min)",
    },
    # v3.0.74 Stage 5 — placeholder send-to-training trigger
    "train_yolo_round_1": {
        "type": "subprocess",
        "needs_cluster": True,  # v3.0.99.49: YOLO training GPU — runs on cluster
        "argv": [
            "python", "-u", "-m",
            "weed_optimizer_framework.tools.train_yolo_on_verified",
            "--round", "1",
        ],
        "label": "🚀 Send round 1 verified ✓ → YOLO trainer (PLACEHOLDER, queues 10min stub)",
    },
    # v3.0.71 (2026-05-31): retroactive registry garbage audit.
    # Applies v3.0.68 strict filter to pre-strict slugs (ibm CIF etc.).
    # Two-button design: first DRY-RUN (default), then APPLY confirms.
    "audit_registry_garbage": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m",
            "weed_optimizer_framework.tools.audit_registry_garbage",
        ],
        "label": "Retroactive registry audit — list slugs with labeled<100/classes=0 (dry-run, ~5s)",
    },
    "audit_registry_garbage_APPLY": {
        "type": "subprocess",
        # v3.0.99.50: --apply pops slugs from the authoritative registry + deletes
        # disk files. On lab both are futile: registry write clobbered by sync,
        # and deleted disk files re-appear on next rsync from cluster. Route to
        # cluster (the dry-run variant above stays lab-local — it's read-only).
        "needs_cluster": True,
        "argv": [
            "python", "-u", "-m",
            "weed_optimizer_framework.tools.audit_registry_garbage",
            "--apply",
        ],
        "label": "⚠️ APPLY: delete all garbage slugs listed by the dry-run above + their disk files",
    },
    # v3.0.71: sync newest brain-harvested slugs → weed-crop-agent-dataset
    # + auto-place into weed_crop_agent_dataset folder. THIS is the
    # brain_harvest → Roboflow visible loop the user wants to see.
    "sync_newest_slugs": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m", "weed_optimizer_framework.tools.roboflow_sync",
            "sync-newest-slugs",
            "--project", "weed-crop-agent-dataset",
            "--folder", "weed_crop_agent_dataset",
            "--cap-per-slug", "100",
            "--skip-baselines",  # default: don't push cwd12 here (use sync_all_to_roboflow for that)
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "Roboflow upload — skip cwd12 baseline (agent-harvested only, ~10min/slug)",
    },
    # v3.0.75 (2026-06-01): user wants ALL data in Roboflow for fast browsing.
    # This variant uploads EVERYTHING including cwd12 baselines.
    "sync_all_to_roboflow": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m", "weed_optimizer_framework.tools.roboflow_sync",
            "sync-newest-slugs",
            "--project", "weed-crop-agent-dataset",
            "--folder", "weed_crop_agent_dataset",
            "--cap-per-slug", "100",
            # NO --skip-baselines: cwd12 baselines (sp8/holdout) included
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "🚀 Sync ALL (incl. cwd12 baselines) → Roboflow for fast review (~10min/slug)",
    },
    # v3.0.71.3: OWL red proposals → Roboflow upload.
    # OWL first ran against cottonweed_holdout/test/images under the legacy
    # label Goosegrass (cwd12 id 3 = SpottedSpurge); those 50 .txt files in
    # results/framework/owl_red_proposals/Goosegrass/ carry no species
    # manifest and must be regenerated with owl_preannotate_one before upload.
    # We upload the source images + OWL-proposed labels via bulk-upload to
    # weed-crop-agent-dataset, tagged batch=red so human reviewer sees them.
    # v3.60.0: --species is a cwd12 species and matches owl_preannotate_one's
    # default (SpottedSpurge -> owl_red_proposals_species/SpottedSpurge/; the
    # legacy root is not reused because 8 names are both a label and a
    # species). --images defaults to the manifest's target_dir.
    "owl_upload_proposals": {
        "type": "subprocess",
        "needs_cluster": True,  # v3.0.99.49: reads OWL proposals produced on cluster
        "argv": [
            "python", "-u", "-m",
            "weed_optimizer_framework.tools.owl_upload_proposals",
            "--species", "SpottedSpurge",
            "--project", "weed-crop-agent-dataset",
            "--per-species", "50",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "Upload OWL red proposals (Spotted spurge, from owl_preannotate_one) → weed-crop-agent-dataset (precision-gated; rejects upload below threshold, OWL_UPLOAD_FORCE=1 to force)",
    },
    # v3.0.71: DINOv2 dataset-quality curator (full pipeline as one button)
    "dinov2_curate_registry": {
        "type": "sbatch",
        "script": "run_v3_0_36_dinov2_curator.sh",
        "label": "DINOv2 reference-pool curator (~4h GPU): build ref + score all slugs + ranking report",
    },
    # v3.0.69 (2026-05-31): Roboflow Project Folder ops via /groups REST.
    # Earlier-session conclusion "no API support" was wrong — the path uses
    # internal name /groups while UI says Folders. Verified PATCH 204 OK on
    # free-tier school workspace. See memory/feedback_roboflow_folder_api.md.
    "roboflow_list_folders": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m", "weed_optimizer_framework.tools.roboflow_sync",
            "list-folders",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "Roboflow folders list (all folders in workspace + member projects, ~3s)",
    },
    "roboflow_move_agent_to_folder": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m", "weed_optimizer_framework.tools.roboflow_sync",
            "move-to-folder",
            "--project", "weed-crop-agent-dataset",
            "--folder", "weed_crop_agent_dataset",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "Move the weed-crop-agent-dataset project into the weed_crop_agent_dataset folder (idempotent, ~3s)",
    },
    # v3.0.51 (auto-loop iter 9 / Phase D4): Roboflow Version generation + pull-back.
    # Generate is RATE-LIMITED on free tier (~10/proj/month) — skips by default
    # if Versions already exist. Use --force in manual sbatch to regenerate.
    "roboflow_generate_versions": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m",
            "weed_optimizer_framework.tools.merge_roboflow_projects",
            "generate-versions",
            "--project", "weed-crop-agent-dataset",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "Roboflow version generate → weed-crop-agent-dataset (skips if existing, ~30s)",
    },
    "roboflow_download_merge": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m",
            "weed_optimizer_framework.tools.merge_roboflow_projects",
            "download-merge",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "⬇️ Export labels back to cluster: Roboflow-labeled data → cwd12 multi-class training set (quality-kept + ground-truth written to disk)",
    },
    # v3.0.99.21: delete junk-verdict datasets' images from Roboflow (storage is a
    # recurring monthly cost → after review, delete junk, keep only the clean library).
    # Dry-run first (counts), then APPLY. Ground truth is already exported to cluster.
    "roboflow_delete_junk_dryrun": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m", "weed_optimizer_framework.tools.roboflow_sync",
            "delete-junk",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "🗑️ Junk delete (dry-run): count how many images of junk datasets would be removed on Roboflow (no real delete)",
    },
    "roboflow_delete_junk_apply": {
        "type": "subprocess",
        "argv": [
            "python", "-u", "-m", "weed_optimizer_framework.tools.roboflow_sync",
            "delete-junk", "--apply",
        ],
        "env_secret_files": {"ROBOFLOW_API_KEY": _ROBOFLOW_KEY_FILE},
        "label": "🗑️ Junk delete (apply): remove verdict=junk datasets from Roboflow to save monthly storage (ground-truth already on cluster)",
    },
    # v3.0.52 (auto-loop iter 11 / Phase D2 sbatch): DINOv2 routing job.
    "dinov2_route_classes": {
        "type": "sbatch",
        "script": "run_v3_0_52_dinov2_route.sh",
        "label": "DINOv2 routing (weed-vs-not-weed + species classification, 1×V100 ~30min)",
    },
}


# Shared FS for agent-task logs (login-node /tmp is session-local and
# Bridges-2 kills login-node nohup processes — see [[project_classes_thumb_perf]]).
_AGENT_LOG_DIR = REPO / "logs" / "agent_tasks"


@app.get("/api/job_log/{jobid}")
def api_job_log(jobid: str, tail: int = 200, around: int = 0, context: int = 20):
    """Return the last `tail` lines of the SLURM output file for jobid.

    SLURM writes to results/framework/<name>_<jobid>.out (with SBATCH --output).
    We glob for *_{jobid}.out to find the file regardless of name.

    v3.32.3 — `around` returns a window centred on one ABSOLUTE line instead of
    the tail. A supervisor finding cites (artifact, line), and the whole point of
    that address is that a person can go and read the line; a tail cannot show
    line 286 of a 40,000-line log. `context` lines are returned either side, and
    the response says which absolute line each returned line is, so the citation
    can be checked rather than taken on trust."""
    # v3.61.0: a job id, or one array task "<id>_<task>"; no leading zero (a
    # zero-padded "0007" matched the _NNNN step suffix of every INC run array).
    if not _re_cls.match(r'^[1-9][0-9]*(_[0-9]+)?$', jobid):
        raise HTTPException(400, "bad jobid chars")
    if not 1 <= tail <= 2000:
        tail = 200
    around = around if isinstance(around, int) and around > 0 else 0
    context = context if isinstance(context, int) and 0 < context <= 200 else 20
    # An INC log name ends with the job id, then at most one "_<task>": the run
    # arrays are %x_%A_%a = inc_<exp>_NNNN_<id>_<task>.out, so a bare
    # "*_<id>_*" would also match an experiment named e.g. pilot_12345.
    inc_log_re = _re_cls.compile(r"_%s(_[0-9]+)?[.]out$" % _re_cls.escape(jobid))

    # v3.0.99.40: lab-control mode → the .out lives on the cluster; find newest
    # matching file there + tail it over SSH.
    if _CLUSTER_SSH:
        if around:
            lo, hi = max(1, around - context), around + context
            # The total is asked for in the same call: a window that comes back
            # empty is either "that line is past the end" or "the file has no
            # newlines there", and both are answers a caller needs. A training
            # log writes its progress with carriage returns, so a 40,000-epoch
            # run can be a handful of newline-separated lines.
            body = (f'echo "__TOTAL__:$(wc -l < \"$f\")"; '
                    f'sed -n "{lo},{hi}p" "$f"')
        else:
            body = f'tail -n {tail} "$f"'
        # v3.61.0: the INC jobs log under results/framework/inc/: logs/ (builds,
        # audits), <exp>/logs/ (the driver's run arrays, %x_%A_%a), step1/logs/
        # (relevance, verify) and _campaign/plans/logs/ (the research brain).
        # "_{jobid}.out" is one job or one array task; "_{jobid}_<task>.out" is
        # a task of an array (the newest is shown). The globs are wide and the
        # grep keeps only names that END in the id and at most one task number:
        # job 1234 never opens job 12345's log, and job 12345 never opens the
        # log of an experiment named pilot_12345. The older locations come
        # first and keep their own patterns.
        inc = "results/framework/inc"
        script = (f"f=$({{ ls -t results/framework/*_{jobid}.out "
                  f"results/*_{jobid}.out logs/*{jobid}*.out 2>/dev/null; "
                  f"ls -t {inc}/logs/*_{jobid}.out {inc}/logs/*_{jobid}_*.out "
                  f"{inc}/*/logs/*_{jobid}.out {inc}/*/logs/*_{jobid}_*.out "
                  f"{inc}/_campaign/plans/logs/*_{jobid}.out 2>/dev/null "
                  f"| grep -E '_{jobid}(_[0-9]+)?[.]out$'; }} | head -1); "
                  f'if [ -z "$f" ]; then echo __NOFILE__; '
                  f'else echo "__FILE__:$f"; {body}; fi')
        r = _slurm(["bash", "-lc", script], timeout=45)
        out = r.get("stdout", "")
        if (not r["ok"]) or "__NOFILE__" in out:
            return JSONResponse({"ok": False, "jobid": jobid, "remote": True,
                "msg": f"no output file for {jobid} on cluster"}, status_code=404)
        lines = out.splitlines()
        fpath = ""
        total = None
        if lines and lines[0].startswith("__FILE__:"):
            fpath = lines[0][len("__FILE__:"):]
            lines = lines[1:]
        if lines and lines[0].startswith("__TOTAL__:"):
            try:
                total = int(lines[0][len("__TOTAL__:"):].strip())
            except ValueError:
                total = None
            lines = lines[1:]
        first = max(1, around - context) if around else None
        if around and not lines:
            # Never "ok" with nothing in it: a citation that cannot be shown is
            # a failed citation, and saying so is the point of the address.
            return JSONResponse({"ok": False, "jobid": jobid, "remote": True,
                "file": fpath, "around": around, "total_lines": total,
                "lines_returned": 0,
                "msg": ("line %d is not in %s (%s newline-separated line(s)); a "
                        "log written with carriage returns has far fewer lines "
                        "than it has output"
                        % (around, fpath or "that file",
                           "unknown" if total is None else total))},
                status_code=404)
        return JSONResponse({"ok": True, "jobid": jobid, "remote": True,
            "file": fpath, "lines_returned": len(lines), "total_lines": total,
            "around": around or None, "first_line": first,
            "numbered": ([[first + i, t] for i, t in enumerate(lines)]
                         if first else None),
            "content": "\n".join(lines)})

    # Search standard locations
    candidates = []
    search_dirs = [
        REPO / "results" / "framework",
        REPO / "results",
        REPO / "logs",
    ]
    for d in search_dirs:
        if d.is_dir():
            candidates.extend(d.glob(f"*_{jobid}.out"))
            candidates.extend(d.glob(f"*_{jobid}.log"))
            candidates.extend(d.glob(f"*{jobid}*.out"))
    # v3.61.0: INC logs, the same places as the lab-mode branch above. Each
    # level is listed explicitly: an experiment directory holds a runs/ tree
    # that must never be walked.
    inc_root = REPO / "results" / "framework" / "inc"
    if inc_root.is_dir():
        inc_dirs = [inc_root / "logs", inc_root / "_campaign" / "plans" / "logs"]
        inc_dirs += [p / "logs" for p in inc_root.iterdir() if p.is_dir()]
        for d in inc_dirs:
            if d.is_dir():
                candidates.extend(p for p in d.glob(f"*_{jobid}*.out")
                                  if inc_log_re.search(p.name))

    # De-dup + sort by mtime
    seen: set = set()
    files: list = []
    for p in candidates:
        rp = str(p.resolve())
        if rp in seen: continue
        seen.add(rp)
        files.append(p)
    files.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)

    if not files:
        return JSONResponse({
            "ok": False, "jobid": jobid,
            "msg": f"no output file found for job {jobid} in standard locations",
            "searched": [str(d) for d in search_dirs],
        }, status_code=404)

    main = files[0]
    try:
        size = main.stat().st_size
        # Efficient tail read for large files: seek to end, read last ~64KB
        max_bytes = min(size, 256 * 1024)  # cap at 256KB
        with open(main, "rb") as f:
            f.seek(max(0, size - max_bytes))
            data = f.read().decode("utf-8", errors="replace")
        # If we truncated, prepend marker
        lines = data.splitlines()
        if size > max_bytes:
            lines = ["… (file truncated, showing last %d bytes) …" % max_bytes] + lines
        if len(lines) > tail:
            lines = lines[-tail:]
    except Exception as e:
        raise HTTPException(500, f"read fail: {e}")

    return JSONResponse({
        "ok": True, "jobid": jobid,
        "file": str(main),
        "file_size_bytes": size,
        "mtime": main.stat().st_mtime,
        "lines_returned": len(lines),
        "tail_requested": tail,
        "content": "\n".join(lines),
        "other_files": [str(f) for f in files[1:6]],  # show up to 5 alternates
    })


@app.get("/api/recent_jobs")
def api_recent_jobs(n: int = 20):
    """List the N most recent job .out files (by mtime). Useful for the
    /control 'old jobs' picker — view logs from already-finished jobs."""
    if not 1 <= n <= 100:
        n = 20
    pat_dir = REPO / "results" / "framework"
    if not pat_dir.is_dir():
        return JSONResponse({"jobs": []})
    files = sorted(pat_dir.glob("*.out"),
                    key=lambda p: p.stat().st_mtime, reverse=True)[:n]
    import re as _re
    out = []
    for f in files:
        m = _re.search(r"_(\d+)\.out$", f.name)
        if not m: continue
        jid = m.group(1)
        name_part = f.name[: m.start()].rstrip("_")
        try:
            mt = f.stat().st_mtime
            sz = f.stat().st_size
        except Exception:
            continue
        out.append({
            "jobid": jid, "name": name_part,
            "size": sz, "mtime": mt,
            "mtime_h": time.strftime("%m-%d %H:%M", time.localtime(mt)),
        })
    return JSONResponse({"jobs": out})


@app.get("/api/cluster_actions")
def api_cluster_actions_list():
    """List allowed actions for the /control UI."""
    return JSONResponse({k: {"label": v["label"], "type": v["type"]}
                          for k, v in _CLUSTER_ACTIONS.items()})


# v3.0.190 (P4 part 2): map an agent action → the compounding-round step it is,
# so running collect/filter/label from the dashboard is recorded on the project's
# current round (same honest "running + jobtag" semantics as train/eval in v3.0.186).
_ROUND_STEP_FOR_ACTION = {
    "brain_harvest": "collect", "harvest_full_round_e2e": "collect",
    "dinov2_curate_registry": "filter", "sync_all_to_roboflow": "label",
}


def _record_round_step_for_action(action: str, domain, ok: bool, msg, actor: str) -> None:
    step = _ROUND_STEP_FOR_ACTION.get(action)
    if not step:
        return
    dom = _norm_domain(domain or "weed")
    job = None
    mm = re.search(r"Submitted batch job (\d+)", str(msg or ""))
    if mm:
        job = "j" + mm.group(1)
    try:
        from . import db as _dbr
        _dbr.record_round_step(dom, step, "running" if ok else "failed", job=job, actor=actor)
    except Exception:
        pass


@app.post("/api/cluster_action/{action}")
def api_cluster_action(action: str, request: Request, payload: dict = Body(default={})):
    """Trigger one of the whitelisted actions. Returns the sbatch output
    (job id) or success marker.

    v3.0.68 (2026-05-31): optional JSON body with whitelisted env-var
    overrides for sbatch actions. Currently honored for brain_harvest:
      {"time_h": 1|2|4, "strict": true/false, "max_new": int, "max_imgs": int}
    Translates to sbatch --time=HH:MM:00 and ENV vars BRAIN_STRICT/
    BRAIN_MAX_NEW/BRAIN_MAX_IMGS.

    SECURITY: actions are whitelisted by name. Body params are typed +
    range-checked. No arbitrary shell injection. The dashboard URL is
    an unguessable trycloudflare URL — acceptable risk for a research
    dashboard."""
    if action not in _CLUSTER_ACTIONS:
        raise HTTPException(400, f"unknown action {action!r}")
    spec = _CLUSTER_ACTIONS[action]

    # v3.0.133 (RBAC): cluster jobs cost our shared GPU allocation. GPU/agent
    # actions (sbatch + subprocess) require admin OR a per-user cluster grant;
    # restarting the server is admin-only; harmless cache refresh is open to any
    # signed-in user. Members can still upload/browse — just not burn the cluster.
    _actor = _actor_from_request(request)
    _atype = spec.get("type")
    if _atype in ("sbatch", "subprocess") and not _can_use_cluster(_actor):
        raise HTTPException(403, "Cluster (GPU) jobs are restricted. Ask an "
                                 "administrator to grant you cluster access.")
    if _atype == "restart_self" and not _is_admin(_actor):
        raise HTTPException(403, "Administrators only.")

    # v3.0.68: parse optional JSON body for parameterized actions.
    # v3.0.178: sync def (thread-pooled) so blocking _slurm/subprocess don't stall
    # the event loop. Body injected instead of `await request.body()`.
    body = payload if isinstance(payload, dict) else {}

    # v3.29.1 — one authorisation choke point, shared with the scheduler. The
    # RBAC check above answers "may this person use the cluster at all"; the
    # policy gate answers "may this actor take THIS action with THESE
    # parameters", which is the question an automated tier asks through the same
    # table. Web callers are people, so the practical effect here is parameter
    # bounds and the R4 rule; the value is that both paths are governed by one
    # catalogue rather than by two sets of hand-written checks.
    #
    # An action the catalogue does not know is logged and allowed on THIS path
    # only. A partially-synced table must not brick the dashboard for the admin
    # who would fix it, and a person is present to read the error. The scheduler
    # makes the opposite choice for the opposite reason: nobody is watching it.
    # Only the keys this handler actually reads can influence the command it
    # builds; anything else in the body is inert. Authorising the whole body
    # would refuse a caller for sending a field nothing consumes, which is the
    # same over-strictness that made the scheduler's own gate reject every step.
    # tests/test_policy_gate_paths.py parses this function and fails if the set
    # drifts from the keys the code reads, so it cannot quietly fall behind.
    _gated_body = {k: v for k, v in body.items() if k in _CLUSTER_BODY_KEYS}
    try:
        from weed_optimizer_framework.tools.brain import policy as _brain_policy
        _dec = _brain_policy.authorize("human:" + str(_actor), action, _gated_body,
                                       None, None)
    except Exception as _pe:
        log.error("[policy] gate unavailable for %r: %s", action, _pe)
        _dec = None
    if isinstance(_dec, dict) and not _dec.get("allowed"):
        _why = "; ".join(_dec.get("reasons") or ["refused"])
        if "not a recognised action" in _why:
            log.error("[policy] no catalogue row for %r; allowing (a person is "
                      "present and RBAC has already passed)", action)
        else:
            log.warning("[policy] refused %s for %s: %s", action, _actor, _why)
            raise HTTPException(403, "Refused by policy: " + _why)


    # v3.0.185 (P3): honest modality gate for vision-only agent actions. The FILTER
    # (DINOv2 image embeddings) and LABELER (Roboflow image annotation) only make
    # sense for image projects; refuse them clearly for other modalities rather than
    # firing a cluster job that can't work. Collector/harvest is modality-general.
    if action in ("dinov2_curate_registry", "sync_all_to_roboflow"):
        _gdom = re.sub(r"[^a-z0-9_]+", "", str(body.get("domain") or "").strip().lower())[:40]
        if _gdom and _gdom != "weed":
            try:
                from . import db as _dbg
                _gm = _domain_modality(_dbg.get_domain(_gdom) or {})
            except Exception:
                _gm = "image"
            if _gm not in _TRAINABLE_MODALITIES:
                _label = "DINOv2 filtering" if action == "dinov2_curate_registry" else "Roboflow labeling"
                raise HTTPException(501,
                    f"{_label} works on image data only — this project's modality is "
                    f"'{_gm}', so this agent isn't wired for it yet. Collection and upload "
                    f"still work for {_gm} data.")

    if spec["type"] == "refresh":
        # delegate to /api/refresh_registry logic
        _registry_index_cache.clear()   # v3.0.109: per-domain cache
        _registry_parse_cache["ts"] = 0.0
        _registry_parse_cache["data"] = None
        n = 0
        try:
            for p in _pool_cache_dir.glob("*.json"):
                p.unlink(); n += 1
        except Exception:
            pass
        result = {"ok": True, "action": action,
                  "msg": f"cleared {n} pool cache files"}
        _log_action(action, result)
        return result

    if spec["type"] == "sbatch":
        script_path = REPO / spec["script"]
        if not script_path.is_file():
            raise HTTPException(500, f"script not found: {script_path}")

        # v3.0.77: actions can declare 'sbatch_extra_args' — list of CLI
        # flags ALWAYS appended (e.g. --time=04:00:00 + --export=ALL,…).
        # Used by harvest_full_round_e2e to fire one-click new-round.
        sbatch_cli = ["sbatch"]
        if isinstance(spec.get("sbatch_extra_args"), list):
            sbatch_cli += [str(a) for a in spec["sbatch_extra_args"]]
        body_used = {}
        if action == "brain_harvest" and body:
            try:
                t = int(body.get("time_h", 4))
                if t in (1, 2, 4, 6, 8):
                    sbatch_cli += [f"--time={t:02d}:00:00"]
                    body_used["time_h"] = t
            except (TypeError, ValueError):
                pass
            export_pairs = ["ALL"]
            for k_body, k_env, lo, hi in [
                ("strict",   "BRAIN_STRICT",   0, 1),
                ("max_new",  "BRAIN_MAX_NEW",  1, 50),
                ("max_imgs", "BRAIN_MAX_IMGS", 100, 50000),
            ]:
                if k_body in body:
                    try:
                        v = int(bool(body[k_body])) if k_body == "strict" \
                            else int(body[k_body])
                        if lo <= v <= hi:
                            export_pairs.append(f"{k_env}={v}")
                            body_used[k_body] = v
                    except (TypeError, ValueError):
                        pass
            # v3.0.108: domain-aware harvest — a non-weed agent injects
            # BRAIN_DOMAIN so dataset_discovery uses that domain's queries +
            # accept-vocab and tags harvested slugs with the domain.
            _dom = re.sub(r"[^a-z0-9_]+", "", str(body.get("domain") or "").strip().lower())[:40]
            if _dom and _dom != "weed":
                export_pairs.append(f"BRAIN_DOMAIN={_dom}")
                body_used["domain"] = _dom
                # v3.0.110: the cluster compute node can't reach the lab Mongo,
                # so stage this domain's config (queries/taxonomy) to the cluster
                # shared FS before sbatch. dataset_discovery reads it as fallback.
                # Untracked path → survives the job's `git reset --hard`.
                try:
                    from . import db as _db_dom
                    _dd = _db_dom.get_domain(_dom) or {}
                    # v3.0.180 (P1): stage the MERGED domain config (defaults +
                    # saved config), so harvest_queries AND accept_vocab flow from
                    # the config layer, not just legacy top-level fields.
                    _dcfg = _db_dom.get_domain_config(_dom)
                    import base64 as _b64
                    _cfgj = json.dumps({
                        "display_name": _dd.get("display_name", _dom),
                        "harvest_queries": _dcfg.get("harvest_queries") or _dd.get("harvest_queries", []),
                        "accept_vocab": _dcfg.get("accept_vocab") or [],
                        "taxonomy": _dcfg.get("taxonomy") or _dd.get("taxonomy", []),
                    })
                    _b = _b64.b64encode(_cfgj.encode()).decode()
                    _stage = ("mkdir -p results/framework/_domains && echo "
                              f"{_b} | base64 -d > results/framework/_domains/{_dom}.json")
                    _sr = _slurm(["bash", "-lc", _stage], timeout=25)
                    body_used["domain_cfg_staged"] = bool(_sr.get("ok"))
                except Exception as _e:
                    body_used["domain_cfg_staged"] = f"fail:{type(_e).__name__}"
            # v3.0.183 (P2): route the harvest BRAIN model through the model router,
            # so a project can pick its own brain via config.model_routing.harvest_brain.
            # Inject ONLY on a DELIBERATE per-project override (source=domain) — the
            # global/default path leaves the run script's tested default (gemma4:26b via
            # setdefault) untouched, so we never swap in a model the cluster may not have.
            # Strip the `ollama:` transport prefix → the bare name the cluster Ollama wants.
            try:
                if _dom and _dom != "weed":
                    from . import model_router as _mrh, db as _dbh
                    _hpick = _mrh.resolve("harvest_brain",
                                          domain_config=_dbh.get_domain_config(_dom))
                    if _hpick.get("source") == "domain":
                        _bm = _hpick["model"].split(":", 1)[1] if ":" in _hpick["model"] else _hpick["model"]
                        export_pairs.append(f"BRAIN_MODEL={_bm}")
                        body_used["brain_model"] = _bm
            except Exception as _e:
                body_used["brain_model"] = f"skip:{type(_e).__name__}"
            if len(export_pairs) > 1:
                sbatch_cli += [f"--export={','.join(export_pairs)}"]
        # v3.0.123: clean_train_d accepts optional overrides so a SHORT real
        # training run can verify the train→round write-back end-to-end without
        # waiting for the full 80-epoch job. {epochs:int, dino_min:float}.
        if action == "clean_train_d" and body:
            export_pairs = ["ALL"]
            try:
                ep = int(body.get("epochs", 0))
                if 1 <= ep <= 300:
                    export_pairs.append(f"CLEAN_EPOCHS={ep}")
                    body_used["epochs"] = ep
            except (TypeError, ValueError):
                pass
            try:
                dm = float(body.get("dino_min", -1))
                if 0.0 <= dm <= 1.0:
                    export_pairs.append(f"CLEAN_DINO_MIN={dm}")
                    body_used["dino_min"] = dm
            except (TypeError, ValueError):
                pass
            if len(export_pairs) > 1:
                sbatch_cli += [f"--export={','.join(export_pairs)}"]
        # v3.0.173: domain-aware FILTER — the DINOv2 curator scopes its reference
        # pool + scoring to this project's domain when DINO_DOMAIN is injected.
        if action == "dinov2_curate_registry":
            _fdom = re.sub(r"[^a-z0-9_]+", "", str(body.get("domain") or "").strip().lower())[:40]
            if _fdom and _fdom != "weed":
                # v3.0.180 (P1): also inject this project's DINO similarity
                # threshold from its config so the flag step uses the project's
                # own quality bar (not the hardcoded 0.45).
                from . import db as _db_fdom
                _fthr = _db_fdom.get_domain_config(_fdom).get("thresholds", {}).get("dino_threshold", 0.45)
                sbatch_cli += [f"--export=ALL,DINO_DOMAIN={_fdom},DINO_THRESHOLD={_fthr}"]
                body_used["domain"] = _fdom
                body_used["dino_threshold"] = _fthr
        # v3.0.128 (Z4): inject the domain's user-set Roboflow push cap into the
        # harvest auto-sync (run script reads PUSH_CAP → --cap-per-slug). Merge
        # into the existing --export if present (brain_harvest dynamic /
        # harvest_full_round_e2e fixed), else add one.
        if action in ("brain_harvest", "harvest_full_round_e2e"):
            _dom_for_cap = (body_used.get("domain", "weed")
                            if action == "brain_harvest" else "weed")
            _cap = _get_push_cap(_dom_for_cap)
            _injected = False
            for _i, _a in enumerate(sbatch_cli):
                if isinstance(_a, str) and _a.startswith("--export="):
                    if "PUSH_CAP=" not in _a:
                        sbatch_cli[_i] = _a + f",PUSH_CAP={_cap}"
                    _injected = True
                    break
            if not _injected:
                sbatch_cli += [f"--export=ALL,PUSH_CAP={_cap}"]
        # v3.0.99.40: in lab-control mode, sbatch runs ON the cluster (via _slurm,
        # which cd's to _CLUSTER_REPO) → use the REPO-relative script path there.
        sbatch_cli += [spec["script"] if _CLUSTER_SSH else str(script_path)]

        r = _slurm(sbatch_cli, timeout=15)
        result = {"ok": r["ok"], "action": action,
                  "stdout": r["stdout"].strip(),
                  "stderr": r["stderr"].strip(),
                  "msg": (r["stdout"].strip()
                          if r["ok"] else r["stderr"].strip()),
                  "params": body_used}
        _log_action(action, result)
        _record_round_step_for_action(action, body.get("domain"), result["ok"],
                                      result.get("stdout") or result.get("msg"), _actor)
        return result

    if spec["type"] == "subprocess":
        # v3.0.45 (auto-loop iter 2): spawn local subprocess from a fixed argv
        # whitelist (no shell, no user-supplied args), with stdout/stderr to a
        # shared-FS log so any login node + the dashboard can tail it.
        import subprocess as _sp
        argv = list(spec["argv"])
        # v3.0.174: domain-aware LABELER — push ONLY this project's datasets to the
        # project's own Roboflow project (auto-created), not the shared weed one.
        if action == "sync_all_to_roboflow":
            _ldom = re.sub(r"[^a-z0-9_]+", "", str(body.get("domain") or "").strip().lower())[:40]
            if _ldom and _ldom != "weed":
                # v3.0.180 (P1): use the project's configured Roboflow project when
                # set (config.roboflow_project), else fall back to the derived name.
                from . import db as _db_ldom
                _cfg_proj = str(_db_ldom.get_domain_config(_ldom).get("roboflow_project") or "").strip()
                _lproj = _cfg_proj or f"{_ldom}-dataset".replace("_", "-")
                # replace the hardcoded weed --project/--folder with the domain's,
                # add --domain (filter slugs) + --force-project (route all to it).
                _clean = []
                _skip = 0
                for _a in argv:
                    if _skip:
                        _skip = 0
                        continue
                    if _a in ("--project", "--folder"):
                        _skip = 1
                        continue
                    _clean.append(_a)
                argv = _clean + ["--domain", _ldom, "--project", _lproj,
                                 "--force-project", _lproj, "--folder", _ldom.replace("_", "-")]
        # v3.0.99.49: in lab-control mode (dashboard on lab, compute on cluster)
        # some subprocess actions CANNOT run locally — they need GPU/torch
        # (dinov2_filter, train_yolo) or cluster-only artifacts (object_bank,
        # OWL proposals). Running them locally would Popen → fail confusingly
        # (silent error in a log the user won't open → "button does nothing").
        # Return a CLEAR, honest result instead. Full auto-sbatch routing of
        # these is deferred until the training phase (needs dedicated wrapper
        # scripts + burns SU) — surface the exact cluster command meanwhile.
        if _CLUSTER_SSH and spec.get("needs_cluster"):
            _cmd = " ".join(argv)
            result = {
                "ok": False, "action": action, "needs_cluster": True,
                "msg": ("\u26a0\ufe0f Compute action: must run on the cluster (needs GPU/torch, "
                        "or OWL/object_bank artifacts that live only on the cluster). "
                        "The lab console does not auto-submit these yet (sbatch routing "
                        "comes with the training phase). Run on the cluster: "
                        f"cd $REPO && {_cmd}"),
            }
            _log_action(action, result)
            return result
        env = os.environ.copy()
        # Load any required secrets from per-key files (key never crosses
        # the wire / never gets logged / never gets committed).
        for env_name, fp in (spec.get("env_secret_files") or {}).items():
            try:
                with open(fp) as f:
                    env[env_name] = f.read().strip()
            except Exception as e:
                result = {"ok": False, "action": action,
                          "msg": f"secret file {fp} not readable: {type(e).__name__}"}
                _log_action(action, result)
                return result
        try:
            _AGENT_LOG_DIR.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        ts = time.strftime("%Y%m%d_%H%M%S")
        log_path = _AGENT_LOG_DIR / f"{action}_{ts}.log"
        try:
            log_fp = open(log_path, "wb")
        except Exception as e:
            raise HTTPException(500, f"cannot open log: {e}")
        # v3.0.99: wrap in `bash -c "<cmd>; echo __ACTION_RC__=$?"` so the log
        # gets an authoritative exit-code marker when the process finishes. Fixes
        # the "running forever" bug: subprocesses were never wait()ed, becoming
        # ZOMBIES, and os.kill(zombie_pid,0) returns success → status stuck running.
        import shlex as _shlex
        _inner = " ".join(_shlex.quote(a) for a in argv)
        _wrapped = f'{_inner}; rc=$?; echo "__ACTION_RC__=$rc"; exit $rc'
        try:
            proc = _sp.Popen(
                ["bash", "-c", _wrapped], cwd=str(REPO), env=env,
                stdout=log_fp, stderr=_sp.STDOUT,
                stdin=_sp.DEVNULL, start_new_session=True,
            )
        except Exception as e:
            log_fp.close()
            raise HTTPException(500, f"Popen failed: {e}")
        # Don't close log_fp — Popen inherits it. Track pid so /api/task_status
        # can later check liveness via os.kill(pid, 0).
        result = {"ok": True, "action": action,
                  "pid": proc.pid, "log_path": str(log_path),
                  "log_name": log_path.name,
                  "started_at": ts,
                  "msg": f"started pid={proc.pid} → {log_path.name}"}
        _log_action(action, result)
        _record_round_step_for_action(action, body.get("domain"), True,
                                      f"pid={proc.pid}", _actor)
        return result

    if spec["type"] == "restart_self":
        # v3.0.99.40: on the lab server (control mode) the dashboard is a
        # systemd --user service → restart that, NOT sbatch on the cluster.
        if _CLUSTER_SSH:
            import subprocess as _sp
            _sp.Popen(["bash", "-c",
                       "sleep 1 && systemctl --user restart weed-dashboard"],
                      stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, start_new_session=True)
            result = {"ok": True, "action": action,
                      "msg": "restarting weed-dashboard.service (lab server)",
                      "note": "service restarts in ~1s; refresh shortly"}
            _log_action(action, result)
            return result
        script_path = REPO / "run_v3_0_30_dashboard_server.sh"
        sbatch_r = _shell(["sbatch", str(script_path)], timeout=15)
        if not sbatch_r["ok"]:
            result = {"ok": False, "action": action,
                      "msg": "sbatch failed: " + sbatch_r["stderr"]}
            _log_action(action, result); return result
        msg = sbatch_r["stdout"].strip()
        jid = os.environ.get("SLURM_JOB_ID", "")
        if jid:
            import subprocess as _sp
            _sp.Popen(
                ["bash", "-c", f"sleep 8 && scancel {jid}"],
                stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, start_new_session=True,
            )
        result = {"ok": True, "action": action, "msg": msg,
                  "note": "new dashboard job queued; this one will exit in 8s",
                  "next_step": "wait ~90s then refresh github.io"}
        _log_action(action, result)
        return result

    raise HTTPException(500, "unhandled action type")


@app.post("/api/refresh_registry")
@app.get("/api/refresh_registry")
def api_refresh_registry():
    """Wipe registry-index + class-pool disk caches so /classes re-scans on
    next load. Use after Brain harvest_new_datasets() adds new slugs."""
    # 1) in-memory registry caches — force reload by clearing per-domain cache
    _registry_index_cache.clear()   # v3.0.109: per-domain cache
    _registry_parse_cache["ts"] = 0.0
    _registry_parse_cache["data"] = None
    # 2) disk class_pool cache — delete files (next access rebuilds)
    n_removed = 0
    try:
        for p in _pool_cache_dir.glob("*.json"):
            try:
                p.unlink(); n_removed += 1
            except Exception:
                pass
    except Exception:
        pass
    # 3) registry mtime for fresh signal
    try:
        reg_mtime = REGISTRY_PATH.stat().st_mtime if REGISTRY_PATH.exists() else 0
    except Exception:
        reg_mtime = 0
    return JSONResponse({
        "ok": True,
        "pool_cache_files_removed": n_removed,
        "registry_mtime": reg_mtime,
        "msg": "caches invalidated — next /classes load will rescan",
    })


# ---------------------------------------------------------------- /classes
def _all_known_classes(domain: str = "weed") -> _List_cls[str]:
    """Class names for `domain`. For weed (default): the cwd12 species + bank folders
    + weed registry class_names (unchanged). For another domain: ONLY that
    domain's registered class_names (CWD12 + object_bank are weed-specific).
    v3.0.109: domain-scoped."""
    out: set = set()
    if domain == "weed":
        out |= set(_CWD12)
        bd = _bank_root()
        if bd.is_dir():
            for d in bd.iterdir():
                if d.is_dir():
                    # v3.60.0: legacy bank folders carry legacy labels
                    sp = (d.name if bank_vocabulary(bd) == "species"
                          else legacy_to_species(d.name)
                          if d.name in CWD12_LEGACY_LABELS else d.name)
                    out.add(sp)
    for c in _load_registry_index(domain).keys():
        out.add(c)
    return sorted(out)


def _class_image_pool(cls: str) -> _List_cls[dict]:
    """Return [{kind, slug, fname, cid}, ...] for all images claimed to be `cls`.
    Cross-source: bank crops + FLUX outputs + registered real-bbox datasets."""
    pool: list = []
    # 1) bank in use (v3.60.0: legacy bank folders are legacy labels; its
    #    crops keep kind 'bank', species-bank crops are 'banksp')
    bdir = _bank_dir_name(cls)
    broot = _bank_root()
    bd = broot / bdir if bdir is not None else None
    if bd is not None and bd.is_dir():
        for p in sorted(bd.iterdir()):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                pool.append({"kind": _bank_kind(broot), "slug": None,
                             "fname": p.name, "cid": None, "dir": bdir})
    # 2) flux (only for a cwd12 species — labels encode its cwd12 id)
    cid = _flux_cid(cls)
    if cid is not None:
        for ld in (_FLUX_LBL_DIR, _FLUX_SP_LBL_DIR):
            if not ld.is_dir():
                continue
            for lbl in sorted(ld.glob("*.txt")):
                try:
                    for line in lbl.read_text().splitlines():
                        parts = line.split()
                        if parts and parts[0].isdigit() and int(parts[0]) == cid:
                            img_name = lbl.stem + ".jpg"
                            if (ld.parent / "images" / img_name).is_file():
                                pool.append({"kind": "flux", "slug": None,
                                             "fname": img_name, "cid": cid})
                            break
                except Exception:
                    pass
    # 3) registry-tracked real datasets (sp8, holdout, future harvests)
    pool.extend(_reg_pool_for_class(cls))
    return pool


# ---- topic classification: organize 348 classes into navigable groups ----
_WEED_KEYWORDS = (
    "weed", "grass", "purslane", "amaranth", "morningglory", "ragweed",
    "sicklepod", "spurge", "nutsedge", "lantana", "parthenium", "carpetweed",
    "crabgrass", "goosegrass", "eclipta", "sida", "siamweed", "snakeweed",
    "pigweed", "smartweed", "chickweed", "fathen", "mayweed", "shepherd",
    "cranesbill", "knotweed", "silkybent", "blackgrass", "cleavers",
    "charlock", "kochia", "buttercup", "thistle", "nightshade",
)
_DISEASE_KEYWORDS = (
    "blight", "rot", "mildew", "rust", "spot", "scab", "virus", "mosaic",
    "healthy", "disease", "bacterial", "septoria", "anthrac", "canker",
    "yellow", "scald", "smut", "hispa", "blast", "esca", "powdery",
    "leafminer", "monilia", "phytoph", "fusarium",
)
_PEST_KEYWORDS = (
    "ant", "bee", "beetle", "caterpillar", "earthworm", "earwig",
    "grasshopper", "moth", "slug", "snail", "wasp", "weevil", "aphid",
    "thrip", "armyworm", "borer", "looper", "fly", "mite", "bug",
    "insect", "pest",
)
_CROP_KEYWORDS = (
    "apple", "tomato", "potato", "pepper", "corn", "maize", "rice",
    "wheat", "grape", "peach", "cherry", "strawberry", "cassava",
    "guava", "coconut", "lemon", "banana", "olive", "cucumber",
    "almond", "cardamom", "chilli", "clove", "tobacco", "coffee",
    "aloevera", "ginger", "galangal", "curcuma", "eggplant", "bilimbi",
    "cantaloupe", "papaya", "mango", "soybean", "cotton", "sugarcane",
    "groundnut", "bellpepper", "watermelon", "pineapple", "carrot",
)


# v3.0.43.2: persistent topic overrides — Brain agent (LLM-classified new
# species during harvest) + user (UI corrections). Takes precedence over
# keyword heuristic. Three-layer fallback chain:
#   1. class_topic_overrides.json (Brain + user)
#   2. keyword heuristic (this file)
#   3. 'other'
# v3.0.43.3: store moved to a shared module so dataset_discovery can write
# without duplicating IO logic.
_CLASS_TOPIC_OVERRIDES_FILE = REPO / "results" / "framework" / "class_topic_overrides.json"
# Make the env var visible to class_topic_store before we import it.
os.environ.setdefault("CLASS_TOPIC_OVERRIDES_FILE", str(_CLASS_TOPIC_OVERRIDES_FILE))
from .class_topic_store import (
    load_overrides as _load_topic_overrides,
    save_override as _save_override_raw,
)


def _save_topic_override(cls: str, topic: str) -> bool:
    """Backwards-compatible thin wrapper around class_topic_store.save_override."""
    return _save_override_raw(cls, topic)


def _class_topic(cls: str) -> str:
    """Categorize a class name for UI filtering.

    v3.0.43.16 (corrected ordering): CWD12 is INVIOLABLE — it's our
    project-specific filter category; LLM doesn't know about it, so its
    overrides must never demote a CWD12 species to plain 'weed'.
    Layer chain:
      1. CWD12 hardcoded set (highest priority, project-specific)
      2. user/Brain override file
      3. keyword heuristic
      4. 'other'"""
    # Layer 1: CWD12 inviolable
    if cls in _CWD12:
        return "cwd12"
    # Layer 2: explicit override (Brain LLM / user)
    overrides = _load_topic_overrides()
    if cls in overrides:
        return overrides[cls]
    # Layer 3: keyword heuristic
    cl = cls.lower()
    # WEED first — many disease/crop names also contain crop substrings, but
    # weed indicators are more specific to the laser-robot research goal.
    if any(k in cl for k in _WEED_KEYWORDS):
        return "weed"
    if any(k in cl for k in _DISEASE_KEYWORDS):
        return "disease"
    if any(k in cl for k in _PEST_KEYWORDS):
        return "pest"
    if any(k in cl for k in _CROP_KEYWORDS):
        return "crop"
    # Layer 3: tested all rules, no match
    return "other"


_registry_parse_cache = {"ts": 0.0, "data": None}
_REG_PARSE_TTL = float(os.environ.get("REG_PARSE_TTL_SEC", "15"))


def _get_cached_registry() -> dict:
    """Cached registry for /classes rendering. v3.0.83 Phase 5: source is
    `db.get_registry(domain='weed')` (Mongo authoritative, JSON fallback in db).
    Short TTL cache so the 355×-per-render path never re-queries (the original
    52MB-reparse bug that timed out the tunnel)."""
    now = time.time()
    if (now - _registry_parse_cache["ts"]) < _REG_PARSE_TTL and _registry_parse_cache["data"]:
        return _registry_parse_cache["data"]
    try:
        from . import db as _db
        data = _db.get_registry(domain="weed")
        _registry_parse_cache["ts"] = now
        _registry_parse_cache["data"] = data
        return data
    except Exception:
        # last-resort direct read (db already has its own JSON fallback)
        try:
            with open(REGISTRY_PATH) as f:
                data = _json.load(f)
            _registry_parse_cache["ts"] = now
            _registry_parse_cache["data"] = data
            return data
        except Exception:
            return _registry_parse_cache["data"] or {}


def _inline_thumb_data_uri(src_path: Path, w: int = 200) -> str:
    """Read an image from disk, scale to w pixels max, return data: URI.
    Falls back to '' if anything fails. Used for /classes landing cards so
    the page works even when many sub-requests would be slow / blocked by
    user's network."""
    try:
        from PIL import Image as _Im
        import io as _io, base64 as _b64
        im = _Im.open(src_path).convert("RGB")
        im.thumbnail((w, w), _Im.LANCZOS)
        buf = _io.BytesIO()
        im.save(buf, "JPEG", quality=80, optimize=True)
        b64 = _b64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception as e:
        log.debug(f"inline thumb fail {src_path}: {e}")
        return ""


def _class_summary_landing(cls: str, domain: str = "weed") -> dict:
    """Lightweight per-class summary for /classes landing — does NOT walk
    registry labels. Cheap enough that listing 50+ classes is sub-second.
    v3.0.109: `domain` scopes the slug lookup to one collection agent.
    Returns {n_bank, n_flux, n_reg_est, n_reg_slugs, first_thumb, first_thumb_data}.

    v3.0.43.2: first_thumb_data is a base64 data URI inlined into the HTML
    so the card always renders even if the user's network blocks subrequests
    to /thumb/... (e.g. through aggressive corporate firewalls)."""
    out = {"n_bank": 0, "n_flux": 0, "n_reg_est": 0, "n_reg_slugs": 0,
           "first_thumb": "", "first_thumb_data": ""}
    # bank — cheap iterdir
    bdir = _bank_dir_name(cls)
    broot = _bank_root()
    bd = broot / bdir if bdir is not None else None
    first_src = None
    if bd is not None and bd.is_dir():
        try:
            imgs = [p for p in sorted(bd.iterdir())
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
            out["n_bank"] = len(imgs)
            if imgs:
                out["first_thumb"] = (f"/thumb/{_bank_kind(broot)}/{bdir}/"
                                      f"{imgs[0].name}?w=256")
                first_src = imgs[0]
        except Exception:
            pass
    # flux — small (60-100 imgs total), walk is fine (legacy + species dirs)
    cid = _flux_cid(cls)
    if cid is not None:
        lbl_files = [lb for ld in (_FLUX_LBL_DIR, _FLUX_SP_LBL_DIR) if ld.is_dir()
                     for lb in sorted(ld.glob("*.txt"))]
        if lbl_files:
            n = 0
            first_flux = ""
            for lbl in lbl_files:
                try:
                    for line in lbl.read_text().splitlines():
                        p = line.split()
                        if p and p[0].isdigit() and int(p[0]) == cid:
                            n += 1
                            if not first_flux:
                                first_flux = lbl.stem + ".jpg"
                            break
                except Exception:
                    pass
            out["n_flux"] = n
            if not out["first_thumb"] and first_flux:
                out["first_thumb"] = f"/thumb/flux/{cls}/{first_flux}?w=256"
                ffp = _flux_img_path(first_flux)
                if ffp.is_file():
                    first_src = ffp
    # reg — DO NOT walk labels. Use cap × #slugs as estimate.
    slugs = _load_registry_index(domain).get(cls, [])
    out["n_reg_slugs"] = len(slugs)
    out["n_reg_est"] = 200 * len(slugs)  # upper-bound (cap is 200/slug)

    # v3.0.43.14: mark classes whose source slug was downloaded in the last
    # 24h with a 'new today' flag — surface tonight's data on /classes.
    # v3.0.43.17 PERF FIX: registry is 52MB. Use module-level cached parse
    # instead of reloading 355× per /classes render (which timed out the
    # Cloudflare tunnel at 100s+).
    out["is_new_today"] = False
    if slugs:
        try:
            reg_cached = _get_cached_registry()
            now = time.time()
            for sg_tuple in slugs:
                slug = sg_tuple[0]
                info = (reg_cached.get("datasets") or {}).get(slug) or {}
                dl_at = info.get("downloaded_at")
                if not dl_at: continue
                try:
                    from datetime import datetime as _dt
                    t = _dt.fromisoformat(dl_at.replace("Z", "+00:00")).timestamp()
                    if (now - t) < 24 * 3600:
                        out["is_new_today"] = True
                        break
                except Exception:
                    pass
        except Exception:
            pass

    # v3.0.43.6: when bank+flux missed (non-CWD12 class), fall back to a
    # representative image from the first slug that has this class.
    # v3.0.43.7: cache the resolved path to disk so subsequent loads don't
    # repeat the rglob (which was hitting 30s timeouts for ~350 classes).
    # v3.0.43.20 (USER BUG REPORT): the previous code picked the SLUG's first
    # image regardless of class. So if a slug has 6 classes (Am/Co/Por/Eu/...),
    # ALL 6 class cards showed the same thumb. Fix: use _reg_pool_for_class
    # which actually walks labels and returns images CONTAINING this class.
    # v3.0.43.22c: FAST class-specific thumb via class-NAMED folder. Big
    # plant-disease slugs store images per class:
    #   {lp}/Dataset/<raw>/(images/)*.jpg, {lp}/PlantVillage/<raw>/*.jpg,
    #   {lp}/<raw>/*.jpg. The folder name already identifies the class, so we
    #   need ZERO label reads. The old code here called
    #   _reg_pool_for_class(cap=10) which read 20K+ label .txt per disease
    #   class on detection slugs (kg_karagwaanntreasure) → 70-85s/class,
    #   5-6h prewarm. This targeted probe is ~30 stats/class.
    if first_src is None and slugs:
        try:
            reg = _get_cached_registry()
            # v3.0.43.22e: bounded BFS auto-discovery of the class-named
            # folder, replacing the hardcoded-wrapper guessing (which missed
            # PlantDiseasesDataset/, Agricultural-crops/, BangladeshiCrops/…).
            for slug_tuple in slugs[:4]:
                slug = slug_tuple[0]
                raw = slug_tuple[2] if len(slug_tuple) >= 3 else None
                if not raw:
                    continue
                info = (reg.get("datasets") or {}).get(slug) or {}
                lp = info.get("local_path")
                if not lp or not os.path.isdir(lp):
                    continue
                base = _find_class_folder(Path(lp), raw)
                if base is None:
                    continue
                for imgdir in (base, base / "images"):
                    if not imgdir.is_dir():
                        continue
                    try:
                        for p in imgdir.iterdir():
                            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                                first_src = p
                                break
                    except Exception:
                        pass
                    if first_src:
                        break
                if first_src:
                    break
        except Exception as e:
            log.debug(f"class-folder thumb fail {cls}: {e}")
    # Type-A (shared flat images/+labels/, class encoded by cid): no
    # class-named folder, so fall to the label-reading pool — but it's now
    # scan-capped and these slugs are small (weedsense 1.1K, cottonweed 3.4K).
    if first_src is None and slugs:
        try:
            pool = _reg_pool_for_class(cls, per_slug_cap=10)
            if pool:
                e0 = pool[0]
                slug = e0.get("slug"); fn = e0.get("fname")
                if slug and fn:
                    found = find_image_in_slug(slug, fn)
                    if found is not None:
                        first_src = found[0]
        except Exception as e:
            log.debug(f"reg-fallback class-specific thumb fail {cls}: {e}")
    # OLD path (slug-first-image, NOT class-specific) — kept as final fallback
    # if class-specific lookup failed
    if first_src is None and slugs:
        thumb_cache_p = _pool_cache_dir / f"_thumb_src_{cls}.txt"
        try:
            reg_mtime = REGISTRY_PATH.stat().st_mtime if REGISTRY_PATH.exists() else 0
        except Exception:
            reg_mtime = 0
        cached = None
        cache_hit_empty = False
        if thumb_cache_p.is_file():
            try:
                cstat = thumb_cache_p.stat()
                if cstat.st_mtime >= reg_mtime:
                    txt = thumb_cache_p.read_text().strip()
                    if not txt:
                        # v3.0.99.48: empty cache = "searched, no image found".
                        # BUT images can arrive AFTER we cached empty, via an
                        # incremental rsync that fills a previously-empty slug
                        # dir WITHOUT bumping registry mtime (lab_pull_datasets
                        # doesn't re-mirror). Without a TTL the class stays
                        # no-image forever until a full re-mirror. Re-search if
                        # the empty cache is stale so newly-harvested/synced
                        # images auto-surface (serves the growing-dataset goal).
                        if (time.time() - cstat.st_mtime) < 600:  # v3.0.99.51: 10min (was 30) — surface new data faster
                            cache_hit_empty = True  # recent miss; trust it
                        # else: fall through to re-search (cache_hit_empty False)
                    else:
                        cp = Path(txt)
                        if cp.is_file():
                            cached = cp
            except Exception:
                pass
        if cached is not None:
            first_src = cached
        elif cache_hit_empty:
            pass  # nothing to find, skip search
        else:
            # Cache miss — do the search (max 1 slug, no rglob) and persist
            try:
                reg = _get_cached_registry()
                # Only the FIRST slug, not 3 — speed > exhaustive search
                for slug_tuple in slugs[:1]:
                    slug = slug_tuple[0]
                    info = (reg.get("datasets") or {}).get(slug) or {}
                    lp = info.get("local_path")
                    if not lp or not os.path.isdir(lp):
                        continue
                    lpp = Path(lp)
                    # Try common subpaths only (no rglob — too slow on Lustre)
                    for try_d in (lpp / "images", lpp / "train" / "images",
                                   lpp / "valid" / "images", lpp):
                        if not try_d.is_dir():
                            continue
                        try:
                            for p in try_d.iterdir():
                                if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                                    first_src = p
                                    break
                        except Exception:
                            pass
                        if first_src:
                            break
                    if first_src:
                        break
                # v3.0.43.21: classification-style fallback — if no YOLO
                # images/labels structure, try the raw-class-named subdir
                # under common parents (PlantVillage/, dataset/, data/, lp/).
                # Many plant-disease classification slugs store imgs as:
                #   {lp}/PlantVillage/Potato___Early_blight/*.jpg
                # The raw class name is the third tuple element from idx.
                if first_src is None and slugs:
                    raw = slugs[0][2] if len(slugs[0]) >= 3 else None
                    if raw:
                        for slug_tuple in slugs[:2]:
                            slug = slug_tuple[0]
                            info = (reg.get("datasets") or {}).get(slug) or {}
                            lp = info.get("local_path")
                            if not lp or not os.path.isdir(lp):
                                continue
                            lpp = Path(lp)
                            cand_parents = [lpp, lpp / "PlantVillage",
                                            lpp / "dataset", lpp / "data",
                                            lpp / "train", lpp / "valid",
                                            lpp / "test"]
                            for parent in cand_parents:
                                target = parent / raw
                                if target.is_dir():
                                    try:
                                        for p in target.iterdir():
                                            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                                                first_src = p
                                                break
                                    except Exception:
                                        pass
                                if first_src:
                                    break
                            if first_src:
                                break
                # Persist whatever we found.
                # v3.0.99.51 BUGFIX: the empty marker must be written ONCE and
                # then left alone. Previously every /classes render that still
                # found nothing REWROTE the empty file → refreshed its mtime →
                # the 30min TTL clock reset on every render → images that
                # arrived later NEVER auto-surfaced (the loop renders /classes
                # far more often than every 30min). Now: cache a real hit
                # always, but only write the empty marker if none exists yet,
                # so the TTL ages from FIRST empty-discovery and re-search fires
                # on schedule once data lands.
                try:
                    if first_src:
                        thumb_cache_p.write_text(str(first_src))
                    elif not thumb_cache_p.exists():
                        thumb_cache_p.write_text("")
                except Exception:
                    pass
            except Exception as e:
                log.debug(f"reg-fallback thumb fail {cls}: {e}")

    # Inline thumbnail data URI for robust display.
    # CWD12 (bank+flux) → 200px; non-CWD12 (reg) → 140px to keep page light.
    if first_src is not None:
        thumb_w = 200 if cls in _CWD12 else 140
        out["first_thumb_data"] = _inline_thumb_data_uri(first_src, w=thumb_w)
    return out


def _pool_entry_urls(entry: dict, cls: str) -> tuple:
    """Return (exemplar_key, thumb_url, raw_url, src_tag) for a pool entry dict."""
    kind = entry["kind"]
    fn = entry["fname"]
    slug = entry.get("slug")
    if kind in ("bank", "banksp"):
        bdir = entry.get("dir") or _bank_dir_name(cls)
        return (f"{kind}/{bdir}/{fn}",
                f"/thumb/{kind}/{bdir}/{fn}?w=256",
                f"/audit/raw/{kind}/{bdir}/{fn}",
                "bank")
    if kind == "flux":
        return (f"flux/{fn}",
                f"/thumb/flux/{cls}/{fn}?w=256",
                f"/audit/raw/flux/{fn}",
                "flux")
    if kind == "reg":
        return (f"reg/{slug}/{fn}",
                f"/thumb_reg/{slug}/{cls}/{fn}?w=256",
                f"/raw_reg/{slug}/{cls}/{fn}",
                slug or "reg")
    return (f"unk/{fn}", "", "", "?")


_CLASSES_CSS = """
  body { font-family: -apple-system, "PingFang SC", sans-serif;
         margin: 0; padding: 18px; background: #f2f3f7; color: #1a1a1d; }
  header { background: #fff; padding: 16px 22px; border-radius: 10px;
           margin-bottom: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }
  header h1 { margin: 0 0 4px 0; font-size: 20px; }
  header a { color: #06c; text-decoration: none; }
  header .sub { color: #666; font-size: 13px; }
  .layout { display: grid; grid-template-columns: 240px 1fr; gap: 16px; }
  .sidebar { background: #fff; border-radius: 10px; padding: 12px 0;
             box-shadow: 0 1px 3px rgba(0,0,0,0.06); height: calc(100vh - 120px);
             overflow-y: auto; position: sticky; top: 16px; }
  .sidebar a { display: block; padding: 7px 14px; color: #333;
               text-decoration: none; font-size: 13px; border-left: 3px solid transparent; }
  .sidebar a:hover { background: #f4f7fc; }
  .sidebar a.active { background: #e8f1ff; border-left-color: #06c;
                      color: #06c; font-weight: 600; }
  .sidebar .row-counts { color: #888; font-size: 11px; font-family: ui-monospace, monospace; }
  main { background: #fff; border-radius: 10px; padding: 16px 22px;
         box-shadow: 0 1px 3px rgba(0,0,0,0.06); }
  main h2 { margin: 0 0 4px 0; font-size: 20px; }
  .meta { color: #666; font-size: 13px; margin-bottom: 12px; }
  .filters { display: flex; gap: 8px; margin: 14px 0; flex-wrap: wrap; }
  .filters button { background: #f4f4f7; border: 1px solid #ddd;
                    padding: 6px 14px; border-radius: 20px; cursor: pointer;
                    font-size: 13px; }
  .filters button.on { background: #06c; color: #fff; border-color: #06c; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
          gap: 12px; }
  .card { background: #fafafa; border-radius: 6px; overflow: hidden;
          position: relative; transition: outline 0.15s; outline: 2px solid transparent; }
  .card.exemplar { outline-color: #38a169; }
  .card.bad     { outline-color: #e53e3e; outline-style: dashed; opacity: 0.55; }
  .card.rebox   { outline-color: #f59e0b; }
  .card img { width: 100%; height: 160px; object-fit: cover;
              cursor: zoom-in; display: block; background: #eee; }
  .card .meta-row { padding: 6px 8px; font-size: 11px; color: #777;
                    font-family: ui-monospace, monospace; word-break: break-all;
                    border-top: 1px solid #eee; max-height: 28px; overflow: hidden; }
  .card .verdict-row { display: flex; gap: 4px; padding: 6px 8px;
                       border-top: 1px solid #eee; }
  .card .verdict-row button { flex: 1; padding: 4px 0; border: 1px solid #ddd;
                              background: #fff; cursor: pointer; font-size: 14px;
                              border-radius: 4px; transition: all 0.1s; }
  .card .verdict-row button.ok { color: #38a169; }
  .card .verdict-row button.ng { color: #e53e3e; }
  .card .verdict-row button.rb { color: #f59e0b; }
  .card .verdict-row button:hover { background: #f0f0f0; }
  .card .verdict-row button.on.ok { background: #38a169; color: #fff; border-color: #38a169; }
  .card .verdict-row button.on.ng { background: #e53e3e; color: #fff; border-color: #e53e3e; }
  .card .verdict-row button.on.rb { background: #f59e0b; color: #fff; border-color: #f59e0b; }
  .card .src-tag { position: absolute; top: 4px; left: 4px;
                   background: rgba(0,0,0,0.65); color: #fff; font-size: 10px;
                   padding: 2px 6px; border-radius: 3px; }
  .badge { display: inline-block; padding: 2px 6px; border-radius: 3px;
           font-size: 11px; font-weight: 600; margin-left: 4px; }
  .badge.exemplar { background: #d1fae5; color: #065f46; }
  .badge.bad { background: #fee2e2; color: #991b1b; }
  .badge.rebox { background: #fef3c7; color: #92400e; }
  .help { background: #fffbe6; border-left: 3px solid #f59e0b; padding: 8px 12px;
          border-radius: 5px; font-size: 13px; margin: 10px 0; }
"""


# ====================================================================
# v3.0.99.18 — ANNOTATION GUIDANCE PANEL (user 2026-06-09): for each
# collected dataset, tell the human operator EXACTLY what to do when
# fine-annotating in Roboflow — is the class schema real names / numeric
# placeholders / generic / CWD12-mappable / unlabeled, and the recommended
# action. Answers "how do I label this messy data, and what's in v2/v3/v4".
# ====================================================================
# v3.60.0: a class counts as cwd12 only when it names one of the twelve
# species (species_of; a cwd12 copy by its id space). The old name map was
# built on the legacy labels plus aliases, so real Cyperus, Digitaria and
# Ipomoea were reported as the cwd12 classes that hold other species.
_CWD12_LIST_TEXT = ", ".join(CWD12_COMMON[sp] for sp in CWD12_SPECIES)


def _norm_cls_name(s):
    return "".join(c for c in str(s).lower() if c.isalnum())


def _classify_dataset_classes(class_names, slug: str = ""):
    """Return {type, cwd12, action} for an annotation-guidance row."""
    if slug in CWD12_ID_SPACE:
        return {"type": "cwd12", "cwd12": sorted(set(CWD12_ID_SPACE[slug])),
                "action": "cwd12 copy, labelled by class id → verify the boxes; its stored "
                          "class names are not used"}
    cn = [str(c) for c in (class_names or []) if str(c).strip()]
    if not cn:
        return {"type": "unlabeled", "cwd12": [],
                "action": "No labels → annotate every image in Roboflow (draw boxes + assign species)"}
    numeric = [c for c in cn if c.strip().lstrip("-").isdigit()]
    named = [c for c in cn if not c.strip().lstrip("-").isdigit()]
    if is_legacy_label_list(cn):
        cwd12 = sorted({legacy_to_species(c) for c in named if c in CWD12_LEGACY_LABELS})
    else:
        cwd12 = sorted({species_of(c) for c in named if species_of(c)})
    if not named:
        return {"type": "numeric", "cwd12": [],
                "action": "Numeric placeholders (0/1/2…) → re-upload with real names (uploader is fixed), then verify"}
    if cwd12 and len(cwd12) == len(set(named)):
        return {"type": "cwd12", "cwd12": cwd12,
                "action": "Real names, all cwd12 species → just verify the boxes are accurate in Roboflow"}
    if cwd12:
        return {"type": "mixed", "cwd12": cwd12,
                "action": "Some CWD12 + some generic/numeric → verify the CWD12 ones; judge or drop the rest per box"}
    return {"type": "generic", "cwd12": [],
            "action": "Real but generic or non-cwd12 names → judge the actual species per box; "
                      f"map to a cwd12 species ({_CWD12_LIST_TEXT}) only when it is one"}


@app.get("/api/annotation_status")
def api_annotation_status():
    """Per-dataset annotation guidance for the human labeler."""
    try:
        reg = json.load(open(REGISTRY_PATH))
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
    ds = reg.get("datasets", {}) or {}
    try:
        sv = _slug_verdict_state()
    except Exception:
        sv = {}
    rows = []
    summary = {"cwd12": 0, "mixed": 0, "generic": 0, "numeric": 0, "unlabeled": 0}
    for slug, info in ds.items():
        if info.get("status") != "downloaded":
            continue
        cn = info.get("class_names") or []
        c = _classify_dataset_classes(cn, slug)
        summary[c["type"]] = summary.get(c["type"], 0) + 1
        rows.append({
            "slug": slug,
            "source": info.get("source", "?"),
            "images": info.get("local_images", 0),
            "class_names": [str(x) for x in cn][:20],
            "n_classes": len(cn),
            "type": c["type"],
            "cwd12": c["cwd12"],
            "action": c["action"],
            "roboflow_synced": bool(info.get("roboflow_synced")),
            "verdict": sv.get(slug),
            "harvest_round": info.get("harvest_round"),
        })
    # named/cwd12 first, then mixed/generic, numeric, unlabeled
    order = {"cwd12": 0, "mixed": 1, "generic": 2, "numeric": 3, "unlabeled": 4}
    rows.sort(key=lambda r: (order.get(r["type"], 9), -(r["images"] or 0)))
    return JSONResponse({"ok": True, "n_datasets": len(rows),
                         "summary": summary, "rows": rows,
                         "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})


@app.get("/annotate", response_class=HTMLResponse)
def annotate_page():
    html = '''<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>🏷️ Labeling Guide</title><style>
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;background:#f5f7fa;color:#1a1a1d}
 .hero{background:linear-gradient(135deg,#0f172a,#1e293b);color:#fff;padding:1.4rem 2rem}
 .hero h1{margin:0 0 .3rem}.hero .sub{opacity:.85;font-size:13px;line-height:1.5}
 .nav{background:#fff;padding:.6rem 2rem;border-bottom:1px solid #e5e7eb}
 .nav a{margin-right:1rem;color:#0e7c66;text-decoration:none;font-size:14px}
 .wrap{padding:1.2rem 2rem}
 .pipe{background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;padding:.7rem 1rem;font-size:13px;margin:0 0 1rem;color:#1e3a8a}
 .pipe a{color:#2563eb;font-weight:700;text-decoration:none}
 .legend{display:flex;gap:10px;flex-wrap:wrap;margin:.6rem 0 1rem}
 .lg{background:#fff;border-radius:8px;padding:.5rem .8rem;font-size:12px;box-shadow:0 1px 3px rgba(0,0,0,.06)}
 .tblwrap{overflow-x:auto;-webkit-overflow-scrolling:touch;border-radius:10px}
 table{width:100%;min-width:820px;border-collapse:collapse;background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,.06)}
 th,td{padding:.55rem .7rem;text-align:left;font-size:13px;border-bottom:1px solid #f0f2f5;vertical-align:top}
 th{background:#0f172a;color:#fff;font-size:12px;position:sticky;top:0}
 .badge{padding:.12rem .5rem;border-radius:20px;font-size:11px;font-weight:700;color:#fff;white-space:nowrap}
 .cwd12{background:#0e7c66}.mixed{background:#0ea5e9}.generic{background:#d97706}.numeric{background:#dc2626}.unlabeled{background:#6b7280}
 .cls{font-family:ui-monospace,Menlo,monospace;font-size:11px;color:#444}
 .stat{display:inline-block;background:#fff;border-radius:8px;padding:.5rem .9rem;margin-right:.5rem;margin-bottom:.4rem;box-shadow:0 1px 3px rgba(0,0,0,.06)}
 .stat b{font-size:20px;font-family:ui-monospace,monospace}
 a.rev{color:#0e7c66;font-weight:600;text-decoration:none}
 @media(max-width:640px){.hero,.nav,.wrap{padding-left:1rem;padding-right:1rem}}
</style></head><body>
<div style="padding:10px 16px;background:#0b1220"><a href="/agent/weed" style="display:inline-block;text-decoration:none;background:#1e293b;color:#93c5fd;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px">&larr; Mission Control</a></div>
<div class="hero"><h1>🏷️ Labeling Guide</h1>
<div class="sub">A read-only reference: for each collected dataset, what its class names are (real / numeric / generic / CWD12) and exactly how a human should label it. This page tells you <em>what to do</em> — do the actual push &amp; label work in the Labeling Console.</div></div>
<div class="nav"><a href="/agent/weed">🛰️ Mission Control</a><a href="/classes">📋 Browse Data</a><a href="/slugs">📦 Datasets</a><a href="/labeling">🎯 Labeling Console</a><a href="/roboflow">📊 Roboflow</a><a href="/annotate" style="font-weight:700">🏷️ Guide</a></div>
<div class="wrap">
 <div class="pipe">Pipeline: <strong>Browse Data → Datasets → Labeling Guide (you are here) → Labeling Console</strong>. Read the recommended action per dataset below, then push &amp; label in the <a href="/labeling">🎯 Labeling Console</a>.</div>
 <div id="stats">loading…</div>
 <div class="legend">
  <span class="lg"><span class="badge cwd12">CWD12</span> every class is a cwd12 species (Crabgrass and Nutsedge are not) → just verify</span>
  <span class="lg"><span class="badge mixed">MIXED</span> some CWD12 + others → verify + judge the rest</span>
  <span class="lg"><span class="badge generic">GENERIC</span> generic (weed/crop) → judge species per box</span>
  <span class="lg"><span class="badge numeric">NUMERIC</span> numeric placeholders → re-upload with real names, then verify</span>
  <span class="lg"><span class="badge unlabeled">UNLABELED</span> no labels → label each image</span>
 </div>
 <div class="tblwrap"><table id="tbl"><thead><tr><th>Dataset slug</th><th>Source</th><th>Images</th><th>Type</th><th>Class names (real)</th><th>CWD12 hits</th><th>Roboflow</th><th>What to do</th></tr></thead><tbody></tbody></table></div>
</div>
<script>
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
async function load(){
 const stats=document.getElementById('stats');
 let d;
 try{
   const resp=await fetch('/api/annotation_status',{credentials:'include'});
   if(!resp.ok){stats.innerHTML='⚠️ HTTP '+resp.status;return}
   d=await resp.json();
 }catch(e){stats.innerHTML='⚠️ could not load: '+esc(e);return}
 if(!d.ok){stats.innerHTML='⚠️ '+esc(d.error||'unknown error');return}
 const s=d.summary||{};
 const when=d.generated_at?(' · updated '+esc(d.generated_at.replace('T',' '))):'';
 stats.innerHTML=
   `<span class="stat"><b>${d.n_datasets}</b> datasets</span>`+
   `<span class="stat" style="color:#0e7c66"><b>${s.cwd12||0}</b> CWD12 real-name</span>`+
   `<span class="stat" style="color:#0ea5e9"><b>${s.mixed||0}</b> mixed</span>`+
   `<span class="stat" style="color:#d97706"><b>${s.generic||0}</b> generic</span>`+
   `<span class="stat" style="color:#dc2626"><b>${s.numeric||0}</b> numeric</span>`+
   `<span class="stat" style="color:#6b7280"><b>${s.unlabeled||0}</b> unlabeled</span>`+
   `<span style="font-size:12px;color:#94a3b8">${when}</span>`;
 const tb=document.querySelector('#tbl tbody');tb.innerHTML='';
 const rows=d.rows||[];
 if(!rows.length){tb.innerHTML='<tr><td colspan="8" style="text-align:center;color:#94a3b8;padding:1.5rem">No downloaded datasets yet.</td></tr>';return}
 for(const r of rows){
   const tr=document.createElement('tr');
   const rfp=(r.harvest_round&&r.harvest_round!==1)?('weed-crop-agent-v'+r.harvest_round):'weed-crop-agent-dataset';
   const rfurl='https://app.roboflow.com/a-test-of-will/'+rfp+'/browse?queryText=tag%3A'+encodeURIComponent(r.slug);
   const typ=esc(r.type||'unlabeled');
   tr.innerHTML=`<td><a class="rev" href="/gallery/${encodeURIComponent(r.slug)}" target="_blank">${esc(r.slug)}</a></td>`+
     `<td>${esc(r.source)}</td><td>${(r.images||0).toLocaleString()}</td>`+
     `<td><span class="badge ${typ}">${typ.toUpperCase()}</span></td>`+
     `<td class="cls">${esc((r.class_names||[]).join(', '))||'—'}</td>`+
     `<td class="cls">${esc((r.cwd12||[]).join(', '))||'—'}</td>`+
     `<td>${r.roboflow_synced?('<a class="rev" href="'+rfurl+'" target="_blank">📡 view</a>'):'⏳ pending'}</td>`+
     `<td>${esc(r.action)}</td>`;
   tb.appendChild(tr);
 }
}
load();setInterval(load,60000);
</script></body></html>'''
    return HTMLResponse(html)


# ====================================================================
# v3.0.99.24 (A5 + B) — LABELING CONTROL + HISTORY panel. Implements the
# professor's design: per dataset, the human decides how many images to push
# to Roboflow (agent recommends a diverse/uncertain sample), labels in Roboflow,
# then deletes to free quota. MongoDB (labeling_tracker) records the full
# lifecycle: collected / pushed / in-roboflow / human-labeled / verified.
# ====================================================================
def _spawn_rf_sync(tail_args, action):
    """Spawn `python -m roboflow_sync <tail_args>` with the RF key, logged + RC-marked."""
    import subprocess as _sp, shlex as _shlex
    env = os.environ.copy()
    try:
        with open(_ROBOFLOW_KEY_FILE) as f:
            k = f.read().strip()
        env["ROBOFLOW_API_KEY"] = k
        env["ROBOFLOW_KEY"] = k
    except Exception as e:
        return {"ok": False, "action": action, "msg": f"RF key unreadable: {e}"}
    argv = ["python", "-u", "-m",
            "weed_optimizer_framework.tools.roboflow_sync"] + list(tail_args)
    inner = " ".join(_shlex.quote(a) for a in argv)
    wrapped = f'{inner}; rc=$?; echo "__ACTION_RC__=$rc"; exit $rc'
    ts = time.strftime("%Y%m%d_%H%M%S")
    try:
        _AGENT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    log = _AGENT_LOG_DIR / f"{action}_{ts}.log"
    try:
        fp = open(log, "wb")
        proc = _sp.Popen(["bash", "-c", wrapped], cwd=str(REPO), env=env,
                         stdout=fp, stderr=_sp.STDOUT, stdin=_sp.DEVNULL,
                         start_new_session=True)
    except Exception as e:
        return {"ok": False, "action": action, "msg": f"spawn failed: {e}"}
    res = {"ok": True, "action": action, "pid": proc.pid,
           "log_path": str(log), "log_name": log.name, "started_at": ts,
           "msg": f"started pid={proc.pid} → {log.name}"}
    _log_action(action, res)
    return res


@app.post("/api/labeling/push")
async def api_labeling_push(request: Request, payload: dict = Body(...)):
    slug = str(payload.get("slug", ""))
    if not _re_cls.match(r'^[A-Za-z0-9_.-]+$', slug):
        raise HTTPException(400, "bad slug")
    # v3.9.3: spends shared Roboflow quota with someone else's data — same guard.
    _require_dataset_owner(_actor_from_request(request), slug, "push to labeling")
    # v3.0.128 (Z4): enforce the user-set per-domain push cap as the UPPER limit.
    # If n is omitted, default to the cap; otherwise clamp n down to the cap.
    domain = str(payload.get("domain") or "weed")
    cap = _get_push_cap(domain)
    try:
        n = int(payload.get("n", cap))
    except (TypeError, ValueError):
        n = cap
    n = max(1, min(n, cap))
    proj = payload.get("project") or "weed-crop-agent-clean"
    if not _re_cls.match(r'^[A-Za-z0-9_.-]+$', proj):
        raise HTTPException(400, "bad project")
    res = _spawn_rf_sync(
        ["push-slug", "--slug", slug, "--n", str(n), "--project", proj],
        "labeling_push")
    if isinstance(res, dict):
        res["n_capped"] = n
        res["push_cap"] = cap
    return JSONResponse(res)


@app.post("/api/labeling/delete")
async def api_labeling_delete(request: Request, payload: dict = Body(...)):
    slug = str(payload.get("slug", ""))
    if not _re_cls.match(r'^[A-Za-z0-9_.-]+$', slug):
        raise HTTPException(400, "bad slug")
    # v3.9.3: removes images from the shared Roboflow project — uploader/admin only.
    _require_dataset_owner(_actor_from_request(request), slug, "remove from labeling")
    proj = payload.get("project") or "weed-crop-agent-clean"
    if not _re_cls.match(r'^[A-Za-z0-9_.-]+$', proj):
        raise HTTPException(400, "bad project")
    return JSONResponse(_spawn_rf_sync(
        ["delete-slug", "--slug", slug, "--project", proj, "--apply"],
        "labeling_delete"))


@app.post("/api/labeling/simulate")
async def api_labeling_simulate(payload: dict = Body(...)):
    """v3.0.99.32: end-to-end verify the human-in-the-loop labeling lifecycle by
    advancing a slug's already-pushed images through agent_labeled → human_labeled
    → human_verified → deleted (simulates the human completing labeling in Roboflow).
    Makes the dashboard lifecycle counts non-zero so the full loop is demonstrably
    closed, not just the push step."""
    slug = str(payload.get("slug", ""))
    if not _re_cls.match(r'^[A-Za-z0-9_.-]+$', slug):
        raise HTTPException(400, "bad slug")
    proj = payload.get("project") or "weed-crop-agent-clean"
    delete = bool(payload.get("delete", True))
    try:
        from weed_optimizer_framework.tools import labeling_tracker as LT
        res = LT.simulate_cycle(slug, project=proj, delete=delete)
        return JSONResponse({"ok": True, **res})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/api/labeling_status")
def api_labeling_status():
    try:
        from weed_optimizer_framework.tools import labeling_tracker as LT
        ov = LT.overall()
    except Exception as e:
        ov = {"total": {}, "per_slug": {}, "error": str(e)}
    try:
        reg = json.load(open(REGISTRY_PATH))
        ds = reg.get("datasets", {}) or {}
    except Exception:
        ds = {}
    # v3.0.99.26 (C): DINOv2 trusted-pool similarity score per slug (garbage filter)
    dino = {}
    try:
        dp = REPO / "results" / "framework" / "dinov2_curator" / "slug_scores.json"
        if dp.is_file():
            for s, rec in (json.load(open(dp)) or {}).items():
                if isinstance(rec, dict) and rec.get("score") is not None:
                    dino[s] = round(float(rec["score"]), 3)
    except Exception:
        pass
    per = ov.get("per_slug", {})
    rows = []
    for slug, info in ds.items():
        if info.get("status") != "downloaded":
            continue
        c = per.get(slug, {})
        rows.append({
            "slug": slug,
            "total_images": info.get("local_images", 0),
            "pushed": c.get("pushed", 0),
            "in_roboflow": c.get("in_roboflow", 0),
            "agent_labeled": c.get("agent_labeled", 0),
            "human_labeled": c.get("human_labeled", 0),
            "human_verified": c.get("human_verified", 0),
            "dino_score": dino.get(slug),
            "class_names": [str(x) for x in (info.get("class_names") or [])][:8],
        })
    rows.sort(key=lambda r: -(r["total_images"] or 0))
    return JSONResponse({"ok": True, "total": ov.get("total", {}),
                         "n_datasets": len(rows), "rows": rows})


@app.get("/labeling", response_class=HTMLResponse)
def labeling_page():
    html = '''<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>🏷️ Labeling Console</title><style>
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;background:#f5f7fa;color:#1a1a1d}
 .hero{background:linear-gradient(135deg,#0f172a,#1e293b);color:#fff;padding:1.3rem 2rem}
 .hero h1{margin:0 0 .3rem}.hero .sub{opacity:.85;font-size:13px}
 .nav{background:#fff;padding:.6rem 2rem;border-bottom:1px solid #e5e7eb}
 .nav a{margin-right:1rem;color:#0e7c66;text-decoration:none;font-size:14px}
 .wrap{padding:1.1rem 2rem}
 .stats{margin:.3rem 0 1rem}.stat{display:inline-block;background:#fff;border-radius:8px;padding:.5rem .9rem;margin-right:.5rem;box-shadow:0 1px 3px rgba(0,0,0,.06)}
 .stat b{font-size:20px;font-family:ui-monospace,monospace}
 table{width:100%;border-collapse:collapse;background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,.06)}
 th,td{padding:.5rem .6rem;text-align:left;font-size:13px;border-bottom:1px solid #f0f2f5}
 th{background:#0f172a;color:#fff;font-size:12px}
 input.n{width:64px;padding:.25rem;border:1px solid #ccd;border-radius:5px}
 button{padding:.3rem .6rem;border-radius:6px;border:1px solid #0e7c66;background:#0e7c66;color:#fff;cursor:pointer;font-size:12px}
 button.del{background:#dc2626;border-color:#dc2626}
 button.exp{background:#0ea5e9;border-color:#0ea5e9}
 .cls{font-family:ui-monospace,monospace;font-size:11px;color:#555}
 .toast{position:fixed;bottom:20px;right:20px;background:#0e7c66;color:#fff;padding:10px 16px;border-radius:8px;font-size:13px;display:none}
 .toast.show{display:block}
</style></head><body>
<div style="padding:10px 16px;background:#0b1220"><a href="/agent/weed" style="display:inline-block;text-decoration:none;background:#1e293b;color:#93c5fd;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px">&larr; Mission Control</a></div>
<div class="hero"><h1>🏷️ Labeling Console (human-in-the-loop)</h1>
<div class="sub">Design: push only <b>a few</b> images per dataset (you choose how many) → label in Roboflow → export back to the cluster → delete to save quota → push the next batch. Mongo tracks everything.</div></div>
<div class="nav"><a href="/">🏠 hub</a><a href="/rounds">🔄 rounds</a><a href="/annotate">🏷️ annotate</a><a href="/labeling" style="font-weight:700">🎯 labeling</a><a href="/roboflow">📊 roboflow</a></div>
<div class="wrap">
 <div class="stats" id="stats">loading…</div>
 <table id="tbl"><thead><tr><th>Dataset</th><th>Total</th><th>DINO</th><th>Pushed</th><th>In RF</th><th>agent-labeled</th><th>human-labeled</th><th>human-verified</th><th>Class names</th><th>Actions</th></tr></thead><tbody></tbody></table>
 <p style="font-size:12px;color:#888;margin-top:1rem">How it works: <b>Push N</b> = sample N images (evenly, representative) to Roboflow (weed-crop-agent-clean, with real names) for human labeling;
 <b>📡 review/label</b> = draw boxes on the Roboflow site; <b>⬇️ export</b> = download labeled data back to the cluster (use the download-merge button on the console); <b>🗑 delete</b> = remove from RF after labeling to save quota.</p>
</div>
<div class="toast" id="toast"></div>
<script>
function toast(m){const t=document.getElementById('toast');t.textContent=m;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),2500)}
async function load(){
 const d=await (await fetch('/api/labeling_status',{credentials:'include'})).json();
 const t=d.total||{};
 document.getElementById('stats').innerHTML=
  `<span class="stat"><b>${d.n_datasets||0}</b> datasets</span>`+
  `<span class="stat" style="color:#0e7c66"><b>${t.in_roboflow||0}</b> in RF to label</span>`+
  `<span class="stat" style="color:#16a34a"><b>${t.human_labeled||0}</b> human-labeled</span>`+
  `<span class="stat" style="color:#0ea5e9"><b>${t.human_verified||0}</b> human-verified</span>`+
  `<span class="stat"><b>${t.pushed||0}</b> total pushed</span>`;
 const tb=document.querySelector('#tbl tbody');tb.innerHTML='';
 for(const r of (d.rows||[])){
  const tr=document.createElement('tr');
  const rfurl='https://app.roboflow.com/a-test-of-will/weed-crop-agent-clean/browse?queryText=tag%3A'+encodeURIComponent(r.slug);
  const ds=r.dino_score;
  const dcol = ds==null?'#bbb':(ds<0.45?'#dc2626':(ds<0.6?'#d97706':'#0e7c66'));
  tr.innerHTML=`<td><a href="/gallery/${encodeURIComponent(r.slug)}" target="_blank" style="color:#0e7c66">${r.slug}</a></td>`+
   `<td>${(r.total_images||0).toLocaleString()}</td>`+
   `<td style="font-family:ui-monospace;font-weight:700;color:${dcol}">${ds==null?'—':ds}</td>`+
   `<td>${r.pushed}</td><td>${r.in_roboflow}</td>`+
   `<td>${r.agent_labeled}</td><td>${r.human_labeled}</td><td>${r.human_verified}</td>`+
   `<td class="cls">${(r.class_names||[]).join(', ')}</td>`+
   `<td><input class="n" id="n_${r.slug}" type="number" value="20" min="1"> `+
   `<button onclick="push('${r.slug}')">Push N</button> `+
   `<button class="exp" onclick="window.open('${rfurl}','_blank')">📡 Label</button> `+
   `<button class="del" onclick="del('${r.slug}')">🗑 Delete</button></td>`;
  tb.appendChild(tr);
 }
}
async function push(slug){
 const n=document.getElementById('n_'+slug).value||20;
 const r=await fetch('/api/labeling/push',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({slug,n:parseInt(n)})});
 const d=await r.json();toast(d.ok?('Pushing: '+slug+' '+n+' imgs (pid '+d.pid+')'):('Failed: '+(d.msg||'')));setTimeout(load,3000);
}
async function del(slug){
 if(!confirm('Delete '+slug+' images from Roboflow? (export labeled data back to the cluster first)'))return;
 const r=await fetch('/api/labeling/delete',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json'},body:JSON.stringify({slug})});
 const d=await r.json();toast(d.ok?('Deleting: '+slug+' (pid '+d.pid+')'):('Failed: '+(d.msg||'')));setTimeout(load,3000);
}
load();setInterval(load,15000);
</script></body></html>'''
    return HTMLResponse(html)


def _rf_class_labels(project: str, classes: dict) -> list:
    """v3.60.0: each Roboflow class of `project` with the cwd12 species it
    counts for and the name to show. The legacy projects keep their legacy
    class names (renaming them is a human decision), so a person sees the
    species first and the Roboflow label second."""
    out = []
    if not isinstance(classes, dict):
        return out
    for name, n in sorted(classes.items(), key=lambda kv: -(kv[1] or 0)):
        sp, sp_other = _rf_class_species(project, name)
        if sp and sp_other and sp_other != sp:
            disp = (f"{CWD12_COMMON.get(sp, sp)} on cwd12 photographs, "
                    f"{CWD12_COMMON.get(sp_other, sp_other)} on others "
                    f"(Roboflow label: {name})")
        elif sp and project in LEGACY_ROBOFLOW_PROJECTS:
            disp = f"{CWD12_COMMON.get(sp, sp)} (Roboflow label: {name})"
        else:
            disp = name
        out.append({"name": name, "count": n, "species": sp,
                    "species_other_photos": sp_other, "display": disp})
    return out


def _rf_class_species(project: str, name: str):
    """(species on cwd12 photographs, species on other photographs) of a
    Roboflow class.

    v3.60.0: in a legacy project a legacy-label class holds our uploader's
    cwd12 boxes (legacy reading) AND boxes on non-cwd12 photographs, which
    roboflow_sync._real_class_name and a person drawing there both name by
    their real reading ('Carpetweeds' = carpetweed). A class total cannot be
    split, so both readings are returned and the second is set only when it
    differs. A class that is not a legacy label ('Waterhemp') exists there
    only for non-cwd12 photographs and is read as a real name."""
    if project not in LEGACY_ROBOFLOW_PROJECTS:
        return species_of(name), None
    if name not in CWD12_LEGACY_LABELS:
        return species_of(name), None
    sp = uploaded_label_species(project, name)
    other = species_of(name)
    return sp, (other if other != sp else None)


def _cwd12_species_rows() -> list:
    """The twelve species in cwd12 id order, for pages that list them."""
    return [{"key": sp, "common": CWD12_COMMON.get(sp, sp),
             "binomial": CWD12_BINOMIAL.get(sp, ""), "legacy": species_to_legacy(sp)}
            for sp in CWD12_SPECIES]


@app.get("/api/roboflow_status")
def api_roboflow_status():
    """v3.0.60 — read-only Roboflow workspace audit for the /roboflow page.

    Reads the API key from /jet/home/byler/.roboflow_key (the active key,
    currently school workspace a-test-of-will). Enumerates every project
    in the workspace, queries each for class breakdown + image counts.
    Returns JSON for the /roboflow HTML to render. No third-party SDK
    needed — uses plain urllib.request.
    """
    import urllib.request
    try:
        with open(_ROBOFLOW_KEY_FILE) as f:
            key = f.read().strip()
    except Exception as e:
        return JSONResponse({"ok": False,
                              "error": f"key file not readable: {type(e).__name__}"},
                             status_code=500)
    workspace = os.environ.get("ROBOFLOW_WORKSPACE", "a-test-of-will")
    try:
        with urllib.request.urlopen(
            f"https://api.roboflow.com/{workspace}?api_key={key}",
            timeout=20) as r:
            ws_data = json.load(r)
    except Exception as e:
        return JSONResponse({"ok": False,
                              "workspace": workspace,
                              "error": f"workspace fetch failed: {type(e).__name__}: {e}"},
                             status_code=502)
    projs = (ws_data.get("workspace") or {}).get("projects", [])
    # v3.0.91: scope to OUR projects only (allow-list) — the workspace has many
    # unrelated projects (drone/hardhat/demo/…). Source of truth is the DB;
    # Roboflow is just a labeling surface, so we filter by an explicit allow-list
    # (NOT by Roboflow folders). See memory/feedback_roboflow_folder_scope.md.
    try:
        from .merge_roboflow_projects import our_projects as _our_rf
        allow = _our_rf()
    except Exception:
        allow = {"cwd12-multiclass-v1", "weed-crop-agent-dataset",
                 "weed-crop-agent-v2", "weed-crop-agent-v3"}
    # For each project, fetch detailed class breakdown.
    detail = []
    for p in projs:
        slug_full = p.get("id", "")
        slug = slug_full.split("/", 1)[1] if "/" in slug_full else slug_full
        if slug not in allow:
            continue  # not ours → never show / never query
        # Tag role
        role = "other"
        if slug.lower() in ("cwd12-weeds", "cwd12-multiclass-v1"):
            role = "cwd12_master"
        elif slug.lower().startswith("weed-crop-agent"):
            role = "agent"
        elif slug.lower().startswith("cwd12-"):
            role = "cwd12_species"
        try:
            with urllib.request.urlopen(
                f"https://api.roboflow.com/{workspace}/{slug}?api_key={key}",
                timeout=20) as r:
                d = json.load(r)
            pdata = d.get("project") or {}
            classes = pdata.get("classes") or {}
            # Roboflow data model: `images` = images that ARE annotated (in the
            # Dataset tab); `unannotated` = a SEPARATE backlog still waiting in the
            # Annotate queue. They are two distinct pools, so annotated = images,
            # pending = unannotated, total = images + unannotated. (The old page
            # did images - unannotated, which went NEGATIVE when the backlog was
            # larger than the labeled set.)
            annotated = int(pdata.get("images", 0) or 0)
            pending = int(pdata.get("unannotated", 0) or 0)
            total = annotated + pending
            detail.append({
                "slug": slug, "role": role,
                "type": pdata.get("type"),
                "images": annotated,          # kept for back-compat (= annotated)
                "unannotated": pending,
                "annotated": annotated,
                "pending": pending,
                "total": total,
                "annotated_pct": (round(100 * annotated / total) if total else 0),
                "n_classes": len(classes),
                "boxes_total": sum(classes.values()) if isinstance(classes, dict) else 0,
                "boxes_per_class": classes,
                "class_labels": _rf_class_labels(slug, classes),   # v3.60.0
                "versions": len(d.get("versions") or []),
                "url": f"https://app.roboflow.com/{workspace}/{slug}",
            })
        except Exception as e:
            detail.append({"slug": slug, "role": role,
                            "error": f"{type(e).__name__}: {e}"})
    # Sort: cwd12_master first, then cwd12_species, then other; within group by name
    role_rank = {"cwd12_master": 0, "agent": 1, "cwd12_species": 2, "other": 3}
    detail.sort(key=lambda d: (role_rank.get(d.get("role", "other"), 9),
                                d.get("slug", "")))
    # Workspace roll-up across OUR projects — directly answers the user's ask:
    # "how much of our data is precisely labeled".
    ok_projs = [p for p in detail if not p.get("error")]
    t_ann = sum(p.get("annotated", 0) for p in ok_projs)
    t_pend = sum(p.get("pending", 0) for p in ok_projs)
    t_tot = t_ann + t_pend
    totals = {
        "annotated": t_ann,
        "pending": t_pend,
        "total": t_tot,
        "annotated_pct": (round(100 * t_ann / t_tot) if t_tot else 0),
        "boxes_total": sum(p.get("boxes_total", 0) for p in ok_projs),
    }
    return JSONResponse({
        "ok": True,
        "workspace": workspace,
        "workspace_url": f"https://app.roboflow.com/{workspace}",
        "n_projects": len(detail),
        "totals": totals,
        "projects": detail,
        "cwd12_species": _cwd12_species_rows(),   # v3.60.0
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })


@app.get("/roboflow", response_class=HTMLResponse)
def roboflow_page():
    """v3.0.60 — user-facing Roboflow workspace status page.
    User wanted "the website to show how many classes our dataset currently
    has and how much of it is precisely labeled". This page surfaces:
      - workspace identity (link out to app.roboflow.com)
      - per-project: images, # classes, boxes per class, unannotated, versions
      - role chips (cwd12_master / cwd12_species / other) so non-ours are
        visually distinct.
    """
    body = """
<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Roboflow workspace status</title>
<style>
  body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;padding:18px;
       background:#f2f3f7;color:#1a1a1d}
  .nav{margin:0 0 14px;display:flex;gap:.9rem;flex-wrap:wrap}
  .nav a{color:#0e7c66;text-decoration:none;font-size:14px}
  .nav a.here{font-weight:700}
  header{background:#fff;padding:16px 22px;border-radius:10px;margin-bottom:16px;
         box-shadow:0 1px 3px rgba(0,0,0,.06)}
  header h1{margin:0 0 4px 0;font-size:20px}
  header .sub{color:#666;font-size:13px}
  header a{color:#06c;text-decoration:none}
  .summary{display:flex;gap:14px;flex-wrap:wrap;margin:14px 0}
  .card{background:#fff;border-radius:10px;padding:.7rem 1.1rem;box-shadow:0 1px 3px rgba(0,0,0,.06);min-width:120px}
  .card .k{font-size:12px;color:#64748b}
  .card .v{font-size:22px;font-weight:700;font-family:ui-monospace,monospace}
  .bar{height:8px;background:#e5e7eb;border-radius:6px;overflow:hidden;margin-top:6px}
  .bar>div{height:100%;background:#16a34a}
  .proj{background:#fff;border-radius:10px;padding:14px 18px;margin-bottom:14px;
        box-shadow:0 1px 3px rgba(0,0,0,.06)}
  .proj h2{margin:0 0 6px 0;font-size:17px}
  .role{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;
        margin-left:8px;vertical-align:middle;font-weight:600}
  .role.cwd12_master{background:#38a169;color:#fff}
  .role.cwd12_species{background:#dbeafe;color:#1e40af}
  .role.agent{background:#fef3c7;color:#92400e}
  .role.other{background:#f4f4f7;color:#666}
  .stats{display:flex;gap:18px;margin:8px 0;font-size:13px;color:#444;flex-wrap:wrap}
  .stats .v{font-weight:600;color:#000}
  .pbar{height:6px;background:#e5e7eb;border-radius:5px;overflow:hidden;margin:6px 0 2px;max-width:420px}
  .pbar>div{height:100%;background:#16a34a}
  table.cls{font-size:12px;border-collapse:collapse;margin-top:8px;min-width:280px}
  table.cls th,table.cls td{padding:3px 10px 3px 0;text-align:left}
  table.cls th{color:#888;font-weight:500}
  table.cls td.n{text-align:right;font-family:ui-monospace,monospace}
  .err{color:#c00;font-size:12px;font-family:ui-monospace,monospace}
  button{padding:6px 14px;border:1px solid #ddd;background:#fff;border-radius:6px;
         cursor:pointer;font-size:13px}
  @media(max-width:640px){body{padding:12px}}
</style></head><body>
<div style="margin-bottom:10px"><a href="/agent/weed" style="display:inline-block;text-decoration:none;background:#eef2ff;color:#2563eb;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px">&larr; Mission Control</a></div>
<div class="nav"><a href="/agent/weed">🛰️ Mission Control</a><a href="/classes">📋 Browse Data</a><a href="/slugs">📦 Datasets</a><a href="/labeling">🎯 Labeling Console</a><a href="/annotate">🏷️ Guide</a><a href="/roboflow" class="here">📊 Roboflow</a></div>
<header>
  <h1>📊 Roboflow workspace status</h1>
  <div class="sub" id="ws-sub">loading…</div>
  <div style="margin-top:8px">
    <button onclick="loadStatus()">♻️ Refresh</button>
    <span id="updated" style="font-size:12px;color:#94a3b8;margin-left:8px"></span>
  </div>
</header>
<div class="summary" id="summary"></div>
<div id="projects">loading projects…</div>
<script>
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
async function loadStatus(){
  const el = document.getElementById('projects');
  const sum = document.getElementById('summary');
  el.innerHTML = '<div style="padding:12px;color:#888">querying Roboflow…</div>';
  sum.innerHTML = '';
  let d;
  try{
    const r = await fetch('/api/roboflow_status',{credentials:'include'});
    if(!r.ok){el.innerHTML='<div class="err">HTTP '+r.status+'</div>';return;}
    d = await r.json();
  }catch(e){
    el.innerHTML = '<div class="err">fetch failed: '+esc(e)+'</div>'; return;
  }
  if(!d.ok){
    el.innerHTML = '<div class="err">'+esc(d.error||'unknown error')+'</div>'; return;
  }
  document.getElementById('ws-sub').innerHTML =
    'workspace: <a href="'+esc(d.workspace_url)+'" target="_blank">'+esc(d.workspace)+'</a> · '+
    d.n_projects+' project(s) · Roboflow is our central labeling library';
  if(d.generated_at) document.getElementById('updated').textContent =
    'updated '+esc(d.generated_at.replace('T',' '));
  // Workspace roll-up — "how much of our data is precisely labeled".
  const t = d.totals || {};
  sum.innerHTML =
    `<div class="card"><div class="k">Annotated images</div><div class="v" style="color:#16a34a">${(t.annotated||0).toLocaleString()}</div></div>`+
    `<div class="card"><div class="k">Pending in queue</div><div class="v" style="color:#d97706">${(t.pending||0).toLocaleString()}</div></div>`+
    `<div class="card"><div class="k">Total uploaded</div><div class="v">${(t.total||0).toLocaleString()}</div></div>`+
    `<div class="card"><div class="k">Bounding boxes</div><div class="v">${(t.boxes_total||0).toLocaleString()}</div></div>`+
    `<div class="card" style="min-width:200px"><div class="k">Labeled ${t.annotated_pct||0}%</div>`+
      `<div class="v" style="font-size:16px">${(t.annotated||0).toLocaleString()} / ${(t.total||0).toLocaleString()}</div>`+
      `<div class="bar"><div style="width:${Math.max(0,Math.min(100,t.annotated_pct||0))}%"></div></div></div>`;
  const html = (d.projects||[]).map(p=>{
    if(p.error){
      return '<div class="proj"><h2>'+esc(p.slug)+'<span class="role '+esc(p.role)+'">'+esc(p.role)+'</span></h2>'+
             '<div class="err">'+esc(p.error)+'</div></div>';
    }
    const ann = p.annotated||0, tot = p.total||0, pend = p.pending||0;
    const pct = Math.max(0,Math.min(100,p.annotated_pct||0));
    // v3.60.0: class_labels names a legacy project's classes by species first
    const cls = p.boxes_per_class || {};
    const lbls = p.class_labels || Object.entries(cls).sort((a,b)=>b[1]-a[1])
      .map(([k,v])=>({name:k, count:v, display:k}));
    const clsRows = lbls
      .map(c=>`<tr><td>${esc(c.display||c.name)}</td><td class="n">${c.count}</td></tr>`).join('');
    return `<div class="proj">
      <h2><a href="${esc(p.url)}" target="_blank">${esc(p.slug)}</a>
          <span class="role ${esc(p.role)}">${esc(p.role)}</span></h2>
      <div class="stats">
        <span>🏷️ annotated <span class="v">${ann.toLocaleString()}</span> / ${tot.toLocaleString()} (${pct}%)</span>
        <span>⏳ pending <span class="v">${pend.toLocaleString()}</span></span>
        <span>📐 classes <span class="v">${p.n_classes}</span></span>
        <span>📦 boxes <span class="v">${(p.boxes_total||0).toLocaleString()}</span></span>
        <span>🗂️ versions <span class="v">${p.versions}</span></span>
        <span>type <span class="v">${esc(p.type||'?')}</span></span>
      </div>
      <div class="pbar"><div style="width:${pct}%"></div></div>
      ${clsRows ? '<table class="cls"><thead><tr><th>class</th><th>boxes</th></tr></thead><tbody>'+clsRows+'</tbody></table>' : '<div style="color:#888;font-size:12px">no classes yet</div>'}
    </div>`;
  }).join('');
  el.innerHTML = html || '<div style="color:#888">no projects</div>';
}
loadStatus();
</script>
</body></html>
"""
    return HTMLResponse(body)


@app.get("/morning_report", response_class=HTMLResponse)
def morning_report():
    """Removed v3.0.93 — redundant with the hub (Recent agent runs panel + stat
    cards already cover it). Redirect home instead of a near-empty duplicate.
    A real 'delta since last visit' digest can return later if needed."""
    return RedirectResponse(url="/")
    # --- legacy overnight-summary body below is now unreachable ---
    history = []
    if _ACTIONS_LOG.is_file():
        try:
            for line in _ACTIONS_LOG.read_text().splitlines():
                try: history.append(_json.loads(line))
                except Exception: pass
        except Exception: pass

    # Registry stats now
    n_slugs = n_dl = n_cn = total_imgs = 0
    new_today_slugs = []
    try:
        with open(REGISTRY_PATH) as f:
            reg = _json.load(f)
        ds = reg.get("datasets", {})
        n_slugs = len(ds)
        n_dl = sum(1 for v in ds.values() if v.get("status") == "downloaded")
        n_cn = sum(1 for v in ds.values() if (v.get("class_names") or []))
        total_imgs = sum(v.get("local_images", 0) for v in ds.values())
        # Slugs downloaded in last 24h
        from datetime import datetime as _dt
        now = time.time()
        for slug, info in ds.items():
            d_at = info.get("downloaded_at")
            if not d_at: continue
            try:
                t = _dt.fromisoformat(d_at.replace("Z", "+00:00")).timestamp()
                if (now - t) < 24 * 3600:
                    new_today_slugs.append({
                        "slug": slug, "downloaded_at": d_at[:19],
                        "local_images": info.get("local_images", 0),
                        "class_names": (info.get("class_names") or [])[:5],
                    })
            except Exception:
                pass
        new_today_slugs.sort(key=lambda s: s["downloaded_at"], reverse=True)
    except Exception:
        pass

    # Topic overrides
    n_ov = len(_load_topic_overrides())

    # Recent agent jobs
    pat_dir = REPO / "results" / "framework"
    agent_jobs = []
    for pat in ("v3_0_43_dl_known", "v3_0_43_brain_harvest", "v3_0_43_topic_backfill"):
        for f in pat_dir.glob(f"{pat}_*.out"):
            import re as _re
            m = _re.search(r"_(\d+)\.out$", f.name)
            if not m: continue
            try:
                mt = f.stat().st_mtime
                # Read last line for status
                content = f.read_text(errors="replace")
                last_lines = [l for l in content.splitlines() if l.strip()][-3:]
            except Exception:
                continue
            agent_jobs.append({
                "name": pat.replace("v3_0_43_", "").replace("_", "-"),
                "jobid": m.group(1),
                "mtime": mt,
                "mtime_h": time.strftime("%m-%d %H:%M", time.localtime(mt)),
                "tail": last_lines,
            })
    agent_jobs.sort(key=lambda j: j["mtime"], reverse=True)
    agent_jobs = agent_jobs[:10]

    # Build HTML
    hist_html = ""
    for ev in list(reversed(history))[:30]:
        msg = (ev.get("result") or {}).get("msg", "")
        hist_html += (f'<div class="hist-row"><span class="ts">{ev.get("ts_h","")}</span>'
                       f'<span class="act">{ev.get("action","")}</span>'
                       f'<span class="m">{str(msg)[:120]}</span></div>')
    if not hist_html:
        hist_html = "<div style='color:#888'>no actions logged yet</div>"

    new_slugs_html = ""
    for s in new_today_slugs[:20]:
        cn = ", ".join(s["class_names"][:3]) or "<em>empty</em>"
        new_slugs_html += (f'<div class="slug-row">'
                            f'<span class="slug-name">{s["slug"]}</span>'
                            f'<span class="slug-imgs">{s["local_images"]} imgs</span>'
                            f'<span class="slug-cls">{cn}</span>'
                            f'<span class="slug-ts">{s["downloaded_at"]}</span>'
                            f'</div>')
    if not new_slugs_html:
        new_slugs_html = "<div style='color:#888'>no new slugs in last 24h</div>"

    jobs_html = ""
    for j in agent_jobs:
        tail = "<br>".join(t[:100].replace("<","&lt;") for t in j["tail"])
        jobs_html += (f'<div class="job-row">'
                       f'<span class="job-name">{j["name"]}</span>'
                       f'<span class="job-id">{j["jobid"]}</span>'
                       f'<span class="job-ts">{j["mtime_h"]}</span>'
                       f'<div class="job-tail">{tail}</div>'
                       f'</div>')
    if not jobs_html:
        jobs_html = "<div style='color:#888'>no agent jobs found</div>"

    return HTMLResponse(f'''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>☀️ Morning Report</title>
<style>
  body {{ font-family: -apple-system, "PingFang SC", sans-serif;
         max-width: 1100px; margin: 30px auto; padding: 1rem;
         background: #f2f3f7; color: #1a1a1d; }}
  h1 {{ font-size: 24px; margin: 0 0 8px 0; }}
  .sub {{ color: #666; font-size: 14px; margin-bottom: 20px; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
            gap: 10px; margin-bottom: 20px; }}
  .stat {{ background: #fff; padding: 12px 14px; border-radius: 8px;
          box-shadow: 0 1px 3px rgba(0,0,0,0.06); text-align: center; }}
  .stat .v {{ font-size: 22px; font-weight: 600; color: #06c; }}
  .stat .l {{ font-size: 11px; color: #666; }}
  .section {{ background: #fff; padding: 14px 18px; border-radius: 8px;
             box-shadow: 0 1px 3px rgba(0,0,0,0.06); margin-bottom: 16px; }}
  .section h3 {{ margin: 0 0 12px 0; font-size: 14px; color: #555;
                text-transform: uppercase; letter-spacing: 0.5px; }}
  .hist-row, .slug-row, .job-row {{ display: grid; gap: 8px; padding: 6px 0;
                                     border-bottom: 1px solid #f0f0f0; font-size: 12px; }}
  .hist-row {{ grid-template-columns: 160px 160px 1fr; }}
  .slug-row {{ grid-template-columns: 1fr 80px 1fr 140px; }}
  .job-row {{ grid-template-columns: 140px 90px 90px; align-items: start;
              padding: 8px 0; }}
  .job-tail {{ grid-column: 1 / -1; font-family: ui-monospace, monospace;
               font-size: 10px; color: #555; background: #fafafa;
               padding: 5px 8px; border-radius: 4px; margin-top: 4px; }}
  .ts, .slug-ts {{ font-family: ui-monospace, monospace; color: #888; font-size: 11px; }}
  .act, .slug-name, .job-name {{ font-weight: 600; color: #06c; font-family: ui-monospace, monospace; }}
  .slug-imgs, .job-id {{ text-align: right; font-family: ui-monospace, monospace; color: #555; }}
  .slug-cls {{ color: #666; word-break: break-all; }}
  .nav {{ margin-bottom: 20px; font-size: 13px; }}
  .nav a {{ color: #06c; margin-right: 12px; }}
</style>
</head><body>
<h1>☀️ Morning Report</h1>
<div class="sub">Snapshot of cluster state and overnight progress.</div>
<div class="nav">
  <a href="/">🏠 hub</a>
  <a href="/control">🎛️ control</a>
  <a href="/classes">📋 classes</a>
  <a href="/slugs">📦 slugs</a>
</div>

<div class="stats">
  <div class="stat"><div class="v">{n_slugs}</div><div class="l">total slugs</div></div>
  <div class="stat"><div class="v">{n_dl}</div><div class="l">downloaded</div></div>
  <div class="stat"><div class="v">{n_cn}</div><div class="l">with class_names</div></div>
  <div class="stat"><div class="v">{total_imgs:,}</div><div class="l">total imgs</div></div>
  <div class="stat"><div class="v">{n_ov}</div><div class="l">topic overrides</div></div>
  <div class="stat"><div class="v">{len(new_today_slugs)}</div><div class="l">new today (24h)</div></div>
</div>

<div class="section">
  <h3>🆕 new slugs (last 24h)</h3>
  {new_slugs_html}
</div>

<div class="section">
  <h3>📚 action history (cluster_actions.jsonl)</h3>
  {hist_html}
</div>

<div class="section">
  <h3>🤖 recent agent jobs (last 3 lines of each)</h3>
  {jobs_html}
</div>

<div class="sub">
  Auto-refresh: <a href="/morning_report">🔄 reload</a> ·
  raw JSON: <a href="/api/action_history">history</a> /
  <a href="/api/cluster_status">cluster</a>
</div>
</body></html>''')


@app.get("/control", response_class=HTMLResponse)
def control_page():
    """Operator-facing control panel. Lives at /control. Polls /api/cluster_status
    every 5 s; action buttons POST /api/cluster_action/{name}."""
    return HTMLResponse('''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>🎛️ Cluster Control Panel</title>
<style>
  body { font-family: -apple-system, "PingFang SC", sans-serif;
         max-width: 1200px; margin: 20px auto; padding: 1rem; color: #1a1a1d;
         background: #f2f3f7; }
  h1 { margin: 0 0 6px 0; font-size: 22px; }
  .sub { color: #666; margin-bottom: 22px; font-size: 14px; }
  .nav { font-size: 13px; margin-bottom: 12px; }
  .nav a { color: #06c; margin-right: 12px; }
  .grid-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
                gap: 10px; margin-bottom: 16px; }
  .stat { background: #fff; padding: 12px 14px; border-radius: 8px;
          box-shadow: 0 1px 3px rgba(0,0,0,0.06); }
  .stat .v { font-size: 22px; font-weight: 600; color: #06c; }
  .stat .v.warn { color: #c70; }
  .stat .v.bad { color: #c00; }
  .stat .v.ok { color: #2a7; }
  .stat .l { font-size: 12px; color: #666; }
  .section { background: #fff; padding: 12px 18px; border-radius: 8px;
             box-shadow: 0 1px 3px rgba(0,0,0,0.06); margin-bottom: 14px; }
  .section h3 { font-size: 14px; margin: 0 0 10px 0; color: #555;
                text-transform: uppercase; letter-spacing: 0.5px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 6px 10px; text-align: left; border-bottom: 1px solid #f0f0f0; }
  th { color: #666; font-weight: 600; font-size: 11px; }
  td.mono { font-family: ui-monospace, monospace; font-size: 12px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 3px;
           font-size: 11px; font-weight: 600; }
  .badge.R { background: #d1fae5; color: #065f46; }
  .badge.PD { background: #fef3c7; color: #92400e; }
  .badge.CD, .badge.F { background: #fee2e2; color: #991b1b; }
  .actions { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
             gap: 10px; }
  .act-btn { background: #fff; padding: 12px 14px; border-radius: 8px;
             border: 1px solid #ddd; cursor: pointer; font-size: 13px;
             text-align: left; transition: all 0.1s; }
  .act-btn:hover { border-color: #06c; background: #f0f8ff; }
  .act-btn .l { font-weight: 600; color: #06c; margin-bottom: 4px; }
  .act-btn .d { font-size: 11px; color: #666; }
  .act-btn.danger:hover { border-color: #c00; background: #fff5f5; }
  .act-btn.danger .l { color: #c00; }
  .log-out { font-family: ui-monospace, monospace; font-size: 11px;
             background: #1a1a1d; color: #d4d4d4; padding: 10px;
             border-radius: 5px; max-height: 200px; overflow-y: auto;
             white-space: pre-wrap; }
  .refresh-info { font-size: 11px; color: #999; margin-top: 6px; }
  .log-btn { background: #06c; color: #fff; border: none;
             padding: 3px 9px; border-radius: 3px; font-size: 11px;
             cursor: pointer; }
  .log-btn:hover { background: #048; }
  .kill-btn { background: #c00; color: #fff; border: none;
              padding: 3px 9px; border-radius: 3px; font-size: 11px;
              cursor: pointer; margin-left: 4px; }
  .kill-btn:hover { background: #900; }
  .history-item { display: grid; grid-template-columns: 140px 160px 1fr;
                   gap: 8px; padding: 5px 0; border-bottom: 1px solid #f0f0f0;
                   font-size: 12px; }
  .history-item:last-child { border-bottom: none; }
  .history-item .ts { font-family: ui-monospace, monospace; color: #888; }
  .history-item .act { font-weight: 600; color: #06c; }
  .history-item .msg { color: #555; word-break: break-all; }
  .modal-bg { position: fixed; inset: 0; background: rgba(0,0,0,0.55);
              display: none; align-items: center; justify-content: center;
              z-index: 100; }
  .modal-bg.show { display: flex; }
  .modal-box { background: #1a1a1d; color: #d4d4d4;
               width: min(95vw, 1100px); height: min(85vh, 700px);
               border-radius: 8px; display: flex; flex-direction: column;
               box-shadow: 0 8px 32px rgba(0,0,0,0.5); }
  .modal-head { padding: 10px 16px; background: #2a2a2d;
                border-radius: 8px 8px 0 0; color: #fff;
                font-family: ui-monospace, monospace; font-size: 12px;
                display: flex; align-items: center; gap: 10px; }
  .modal-head .title { flex: 1; }
  .modal-head .close-btn { background: #c00; color: #fff; border: none;
                            padding: 4px 12px; border-radius: 3px;
                            cursor: pointer; font-size: 12px; }
  .modal-head .auto-poll { color: #4f4; font-size: 11px; }
  .modal-body { flex: 1; overflow-y: auto; padding: 10px 16px;
                font-family: ui-monospace, monospace; font-size: 11px;
                white-space: pre-wrap; word-break: break-all;
                background: #1a1a1d; color: #d4d4d4; }
  .recent-jobs { display: grid;
                 grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
                 gap: 6px; }
  .recent-job { background: #fafafa; padding: 7px 10px; border-radius: 5px;
                font-size: 12px; cursor: pointer; transition: all 0.1s;
                border-left: 3px solid #06c; }
  .recent-job:hover { background: #e8f1ff; }
  .recent-job .n { font-family: ui-monospace, monospace; color: #06c; }
  .recent-job .t { color: #888; font-size: 10px; }
</style>
</head><body>
<h1>🎛️ Cluster Control Panel</h1>
<div class="sub">Live monitoring + one-click actions</div>
<div class="nav">
  <a href="/">🏠 hub</a>
  <a href="/classes">📋 classes</a>
  <a href="/slugs">📦 slugs</a>
  <a href="/roboflow">📊 roboflow</a>
  <a href="/api/cluster_status">📥 JSON</a>
</div>

<div class="grid-stats" id="stats"></div>

<div class="section" id="agent-section">
  <h3>🤖 Current agent activity (latest dl_known / brain_harvest / topic_backfill)</h3>
  <div id="agent-progress">
    <span style="color:#999">loading…</span>
  </div>
</div>

<div class="section">
  <h3>🔘 Actions — click to trigger (backend sbatch / cache clear)</h3>
  <div class="actions" id="actions"></div>
  <div class="refresh-info" id="last-action"></div>
</div>

<div class="section">
  <h3>📋 SLURM queue (squeue)</h3>
  <table id="jobs-table">
    <thead><tr><th>jobid</th><th>name</th><th>state</th><th>time</th><th>cpus</th><th>mem</th><th>reason</th><th>log</th></tr></thead>
    <tbody><tr><td colspan="8" style="color:#999;text-align:center">loading…</td></tr></tbody>
  </table>
  <div class="refresh-info" id="last-refresh"></div>
</div>

<div class="section">
  <h3>📁 recent .out files (clickable — view log)</h3>
  <div class="recent-jobs" id="recent-jobs"><div style="color:#999">loading…</div></div>
</div>

<div class="section">
  <h3>📚 action history (overnight + ongoing)</h3>
  <div id="action-history"><div style="color:#999">loading…</div></div>
</div>

<div class="section">
  <h3>📜 latest action output</h3>
  <pre class="log-out" id="action-log">(no action yet)</pre>
</div>

<!-- Log viewer modal -->
<div class="modal-bg" id="log-modal">
  <div class="modal-box">
    <div class="modal-head">
      <div class="title" id="log-modal-title">job log</div>
      <span class="auto-poll" id="log-modal-status">●</span>
      <button class="close-btn" onclick="closeLog()">✗ close (esc)</button>
    </div>
    <div class="modal-body" id="log-modal-body">loading…</div>
  </div>
</div>

<script>
async function poll() {
  try {
    const r = await fetch('/api/cluster_status');
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const d = await r.json();
    renderStats(d);
    renderJobs(d.jobs || []);
    document.getElementById('last-refresh').textContent =
      'last poll: ' + new Date().toLocaleTimeString();
  } catch (e) {
    document.getElementById('last-refresh').textContent =
      'poll error: ' + e.message;
  }
}

async function pollAgentProgress() {
  try {
    const r = await fetch('/api/agent_progress');
    const d = await r.json();
    const el = document.getElementById('agent-progress');
    if (d.no_agent_jobs) {
      el.innerHTML = '<span style="color:#888">no agent jobs yet — click 🤖 brain_harvest or 📥 download_known_slugs</span>';
      return;
    }
    const stateBadge = `<span class="badge ${d.state}">${d.state}</span>`;
    let progressHtml = '';
    if (d.progress) {
      const p = d.progress;
      const pct = Math.round(p.current * 100 / p.total);
      progressHtml = `
        <div style="margin:8px 0">
          <div style="font-weight:600">🌱 currently: ${p.current_item}</div>
          <div style="margin:6px 0">step ${p.current} / ${p.total}
            (${pct}%)</div>
          <div style="height:6px; background:#eee; border-radius:3px; overflow:hidden">
            <div style="height:100%; background:#06c; width:${pct}%"></div>
          </div>
        </div>`;
    }
    const tailHtml = (d.log_tail||[]).slice(-5).map(l =>
      '<div>' + l.replace(/[<>]/g, c => ({'<':'&lt;','>':'&gt;'}[c])) + '</div>'
    ).join('');
    el.innerHTML = `
      <div style="display:flex; gap:14px; align-items:center; font-size:13px">
        <span><strong>${d.job_name}</strong></span>
        <span class="mono">${d.jobid}</span>
        ${stateBadge}
        <span style="color:#888">log: ${(d.log_size/1024).toFixed(1)}KB</span>
        <button class="log-btn" onclick="openLog('${d.jobid}','${d.job_name}')">📜 full log</button>
      </div>
      ${progressHtml}
      <pre style="background:#1a1a1d; color:#d4d4d4; padding:8px 10px;
                  border-radius:5px; font-size:11px; margin:6px 0 0 0;
                  white-space:pre-wrap; max-height:120px; overflow-y:auto">
${tailHtml}
      </pre>`;
  } catch (e) {
    document.getElementById('agent-progress').innerHTML =
      '<span style="color:#c00">agent_progress fetch err: ' + e + '</span>';
  }
}

async function pollDiskUsage() {
  // Lightweight; piggyback on stats render
  try {
    const r = await fetch('/api/disk_usage');
    const d = await r.json();
    return d;
  } catch (e) {
    return null;
  }
}

let _diskUsage = null;
async function refreshDiskUsage() {
  _diskUsage = await pollDiskUsage();
}

function renderStats(d) {
  const reg = d.registry || {};
  const ex = d.exemplars || {};
  const sv = d.slug_verdicts || {counts:{}};
  const ol = d.ollama || {};
  const jobs = d.jobs || [];
  const nR = jobs.filter(j => j.state === 'RUNNING').length;
  const nPD = jobs.filter(j => j.state === 'PENDING').length;
  const du = _diskUsage || {};
  const stats = [
    { l: 'tunnel URL',  v: d.tunnel_url ? '✓ live' : '? no tunnel',
      cls: d.tunnel_url ? 'ok' : 'bad' },
    { l: 'this dashboard job', v: d.my_slurm_job_id || '?',
      cls: d.my_slurm_job_id ? 'ok' : 'bad' },
    { l: 'jobs running',  v: nR, cls: nR > 0 ? 'ok' : '' },
    { l: 'jobs pending',  v: nPD, cls: nPD > 0 ? 'warn' : '' },
    { l: 'ollama',  v: ol.running ? '✓' : '✗',
      cls: ol.running ? 'ok' : 'bad',
      sub: ol.running ? (ol.models||[]).join(',').slice(0,40) : (ol.error||'') },
    { l: 'registry slugs', v: reg.n_slugs || '?',
      sub: 'with class_names: ' + (reg.n_with_classnames||0) },
    { l: 'total images',  v: (reg.total_imgs||0).toLocaleString() },
    { l: 'topic overrides', v: d.n_topic_overrides || 0,
      sub: 'Brain + human classified' },
    { l: '✓ exemplars (all classes)',  v: ex.n_keep || 0,
      cls: (ex.n_keep||0) > 0 ? 'ok' : '' },
    { l: '✗ bad (all classes)',  v: ex.n_bad || 0,
      cls: (ex.n_bad||0) > 0 ? 'bad' : '' },
    { l: '✓ keep slugs', v: sv.counts.keep || 0 },
    { l: '✗ junk slugs', v: sv.counts.junk || 0,
      cls: (sv.counts.junk||0) > 0 ? 'bad' : '' },
    { l: '/ocean used',  v: du.used || '?',
      sub: 'avail: ' + (du.avail||'?') + ' (' + (du.use_pct||'?') + ')' },
  ];
  const html = stats.map(s =>
    `<div class="stat"><div class="v ${s.cls||''}">${s.v}</div>
     <div class="l">${s.l}</div>
     ${s.sub ? `<div class="l" style="font-size:10px;color:#aaa;margin-top:3px">${s.sub}</div>` : ''}
     </div>`
  ).join('');
  document.getElementById('stats').innerHTML = html;
}

function renderJobs(jobs) {
  const tbody = document.querySelector('#jobs-table tbody');
  if (!jobs.length) {
    tbody.innerHTML = '<tr><td colspan="8" style="color:#999">no jobs</td></tr>';
    return;
  }
  // Whitelist of cancellable job-name prefixes
  const cancellable = ['dl_known','brain_hrv','topic_bf','smoke','lora_'];
  tbody.innerHTML = jobs.map(j => {
    const canKill = cancellable.some(p => (j.name||'').startsWith(p));
    return `<tr>
      <td class="mono">${j.jobid}</td>
      <td class="mono">${j.name}</td>
      <td><span class="badge ${j.state}">${j.state}</span></td>
      <td class="mono">${j.time}</td>
      <td class="mono">${j.cpus||'?'}</td>
      <td class="mono">${j.mem||'?'}</td>
      <td class="mono" style="color:#888">${j.reason}</td>
      <td><button class="log-btn" onclick="openLog('${j.jobid}','${j.name}')">📜 log</button>
        ${canKill ? `<button class="kill-btn" onclick="cancelJob('${j.jobid}','${j.name}')">✗ kill</button>` : ''}
      </td>
    </tr>`;
  }).join('');
}

async function cancelJob(jobid, name) {
  if (!confirm(`Cancel job ${jobid} (${name})? It will lose all progress.`)) return;
  try {
    const r = await fetch('/api/cancel_job/' + jobid, {method:'POST'});
    const data = await r.json();
    alert(JSON.stringify(data, null, 2));
    poll();
  } catch (e) {
    alert('cancel failed: ' + e.message);
  }
}

async function loadActionHistory() {
  try {
    const r = await fetch('/api/action_history?n=30');
    const d = await r.json();
    const events = (d.history || []).reverse(); // newest first
    if (!events.length) {
      document.getElementById('action-history').innerHTML =
        '<div style="color:#999">no actions yet</div>';
      return;
    }
    const stColor = {succeeded:'#16a34a', running:'#2563eb', failed:'#dc2626',
                     launched:'#d97706', unknown:'#9ca3af'};
    const stIcon = {succeeded:'✅', running:'⏳', failed:'❌',
                    launched:'🚀', unknown:'❔'};
    document.getElementById('action-history').innerHTML = events.map(e => {
      const msg = (e.result && (e.result.msg || JSON.stringify(e.result))) || '';
      const t = e.ts_h ? e.ts_h.replace('UTC','') : '?';
      const st = e.status || 'unknown';
      const badge = `<span class="hstatus" title="real outcome (sacct/log), not just launched-ok" `
        + `style="color:${stColor[st]||'#9ca3af'};font-weight:600;min-width:90px;display:inline-block">`
        + `${stIcon[st]||'❔'} ${st}</span>`;
      return `<div class="history-item">
        <span class="ts">${t}</span>
        ${badge}
        <span class="act">${e.action}</span>
        <span class="msg">${msg.toString().replace(/[<>]/g, c => ({'<':'&lt;','>':'&gt;'}[c]))}</span>
      </div>`;
    }).join('');
  } catch (e) {
    document.getElementById('action-history').innerHTML =
      '<div style="color:#c00">history fetch err: ' + e + '</div>';
  }
}

async function loadRecentJobs() {
  try {
    const r = await fetch('/api/recent_jobs?n=15');
    const d = await r.json();
    const jobs = d.jobs || [];
    if (!jobs.length) {
      document.getElementById('recent-jobs').innerHTML =
        '<div style="color:#999">no recent jobs</div>';
      return;
    }
    const html = jobs.map(j =>
      `<div class="recent-job" onclick="openLog('${j.jobid}','${j.name}')">
         <div class="n">${j.jobid} · ${j.name}</div>
         <div class="t">${j.mtime_h} · ${(j.size/1024).toFixed(1)}KB</div>
       </div>`
    ).join('');
    document.getElementById('recent-jobs').innerHTML = html;
  } catch (e) {
    document.getElementById('recent-jobs').innerHTML =
      '<div style="color:#c00">recent jobs load fail: ' + e + '</div>';
  }
}

// ============ Log viewer modal ============
let _logPollTimer = null;
let _logCurrentJob = null;

async function openLog(jobid, name) {
  _logCurrentJob = {jobid, name};
  document.getElementById('log-modal-title').textContent = `${jobid} · ${name||'?'}`;
  document.getElementById('log-modal-body').textContent = 'loading…';
  document.getElementById('log-modal').classList.add('show');
  await refreshLog();
  if (_logPollTimer) clearInterval(_logPollTimer);
  _logPollTimer = setInterval(refreshLog, 3000);
}

async function refreshLog() {
  if (!_logCurrentJob) return;
  const {jobid} = _logCurrentJob;
  const status = document.getElementById('log-modal-status');
  const body = document.getElementById('log-modal-body');
  status.style.color = '#ff4';
  status.textContent = '⟳ fetching…';
  try {
    const r = await fetch(`/api/job_log/${jobid}?tail=500`);
    if (!r.ok) {
      const err = await r.json().catch(()=>({msg:r.statusText}));
      body.textContent = `HTTP ${r.status}: ${err.msg || err.detail || ''}`;
      status.style.color = '#f44';
      status.textContent = '✗ error';
      return;
    }
    const d = await r.json();
    // Set scroll to bottom after content updates (tail-follow)
    const wasNearBottom = (body.scrollTop + body.clientHeight + 50)
                          >= body.scrollHeight;
    const header = `# file: ${d.file}\n# size: ${(d.file_size_bytes/1024).toFixed(1)}KB  `
                   + `lines: ${d.lines_returned}/${d.tail_requested}  `
                   + `mtime: ${new Date(d.mtime*1000).toLocaleTimeString()}\n`
                   + `# (auto-refresh 3s — close to stop)\n${'─'.repeat(80)}\n`;
    body.textContent = header + d.content;
    if (wasNearBottom) body.scrollTop = body.scrollHeight;
    status.style.color = '#4f4';
    status.textContent = `● live · ${new Date().toLocaleTimeString()}`;
  } catch (e) {
    body.textContent = 'fetch error: ' + e;
    status.style.color = '#f44';
    status.textContent = '✗ error';
  }
}

function closeLog() {
  document.getElementById('log-modal').classList.remove('show');
  if (_logPollTimer) {
    clearInterval(_logPollTimer);
    _logPollTimer = null;
  }
  _logCurrentJob = null;
}

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') closeLog();
});

// Close modal when clicking outside the box
document.getElementById('log-modal').addEventListener('click', e => {
  if (e.target.id === 'log-modal') closeLog();
});

async function loadActions() {
  try {
    const r = await fetch('/api/cluster_actions');
    const acts = await r.json();
    const html = Object.entries(acts).map(([k, v]) => {
      const danger = k.includes('restart') ? ' danger' : '';
      return `<div class="act-btn${danger}" onclick="trigger('${k}')">
                <div class="l">${k}</div>
                <div class="d">${v.label}</div>
              </div>`;
    }).join('');
    document.getElementById('actions').innerHTML = html;
  } catch (e) {
    document.getElementById('actions').innerHTML =
      '<div style="color:#c00">failed to load actions: ' + e + '</div>';
  }
}

async function trigger(action) {
  if (action === 'restart_dashboard') {
    if (!confirm('Restart dashboard? This page will reconnect in ~90s (refresh github.io for the new URL)')) return;
  }
  const log = document.getElementById('action-log');
  const li = document.getElementById('last-action');
  log.textContent = `→ triggering ${action}…`;
  try {
    const r = await fetch('/api/cluster_action/' + action, {method:'POST'});
    const data = await r.json();
    log.textContent = JSON.stringify(data, null, 2);
    li.textContent = `last action: ${action} @ ${new Date().toLocaleTimeString()}`;
    if (action !== 'restart_dashboard') poll();
  } catch (e) {
    log.textContent = 'error: ' + e.message;
  }
}

loadActions();
loadRecentJobs();
loadActionHistory();
refreshDiskUsage();
pollAgentProgress();
poll();
setInterval(poll, 5000);
setInterval(loadRecentJobs, 30000);
setInterval(loadActionHistory, 15000);
setInterval(refreshDiskUsage, 60000);
setInterval(pollAgentProgress, 8000);
</script>
</body></html>''')


@app.get("/slugs", response_class=HTMLResponse)
def slugs_landing(domain: str = "weed"):
    """Slug-level cleanup: ✓ keep / ✗ junk / 🤔 unsure on whole slugs.
    Faster than per-image audit when a slug is obviously garbage (plant
    disease imported by accident, etc.). v3.0.109: ?domain= scopes to one agent."""
    if not re.match(r"^[a-z0-9_]{1,40}$", domain or ""):
        domain = "weed"
    # v3.0.83 Phase 5: read via Mongo; db.get_registry falls back to
    # dataset_registry.json automatically when Mongo is down.
    from . import db as _db
    reg = _db.get_registry(domain=domain)
    datasets = reg.get("datasets", {})
    if not datasets and not REGISTRY_PATH.exists():
        return HTMLResponse("<h1>no registry</h1>", status_code=404)
    verdicts = _slug_verdict_state()

    # Build rows. Sort: junk last, then unsure, then keep, then unverified.
    rows = []
    for slug, info in datasets.items():
        cn = info.get("class_names") or []
        lp = info.get("local_path") or ""
        st = info.get("status", "?")
        n_imgs = info.get("local_images") or info.get("images") or 0
        used = info.get("used_for_training", False)
        verdict = verdicts.get(slug, "")
        # v3.22.16: surface the campaign's data-governance state on the page an
        # operator actually looks at — quarantined sources were being skipped by
        # the merge and listed only by a CLI, so the UI showed no trace of them.
        card = info.get("scorecard") or {}
        audit = card.get("sample_audit") or {}
        rows.append({
            "slug": slug, "cn": cn, "lp": lp, "status": st,
            "n_imgs": n_imgs, "used": used, "verdict": verdict,
            "has_local": bool(lp and os.path.isdir(lp)),
            "quarantined": st == "quarantined",
            "q_reason": info.get("quarantine_reason") or "",
            "labeled": card.get("labeled"),
            "in_pool": card.get("in_audited_pool"),
            "audit_prec": audit.get("audited_precision"),
            "audit_pass": audit.get("passes_bar"),
        })
    # Sort by verdict (unverified first, junk last)
    def sort_key(r):
        order = {"": 0, "keep": 1, "unsure": 2, "junk": 3}
        # quarantined sinks to the bottom, below every judged slug
        return (1 if r["quarantined"] else 0, order.get(r["verdict"], 0), -r["n_imgs"])
    rows.sort(key=sort_key)

    # Render table
    import html as _esc
    tr_html = []
    for r in rows:
        cn_str = ", ".join(r["cn"][:4]) + (f" (+{len(r['cn'])-4})" if len(r["cn"]) > 4 else "")
        if not r["cn"]:
            cn_str = '<span style="color:#c00">empty</span>'
        used_badge = '<span class="badge badge-used">TRAINED</span>' if r["used"] else ""
        local_badge = '' if r["has_local"] else '<span class="badge badge-no-local">no local</span>'
        v_class = f" verdict-{r['verdict']}" if r["verdict"] else ""
        q_badge = ""
        row_style = ""
        if r["quarantined"]:
            q_badge = ('<span class="badge" style="background:#7c2d12;color:#fed7aa" '
                       f'title="{_esc.escape(str(r["q_reason"]))[:180]}">QUARANTINED</span>')
            row_style = ' style="opacity:.45"'
        pool_badge = ""
        if r["audit_prec"] is not None:
            ok = r["audit_pass"]
            pool_badge = ('<span class="badge" style="background:%s;color:#fff" '
                          'title="label sample-audit: OWLv2 recall probe + geometry">'
                          'audit %.2f</span>'
                          % ("#166534" if ok else "#991b1b", float(r["audit_prec"])))
        elif r["in_pool"] is False and not r["quarantined"]:
            pool_badge = ('<span class="badge" style="background:#334155;color:#cbd5e1" '
                          'title="not eligible for the training pool (too few or too thin labels)">'
                          'not in pool</span>')
        v_buttons = "".join(
            f'<button class="vbtn {k}{"" if r["verdict"]!=k else " on"}" '
            f'data-v="{k}" title="{lbl}">{sym}</button>'
            for k, sym, lbl in [
                ("keep", "✓", "Keep (good slug)"),
                ("junk", "✗", "Delete (garbage slug)"),
                ("unsure", "🤔", "Unsure"),
            ]
        )
        tr_html.append(f'''
        <tr class="srow{v_class}"{row_style} data-slug="{r["slug"]}" data-verdict="{r["verdict"]}">
          <td class="slug-col">
            <a href="/gallery/{r["slug"]}" target="_blank" title="View this dataset's images (to judge keep / junk)">{r["slug"]}</a>
            <a href="/gallery/{r["slug"]}" target="_blank" title="View images" style="text-decoration:none;margin-left:6px">🖼</a>
            {used_badge} {local_badge} {q_badge} {pool_badge}
          </td>
          <td>{r["status"]}</td>
          <td class="num">{r["n_imgs"]}</td>
          <td class="num">{len(r["cn"])}</td>
          <td class="cn-col">{cn_str}</td>
          <td class="verdict-col">{v_buttons}</td>
        </tr>''')

    n_keep = sum(1 for v in verdicts.values() if v == "keep")
    n_junk = sum(1 for v in verdicts.values() if v == "junk")
    n_unsure = sum(1 for v in verdicts.values() if v == "unsure")
    n_unverified = len(datasets) - n_keep - n_junk - n_unsure

    html = f'''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Slugs — registry cleanup</title>
<style>
  body {{ font-family: -apple-system, "PingFang SC", sans-serif;
         margin: 0; padding: 16px; background: #f2f3f7; color: #1a1a1d; }}
  header {{ background: #fff; padding: 14px 22px; border-radius: 10px;
           margin-bottom: 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  header h1 {{ margin: 0 0 4px 0; font-size: 20px; }}
  header .sub {{ color: #666; font-size: 13px; }}
  header a {{ color: #06c; text-decoration: none; }}
  .summary {{ background: #fff; padding: 10px 16px; border-radius: 8px;
              margin-bottom: 12px; display: flex; gap: 18px; flex-wrap: wrap;
              font-size: 14px; }}
  .filter-bar {{ background: #fff; padding: 10px 16px; border-radius: 8px;
                margin-bottom: 12px; display: flex; gap: 6px; flex-wrap: wrap; }}
  .filter-bar button {{ background: #f4f4f7; border: 1px solid #ddd;
                       padding: 5px 12px; border-radius: 16px; cursor: pointer;
                       font-size: 13px; }}
  .filter-bar button.on {{ background: #06c; color: #fff; border-color: #06c; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff;
          border-radius: 8px; overflow: hidden;
          box-shadow: 0 1px 3px rgba(0,0,0,0.06); font-size: 13px; }}
  th, td {{ padding: 9px 12px; text-align: left; border-bottom: 1px solid #f0f0f0; }}
  th {{ background: #fafafa; font-weight: 600; font-size: 12px; color: #555; }}
  td.num {{ text-align: right; font-family: ui-monospace, monospace; }}
  td.slug-col {{ font-family: ui-monospace, monospace; word-break: break-all;
                 max-width: 360px; }}
  td.cn-col {{ color: #666; font-size: 12px; max-width: 320px; word-break: break-all; }}
  td.verdict-col {{ white-space: nowrap; }}
  .vbtn {{ background: #fff; border: 1px solid #ccc; padding: 4px 10px;
          margin: 0 2px; border-radius: 4px; cursor: pointer; font-size: 14px; }}
  .vbtn.keep.on   {{ background: #38a169; color: #fff; border-color: #38a169; }}
  .vbtn.junk.on   {{ background: #e53e3e; color: #fff; border-color: #e53e3e; }}
  .vbtn.unsure.on {{ background: #f59e0b; color: #fff; border-color: #f59e0b; }}
  .srow.verdict-junk td {{ opacity: 0.55; text-decoration: line-through; }}
  .srow.verdict-keep {{ background: #f0fff4; }}
  .srow.verdict-unsure {{ background: #fffbeb; }}
  .badge {{ display: inline-block; padding: 1px 6px; border-radius: 3px;
           font-size: 10px; font-weight: 600; margin-left: 4px;
           vertical-align: middle; }}
  .badge-used {{ background: #dbeafe; color: #1e40af; }}
  .badge-no-local {{ background: #fee2e2; color: #991b1b; }}
</style>
</head><body>
<div style="margin:0 0 12px"><a href="/agent/{domain}" style="display:inline-block;text-decoration:none;background:#eef2ff;color:#2563eb;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px">&larr; Mission Control</a></div>
<header>
  <h1>📦 Slugs — registry-level cleanup</h1>
  <div class="sub">
    One slug per row — ✓ Keep / ✗ Delete (garbage) / 🤔 Unsure.
    Slugs marked ✗ are hidden from /classes by default.
    · <a href="/classes">/classes class-level audit</a>
    · <a href="/">dashboard home</a>
    · <a href="/api/slug_verdicts">📥 JSON</a>
  </div>
</header>
<div class="summary">
  <div>📊 Total <strong>{len(datasets)}</strong> slugs</div>
  <div>✓ keep: <strong>{n_keep}</strong></div>
  <div>🤔 unsure: <strong>{n_unsure}</strong></div>
  <div>✗ junk: <strong>{n_junk}</strong></div>
  <div>Unreviewed: <strong>{n_unverified}</strong></div>
</div>
<div class="filter-bar" id="filter-bar">
  <button class="on" data-f="all">All {len(datasets)}</button>
  <button data-f="unverified">Unreviewed {n_unverified}</button>
  <button data-f="keep">✓ keep {n_keep}</button>
  <button data-f="unsure">🤔 unsure {n_unsure}</button>
  <button data-f="junk">✗ junk {n_junk}</button>
  <button data-f="has_classnames">has class_names</button>
  <button data-f="empty_classnames">no class_names</button>
</div>
<table>
<thead>
<tr><th>Slug</th><th>Status</th><th class="num"># imgs</th><th class="num"># classes</th><th>class_names preview</th><th>verdict</th></tr>
</thead>
<tbody id="slugs-tbody">
{''.join(tr_html)}
</tbody>
</table>
<script>
async function setSlugVerdict(row, verdict) {{
  const slug = row.dataset.slug;
  row.classList.remove('verdict-keep','verdict-junk','verdict-unsure');
  if (verdict !== 'clear') row.classList.add('verdict-' + verdict);
  row.dataset.verdict = verdict === 'clear' ? '' : verdict;
  row.querySelectorAll('.vbtn').forEach(b => b.classList.remove('on'));
  if (verdict !== 'clear') {{
    const b = row.querySelector(`.vbtn.${{verdict}}`);
    if (b) b.classList.add('on');
  }}
  try {{
    await fetch('/api/slug_verdict/' + encodeURIComponent(slug), {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{verdict}}),
    }});
  }} catch (e) {{
    console.error('slug verdict save failed', e);
  }}
}}
document.querySelectorAll('.vbtn').forEach(b => {{
  b.addEventListener('click', () => {{
    const row = b.closest('.srow');
    const v = b.dataset.v;
    const isOn = b.classList.contains('on');
    setSlugVerdict(row, isOn ? 'clear' : v);
  }});
}});
// Filter buttons
document.querySelectorAll('.filter-bar button').forEach(b => {{
  b.addEventListener('click', () => {{
    document.querySelectorAll('.filter-bar button').forEach(x => x.classList.remove('on'));
    b.classList.add('on');
    const f = b.dataset.f;
    document.querySelectorAll('.srow').forEach(r => {{
      let show = false;
      if (f === 'all') show = true;
      else if (f === 'unverified') show = !r.dataset.verdict;
      else if (f === 'has_classnames') {{
        const cnCol = r.querySelector('.cn-col');
        show = cnCol && !cnCol.innerHTML.includes('empty');
      }}
      else if (f === 'empty_classnames') {{
        const cnCol = r.querySelector('.cn-col');
        show = cnCol && cnCol.innerHTML.includes('empty');
      }}
      else show = r.dataset.verdict === f;
      r.style.display = show ? '' : 'none';
    }});
  }});
}});
</script>
</body></html>'''
    return HTMLResponse(html)


@app.get("/classes", response_class=HTMLResponse)
def classes_landing(domain: str = "weed"):
    # v3.0.109: ?domain= scopes /classes to one collection agent (default weed).
    if not re.match(r"^[a-z0-9_]{1,40}$", domain or ""):
        domain = "weed"
    rows = []
    topic_counts: dict = {"all": 0, "cwd12": 0, "weed": 0, "disease": 0,
                          "pest": 0, "crop": 0, "other": 0}
    for cls in _all_known_classes(domain):
        summary = _class_summary_landing(cls, domain)
        state = _exemplar_state(cls)
        n_bank = summary["n_bank"]
        n_flux = summary["n_flux"]
        n_reg_slugs = summary["n_reg_slugs"]
        n_reg_est = summary["n_reg_est"]
        n_total_est = n_bank + n_flux + n_reg_est
        n_ex = sum(1 for v in state.values() if v == "exemplar")
        n_bad = sum(1 for v in state.values() if v == "bad")
        # v3.0.118: n_reg_est above is a cap-based OVER-estimate (200×slugs), so
        # "463/600 reviewed" looked incomplete even after marking everything. For
        # REVIEWED classes (few), use the ACTUAL pool size as the denominator so
        # the fraction is truthful; unreviewed classes keep the cheap estimate.
        if (n_ex + n_bad) > 0:
            try:
                actual = len(_class_image_pool(cls))
                if actual >= (n_ex + n_bad):
                    n_total_est = actual
            except Exception:
                pass
        zh = _CWD12_BINOMIAL.get(cls, "")
        # v3.0.43.2: prefer inline data URI (works even with network blocking
        # subrequests); fall back to /thumb/ URL.
        thumb_inline = summary.get("first_thumb_data", "")
        thumb_url = summary["first_thumb"]
        thumb_src = thumb_inline if thumb_inline else thumb_url
        # Whether the topic came from override (Brain/user) or keyword heuristic
        is_override = cls in _load_topic_overrides()
        topic = _class_topic(cls)
        is_new_today = summary.get("is_new_today", False)
        topic_counts["all"] += 1
        topic_counts[topic] = topic_counts.get(topic, 0) + 1
        rows.append((cls, zh, n_total_est, n_bank, n_flux,
                     n_reg_slugs, n_reg_est, n_ex, n_bad, thumb_src, topic, is_override, is_new_today))

    # Sort: new-today first, then CWD12, then by name
    def sort_key(r):
        cls = r[0]
        is_new = r[12]
        is_cwd12 = cls in _CWD12
        return (0 if is_new else (1 if is_cwd12 else 2), cls.lower())
    rows.sort(key=sort_key)

    cards = "".join(
        f'''
        <a class="class-card{' new-today' if is_new_today else ''}" href="/classes/{cls}" data-topic="{topic}" data-name="{cls.lower()}" data-cls="{cls}" data-new="{int(is_new_today)}">
          {(f'<img src="{thumb}" loading="lazy" alt="{cls}"/>' if thumb
            else f'<div class="no-thumb">no image</div>')}
          <div class="name">{cls}
            {('<span class="new-badge">🆕 NEW</span>' if is_new_today else '')}
            <span class="topic-tag tag-{topic}" title="{'manual override' if is_override else 'keyword heuristic'}">{topic}{'★' if is_override else ''}</span>
            {(f'<span class="badge exemplar">✓ {n_ex}</span>' if n_ex else '')}
            {(f'<span class="badge bad">✗ {n_bad}</span>' if n_bad else '')}
          </div>
          {(f'<div class="counts"><em>{zh}</em></div>' if zh else '')}
          <div class="counts">bank {n_bank} · flux {n_flux} · real ≤{n_reg_est} ({n_reg_slugs} slugs)</div>
          <div style="height:5px;background:#e5e7eb;border-radius:3px;overflow:hidden;margin:5px 0">
            <div style="height:100%;width:{min(100, round(100*(n_ex+n_bad)/max(1,n_total_est)))}%;background:{'#16a34a' if (n_ex+n_bad) else '#cbd5e1'}"></div>
          </div>
          <div class="counts">{n_ex+n_bad} / {n_total_est} reviewed{(' ✓' if n_total_est and (n_ex+n_bad)>=n_total_est else '')}</div>
        </a>'''
        for cls, zh, n_total_est, n_bank, n_flux, n_reg_slugs, n_reg_est, n_ex, n_bad, thumb, topic, is_override, is_new_today in rows
    )

    # Build filter bar + search input
    tab_def = [
        ("cwd12", "🌟 CWD12", "primary 12 species (real bbox in sp8+holdout)"),
        ("weed",  "🌱 Other weeds", "Lantana, Parthenium, weeds/grasses, etc."),
        ("disease", "🦠 Disease", "leaf disease classes from PlantVillage etc."),
        ("pest", "🐛 Pest", "insect/pest species"),
        ("crop", "🌾 Crop", "crop / produce classes"),
        ("other", "❓ Other", "everything else"),
        ("all",  "📋 All", "no filter"),
    ]
    tab_html = "".join(
        f'<button class="filter-tab{(" on" if k=="all" else "")}" '
        f'data-topic="{k}" title="{desc}">{label} '
        f'<span class="tab-count">{topic_counts.get(k,0)}</span></button>'
        for k, label, desc in tab_def
    )

    # ----- metadata-gap surface: slugs with local data but no class_names -----
    empty_slugs = _registry_empty_slugs(domain)
    banner = ""
    if empty_slugs:
        sample = ", ".join(empty_slugs[:6])
        more = f" (+{len(empty_slugs)-6} more)" if len(empty_slugs) > 6 else ""
        banner = f'''
  <div class="help" style="background:#fee;border-left-color:#c00;">
    ⚠️ <strong>Registry metadata gap</strong>: {len(empty_slugs)} downloaded slugs have <strong>empty class_names</strong>,
    their images will <strong>not</strong> appear in any class below. Run the backfill tool first to fill metadata.<br>
    e.g. <code>{sample}</code>{more}
  </div>'''

    html = f'''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Classes — human verification</title>
<style>{_AUDIT_CSS}
  .help {{ background: #fffbe6; border-left: 3px solid #f59e0b;
          padding: 8px 12px; border-radius: 5px; font-size: 13px;
          margin: 10px 0; }}
  .filter-bar {{ background: #fff; padding: 12px 16px; border-radius: 10px;
                margin-bottom: 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.06);
                display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }}
  .filter-tab {{ background: #f4f4f7; border: 1px solid #ddd;
                padding: 6px 14px; border-radius: 20px; cursor: pointer;
                font-size: 13px; transition: all 0.1s; }}
  .filter-tab:hover {{ background: #e8e8ec; }}
  .filter-tab.on {{ background: #06c; color: #fff; border-color: #06c; }}
  .filter-tab .tab-count {{ background: rgba(0,0,0,0.1); padding: 1px 7px;
                            border-radius: 10px; margin-left: 4px;
                            font-size: 11px; font-family: ui-monospace, monospace; }}
  .filter-tab.on .tab-count {{ background: rgba(255,255,255,0.25); }}
  .filter-search {{ flex: 1; min-width: 160px; max-width: 280px;
                    padding: 7px 12px; border: 1px solid #ddd; border-radius: 16px;
                    font-size: 13px; outline: none; margin-left: auto; }}
  .filter-search:focus {{ border-color: #06c; }}
  .filter-empty-note {{ width: 100%; color: #888; font-size: 12px;
                        padding: 30px; text-align: center; display: none; }}
  .topic-tag {{ display: inline-block; padding: 1px 6px; border-radius: 3px;
               font-size: 10px; font-weight: 600; margin-left: 4px;
               vertical-align: middle; opacity: 0.8; }}
  .tag-cwd12   {{ background: #fde68a; color: #92400e; }}
  .tag-weed    {{ background: #bbf7d0; color: #065f46; }}
  .tag-disease {{ background: #fecaca; color: #991b1b; }}
  .tag-pest    {{ background: #ddd6fe; color: #5b21b6; }}
  .tag-crop    {{ background: #c7d2fe; color: #3730a3; }}
  .tag-other   {{ background: #e5e7eb; color: #4b5563; }}
  .no-thumb {{ width: 100%; height: 180px; background: #f0f0f0; color: #aaa;
              display: flex; align-items: center; justify-content: center;
              font-size: 12px; }}
  .class-card.new-today {{ box-shadow: 0 0 0 3px #2a7;
                            animation: pulse-new 2s infinite; }}
  @keyframes pulse-new {{
    0%, 100% {{ box-shadow: 0 0 0 3px #2a7; }}
    50% {{ box-shadow: 0 0 0 3px #4c9; }}
  }}
  .new-badge {{ display: inline-block; padding: 1px 6px; border-radius: 3px;
                background: #2a7; color: #fff; font-size: 10px;
                font-weight: 700; margin-left: 4px; }}
</style>
</head><body>
<div style="margin:0 0 12px"><a href="/agent/{domain}" style="display:inline-block;text-decoration:none;background:#eef2ff;color:#2563eb;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px">&larr; Mission Control</a></div>
<header>
  <h1>📋 Classes — human-in-the-loop class-level data audit</h1>
  <div class="sub">
    Click any class to review image-by-image: ✓ exemplar / ✗ mislabeled.
    Approved images join that class's "exemplar set" as a trusted source for LoRA / curator / training.
    · <a href="/">dashboard home</a>
    · <a href="/api/exemplars_export">📥 Export exemplars</a>
    · <a href="/slugs">📦 slug-level cleanup</a>
    · <a href="javascript:void(0)" onclick="refreshRegistry()">♻️ Refresh registry</a>
  </div>
</header>
{banner}
<div class="filter-bar" id="filter-bar">
  {tab_html}
  <input class="filter-search" id="filter-search" type="search"
         placeholder="🔎 Search class name (e.g. Goose, weed, tomato)" autocomplete="off"/>
</div>
<section>
  <div class="grid-classes" id="grid-classes">{cards}</div>
  <div class="filter-empty-note" id="filter-empty">No matching classes.</div>
</section>
<script>
async function refreshRegistry() {{
  const ok = confirm('Wipe cached registry index + class pool? Page will reload.');
  if (!ok) return;
  try {{
    const r = await fetch('/api/refresh_registry', {{method: 'POST'}});
    const data = await r.json();
    alert('Refresh OK. Removed ' + data.pool_cache_files_removed + ' cache files. Reloading.');
    location.reload();
  }} catch (e) {{
    alert('Refresh failed: ' + e);
  }}
}}

const tabs = document.querySelectorAll('.filter-tab');
const search = document.getElementById('filter-search');
const cards = document.querySelectorAll('.class-card');
const empty = document.getElementById('filter-empty');
let currentTopic = 'all';
let currentQuery = '';

function applyFilter() {{
  let nShown = 0;
  cards.forEach(c => {{
    const topic = c.dataset.topic;
    const name = c.dataset.name || '';
    const topicOk = (currentTopic === 'all') || (topic === currentTopic);
    const queryOk = !currentQuery || name.includes(currentQuery);
    const ok = topicOk && queryOk;
    c.style.display = ok ? '' : 'none';
    if (ok) nShown++;
  }});
  empty.style.display = nShown === 0 ? 'block' : 'none';
}}

tabs.forEach(t => t.addEventListener('click', () => {{
  tabs.forEach(x => x.classList.remove('on'));
  t.classList.add('on');
  currentTopic = t.dataset.topic;
  applyFilter();
}}));
search.addEventListener('input', e => {{
  currentQuery = e.target.value.toLowerCase().trim();
  applyFilter();
}});

// Preserve filter state via URL hash so refresh keeps view
function hashState() {{
  const params = new URLSearchParams();
  if (currentTopic !== 'all') params.set('t', currentTopic);
  if (currentQuery) params.set('q', currentQuery);
  history.replaceState(null, '', '#' + params.toString());
}}
const obs = new MutationObserver(hashState);
[document].forEach(d => d.addEventListener('input', hashState));
tabs.forEach(t => t.addEventListener('click', hashState));

// Restore state from URL
const initParams = new URLSearchParams(window.location.hash.slice(1));
if (initParams.get('t')) {{
  const tab = document.querySelector(`.filter-tab[data-topic="${{initParams.get('t')}}"]`);
  if (tab) tab.click();
}}
if (initParams.get('q')) {{
  search.value = initParams.get('q');
  search.dispatchEvent(new Event('input'));
}}
</script>
</body></html>'''
    return HTMLResponse(html)


@app.get("/classes/{cls}", response_class=HTMLResponse)
def classes_detail(cls: str):
    if not _cls_ok(cls):
        raise HTTPException(400)
    # v3.60.0: an old link may name a legacy label that no dataset uses as a
    # real name (Carpetweeds, Morningglory); it meant the cwd12 class, so follow
    # it to the species. Crabgrass and Nutsedge are also real names in other
    # datasets; while one carries them they keep their own page.
    if cls in _LEGACY_ONLY_LABELS and cls not in _load_registry_index():
        return RedirectResponse(url=f"/classes/{_LEGACY_ONLY_LABELS[cls]}")
    pool = _class_image_pool(cls)
    if not pool and cls not in _CWD12:
        raise HTTPException(404, f"unknown class {cls!r}")
    legacy_note = ""
    if cls in CWD12_LEGACY_LABELS and legacy_to_species(cls) != cls:
        _sp = legacy_to_species(cls)
        legacy_note = (f'<div class="help">Until v3.60.0 this dashboard also used '
                       f'<strong>{cls}</strong> as the legacy label of cwd12 id '
                       f'{CWD12_LEGACY_LABELS.index(cls)}, which is '
                       f'<a href="/classes/{_sp}">{_species_label(_sp)}</a>. '
                       + (f'This page now holds {_species_label(cls)}: cwd12 boxes with its id '
                          f'and other datasets\' boxes under that name.</div>' if cls in _CWD12 else
                          f'The images here carry the name {cls} in their own dataset; it is not '
                          f'a cwd12 species.</div>'))
    state = _exemplar_state(cls)
    # v3.0.111: removed the all-classes sidebar (cluttered + it ran
    # _class_summary_landing for every class on every detail load = slow).
    cards = []
    n_ex = n_bad = n_rb = n_un = 0
    src_breakdown: dict = {}
    # v3.0.118: cap how many cards we RENDER (big classes had 400-600 thumbnails
    # → laggy page). Counts/badges below still reflect the FULL pool; the
    # "Mark ALL in class" button labels everything server-side without needing
    # every card in the DOM. Unreviewed cards render first so review is useful.
    RENDER_CAP = 180
    pool_sorted = sorted(pool, key=lambda e: 0 if not state.get(
        _pool_entry_urls(e, cls)[0], "") else 1)
    for entry in pool_sorted:
        key, thumb_url, full_url, src_tag = _pool_entry_urls(entry, cls)
        kind = entry["kind"]
        fn = entry["fname"]
        src_breakdown[src_tag] = src_breakdown.get(src_tag, 0) + 1
        verdict = state.get(key, "")
        if verdict == "exemplar":  n_ex += 1
        elif verdict == "bad":     n_bad += 1
        elif verdict == "rebox":   n_rb += 1
        else:                      n_un += 1
        if len(cards) >= RENDER_CAP:
            continue
        klass = " " + verdict if verdict else " unverified"
        cards.append(f'''
        <div class="card{klass}" data-img="{key}" data-kind="{kind}" data-src="{src_tag}">
          <span class="src-tag">{src_tag}</span>
          <a href="{full_url}" target="_blank">
            <img src="{thumb_url}" loading="lazy" alt="{fn}"/>
          </a>
          <div class="meta-row">{fn}</div>
          <div class="verdict-row">
            <button class="ok{(' on' if verdict=='exemplar' else '')}"
              title="Exemplar (1)" data-v="exemplar">✓</button>
            <button class="ng{(' on' if verdict=='bad' else '')}"
              title="Mislabeled (2)" data-v="bad">✗</button>
            <button class="rb{(' on' if verdict=='rebox' else '')}"
              title="bbox off (3)" data-v="rebox">🔄</button>
          </div>
        </div>''')
    src_summary = " · ".join(f"{k} {v}" for k, v in sorted(src_breakdown.items()))
    n_shown = len(cards)
    cap_note = ("" if n_shown >= len(pool) else
                f'<div class="help" style="background:#fef9c3;border-color:#fde047">'
                f'Showing the first <strong>{n_shown}</strong> of {len(pool)} candidates '
                f'(unreviewed first) to keep the page fast. Use '
                f'<strong>“Mark ALL {len(pool)} in class”</strong> above to label every '
                f'image at once — it works on the whole class, not just what is shown.</div>')

    html = f'''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{cls} — verify</title>
<style>{_CLASSES_CSS}
 .backbar{{margin:0 0 10px}}
 .backbtn{{display:inline-block;text-decoration:none;background:#eef2ff;color:#2563eb;
   font-weight:600;font-size:13px;padding:8px 14px;border-radius:8px}}
 .bulk{{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin:0 0 12px}}
 .bulk button{{font-size:13px;font-weight:600;padding:8px 13px;border:0;border-radius:8px;cursor:pointer}}
 .bulk .bulk-ex{{background:#16a34a;color:#fff}} .bulk .bulk-bad{{background:#dc2626;color:#fff}}
 .bulk .bulk-clear{{background:#e5e7eb;color:#374151}}
 .bulk .bulk-msg{{font-size:13px;color:#475569}}
</style>
</head><body>
<header>
  <div class="backbar"><a class="backbtn" href="/classes">&larr; Back to Browse Data</a></div>
  <h1>📋 Class audit · {_species_label(cls) if cls in _CWD12 else cls}{(f' <span style="color:#888;font-size:15px"><em>{_CWD12_BINOMIAL[cls]}</em></span>' if cls in _CWD12_BINOMIAL else '')}</h1>
  <div class="sub">
    <strong>{len(pool)}</strong> candidates ({src_summary}) ·
    <span class="badge exemplar">✓ exemplar {n_ex}</span>
    <span class="badge bad">✗ mislabeled {n_bad}</span>
    <span class="badge rebox">🔄 bbox to fix {n_rb}</span>
    · unreviewed {n_un}
  </div>
</header>
<div class="help">
  Shortcuts: hover a thumbnail and press <kbd>1</kbd>=exemplar ✓, <kbd>2</kbd>=mislabeled ✗, <kbd>3</kbd>=bbox to fix 🔄, <kbd>0</kbd>=clear.
  Click a thumbnail to open the full image in a new window. Filter by status below.
</div>
<main>
    {legacy_note}
    {cap_note}
    <div class="bulk">
      <button class="bulk-ex" id="markall-ex" style="font-size:14px">✓ Mark ALL {len(pool)} in class as exemplar</button>
      <button class="bulk-bad" id="markall-bad" style="font-size:14px">✗ Mark ALL {len(pool)} mislabeled</button>
      <span class="bulk-msg" id="bulk-msg"></span>
    </div>
    <div class="bulk" style="margin-top:-4px">
      <span class="bulk-msg">Or only the cards matching the active filter:</span>
      <button class="bulk-ex" id="bulk-ex">✓ shown → exemplar</button>
      <button class="bulk-bad" id="bulk-bad">✗ shown → mislabeled</button>
      <button class="bulk-clear" id="bulk-clear">Clear shown</button>
    </div>
    <div class="filters">
      <button class="on" data-f="all">All {len(pool)}</button>
      <button data-f="unverified">Unreviewed {n_un}</button>
      <button data-f="exemplar">Exemplar ✓ {n_ex}</button>
      <button data-f="bad">Mislabeled ✗ {n_bad}</button>
      <button data-f="rebox">bbox fix 🔄 {n_rb}</button>
    </div>
    <div class="grid" id="grid">{''.join(cards)}</div>
</main>
<script>
const CLS = {_json.dumps(cls)};

async function setVerdict(card, verdict) {{
  const img = card.dataset.img;
  // optimistic UI
  for (const c of ['exemplar','bad','rebox','unverified']) card.classList.remove(c);
  card.classList.add(verdict === 'clear' ? 'unverified' : verdict);
  card.querySelectorAll('.verdict-row button').forEach(b => b.classList.remove('on'));
  if (verdict !== 'clear') {{
    const target = card.querySelector(`.verdict-row button[data-v="${{verdict}}"]`);
    if (target) target.classList.add('on');
  }}
  try {{
    await fetch(`/api/exemplar/${{CLS}}`, {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{img, verdict}}),
    }});
  }} catch (e) {{
    console.error('save failed', e);
    card.style.outlineColor = 'magenta';
  }}
}}

document.querySelectorAll('.card .verdict-row button').forEach(btn => {{
  btn.addEventListener('click', e => {{
    e.preventDefault();
    const card = btn.closest('.card');
    const v = btn.dataset.v;
    const isOn = btn.classList.contains('on');
    setVerdict(card, isOn ? 'clear' : v);
  }});
}});

document.querySelectorAll('.filters button').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.filters button').forEach(b => b.classList.remove('on'));
    btn.classList.add('on');
    const f = btn.dataset.f;
    document.querySelectorAll('#grid .card').forEach(card => {{
      let show = false;
      if (f === 'all') show = true;
      else if (f === 'unverified') show = card.classList.contains('unverified');
      else show = card.classList.contains(f);
      card.style.display = show ? '' : 'none';
    }});
  }});
}});

// v3.0.111: bulk select-all → one verdict for every SHOWN card (respects the
// active filter, e.g. filter to Unreviewed then mark all as exemplar).
function visibleCards() {{
  return Array.from(document.querySelectorAll('#grid .card'))
    .filter(c => c.style.display !== 'none');
}}
async function bulkMark(verdict) {{
  const cards = visibleCards();
  if (!cards.length) return;
  const label = verdict==='exemplar'?'exemplar':(verdict==='bad'?'mislabeled':'cleared');
  if (!confirm('Mark ' + cards.length + ' shown image(s) as ' + label + '?')) return;
  const msg = document.getElementById('bulk-msg');
  msg.textContent = '⏳ Saving ' + cards.length + '…';
  const imgs = cards.map(c => c.dataset.img);
  try {{
    const r = await fetch(`/api/exemplar_bulk/${{CLS}}`, {{
      method:'POST', headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify({{verdict, imgs}}),
    }});
    const d = await r.json();
    if (d.ok) {{
      cards.forEach(card => {{
        for (const k of ['exemplar','bad','rebox','unverified']) card.classList.remove(k);
        card.classList.add(verdict==='clear'?'unverified':verdict);
        card.querySelectorAll('.verdict-row button').forEach(b=>b.classList.remove('on'));
        if (verdict!=='clear') {{
          const t = card.querySelector(`.verdict-row button[data-v="${{verdict}}"]`);
          if (t) t.classList.add('on');
        }}
      }});
      msg.textContent = '✅ ' + d.count + ' marked ' + label + ' — refresh to update counts';
    }} else {{ msg.textContent = '❌ ' + (d.detail || 'failed'); }}
  }} catch(e) {{ msg.textContent = '❌ ' + e; }}
}}
document.getElementById('bulk-ex').addEventListener('click', () => bulkMark('exemplar'));
document.getElementById('bulk-bad').addEventListener('click', () => bulkMark('bad'));
document.getElementById('bulk-clear').addEventListener('click', () => bulkMark('clear'));

// v3.0.118: mark the ENTIRE class server-side (no dependence on rendered cards)
// — this is the fast path for a clean class and always reaches 100%.
async function markAll(verdict) {{
  const label = verdict==='exemplar'?'exemplar':'mislabeled';
  if (!confirm('Mark the ENTIRE class ({len(pool)} images) as ' + label + '? This labels every candidate, not just what is shown.')) return;
  const msg = document.getElementById('bulk-msg');
  msg.textContent = '⏳ Marking the whole class…';
  try {{
    const r = await fetch(`/api/exemplar_markall/${{CLS}}`, {{
      method:'POST', headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify({{verdict}}),
    }});
    const d = await r.json();
    if (d.ok) {{
      document.querySelectorAll('#grid .card').forEach(card => {{
        for (const k of ['exemplar','bad','rebox','unverified']) card.classList.remove(k);
        card.classList.add(verdict);
        card.querySelectorAll('.verdict-row button').forEach(b=>b.classList.remove('on'));
        const t = card.querySelector(`.verdict-row button[data-v="${{verdict}}"]`);
        if (t) t.classList.add('on');
      }});
      msg.textContent = '✅ Entire class (' + d.count + ') marked ' + label + ' — refresh to update counts';
    }} else {{ msg.textContent = '❌ ' + (d.detail || 'failed'); }}
  }} catch(e) {{ msg.textContent = '❌ ' + e; }}
}}
document.getElementById('markall-ex').addEventListener('click', () => markAll('exemplar'));
document.getElementById('markall-bad').addEventListener('click', () => markAll('bad'));

// keyboard shortcuts when hovering a card
let hovered = null;
document.querySelectorAll('.card').forEach(c => {{
  c.addEventListener('mouseenter', () => hovered = c);
  c.addEventListener('mouseleave', () => {{ if (hovered === c) hovered = null; }});
}});
document.addEventListener('keydown', e => {{
  if (!hovered) return;
  if (e.key === '1') setVerdict(hovered, 'exemplar');
  else if (e.key === '2') setVerdict(hovered, 'bad');
  else if (e.key === '3') setVerdict(hovered, 'rebox');
  else if (e.key === '0') setVerdict(hovered, 'clear');
}});
</script>
</body></html>'''
    return HTMLResponse(html)


# ===========================================================================
# v3.0.72 (2026-06-01) — /api/per_species_stats + /manual
# ===========================================================================

@app.get("/api/per_species_stats")
def api_per_species_stats():
    """v3.0.72 — Per CWD12 species: count of images in each pipeline stage.

    Stages:
      - gold: images in Roboflow cwd12-multiclass-v1 (frozen human-verified
              benchmark). Source: /api/roboflow_status master.boxes_per_class.
      - auto: images that came pre-labeled at harvest time (registry slug has
              local YOLO .txt files matched to images on disk, primary species
              parsed from first non-empty line).
      - unlabeled: registry-known images with no labels on disk.
      - owl: OWL red proposals (results/framework/owl_red_proposals_species/
             <species>/ and the legacy owl_red_proposals/<label>/, *.txt count).
      - exemplars: bank exemplar count per species (object_bank/<sp>/).

    Returns per-species dict. Used by the dashboard's per-species stats panel
    (Phase D of overnight loop).

    v3.60.0: rows are keyed by cwd12 species. Gold reads the legacy project's
    labels through uploaded_label_species; a slug's label ids go through
    class_species (a cwd12 copy by its id space, any other slug by its real
    names); bank folders and pre-v3.60.0 OWL dirs are legacy-named."""
    out = {sp: {"gold": 0, "auto": 0, "unlabeled": 0,
                "owl": 0, "exemplars": 0} for sp in _CWD12}

    # gold: from Roboflow master
    try:
        from weed_optimizer_framework.tools.roboflow_status import (
            get_roboflow_status,
        )
    except ImportError:
        get_roboflow_status = None
    try:
        # reuse the same data /api/roboflow_status pulls
        import urllib.request
        key_path = _ROBOFLOW_KEY_FILE
        if os.path.isfile(key_path):
            with open(key_path) as f:
                rf_key = f.read().strip()
            url = (f"https://api.roboflow.com/a-test-of-will/"
                   f"cwd12-multiclass-v1?api_key={rf_key}")
            with urllib.request.urlopen(url, timeout=15) as r:
                d = json.load(r)
            cls = (d.get("project", {}) or {}).get("classes", {}) or {}
            for name, n in cls.items():
                # v3.60.0: the gold project holds cwd12 photographs, so a
                # legacy class reads as its legacy species; a non-legacy
                # class ('Waterhemp') is read as its real name.
                sp = _rf_class_species("cwd12-multiclass-v1", name)[0]
                if sp in out:
                    out[sp]["gold"] += int(n or 0)
    except Exception as e:
        log.warning(f"[per_species_stats] gold fetch failed: {e!r}")

    # auto + unlabeled: walk registry slugs
    try:
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
        for slug, info in (reg.get("datasets") or {}).items():
            if info.get("status") != "downloaded":
                continue
            lp = info.get("local_path", "")
            if not lp or not os.path.isdir(lp):
                continue
            # Walk for image-label pairs (cap 5000 imgs per slug for speed)
            n_imgs = 0
            sp_counts = {sp: 0 for sp in _CWD12}
            n_unlabeled = 0
            img_exts = (".jpg", ".jpeg", ".png")
            for img_p in Path(lp).rglob("*"):
                if img_p.suffix.lower() not in img_exts:
                    continue
                n_imgs += 1
                if n_imgs > 5000:
                    break
                # find matching .txt
                txt_p = img_p.with_suffix(".txt")
                # also check parallel labels/ dir
                if not txt_p.is_file():
                    parts = list(img_p.parts)
                    if "images" in parts:
                        idx = parts.index("images")
                        parts[idx] = "labels"
                        cand = Path(*parts).with_suffix(".txt")
                        if cand.is_file():
                            txt_p = cand
                if txt_p.is_file() and txt_p.stat().st_size > 0:
                    # Parse first line for primary class — see if any cwd12
                    # class_name field on the slug maps the index
                    class_names = info.get("class_names") or []
                    try:
                        first_line = txt_p.read_text().split("\n")[0]
                        cid = int(first_line.split()[0])
                        cname = class_species(slug, cid, class_names)
                        if cname in sp_counts:
                            sp_counts[cname] += 1
                            continue
                        # Unknown class index — count as auto-labeled to "other"
                    except Exception:
                        pass
                    # Has txt but no recognized CWD12 species — skip
                else:
                    n_unlabeled += 1
            for sp, c in sp_counts.items():
                out[sp]["auto"] += c
            # Unlabeled gets distributed pro-rata? Simpler: just add to
            # "unlabeled" total per-slug; we'll surface aggregate separately.
            # For now, attach to slug's primary species if class_names has
            # exactly one entry; otherwise drop to "unlabeled" aggregate.
            if n_unlabeled and info.get("class_names"):
                cn = info.get("class_names", [])
                sp1 = class_species(slug, 0, cn) if len(cn) == 1 else None
                if sp1 in out:
                    out[sp1]["unlabeled"] += n_unlabeled
    except Exception as e:
        log.warning(f"[per_species_stats] registry walk failed: {e!r}")

    # OWL proposals: count .txt files per proposals dir
    # v3.60.0: a dir stamped by owl_preannotate's manifest names its species;
    # an unstamped dir is named with the legacy label it was run under.
    # Species-era runs write to owl_red_proposals_species/<species>/, whose
    # dirs are read only through their manifest.
    for owl_root, legacy_root in (
            (REPO / "results" / "framework" / "owl_red_proposals", True),
            (REPO / "results" / "framework" / "owl_red_proposals_species", False)):
        if not owl_root.is_dir():
            continue
        for d in _scandir_subdirs(owl_root, cap=200):
            sp = None
            try:
                man = json.load(open(d / "_owl_proposals.json"))
                if man.get("vocabulary") == "species":
                    sp = man.get("species")
            except Exception:
                if legacy_root and d.name in CWD12_LEGACY_LABELS:
                    sp = legacy_to_species(d.name)
            if sp in out:
                out[sp]["owl"] += sum(1 for p in d.iterdir()
                                      if p.suffix == ".txt"
                                      and p.stat().st_size > 0)

    # exemplars: object_bank/<sp>/* count
    # v3.0.86 (P2) fix: was REPO/"object_bank" (wrong path → always 0). The real
    # bank is results/framework/synth_cutpaste/object_bank (= _BANK_DIR).
    # v3.60.0: the bank the pipeline reads (_bank_root). Crops the pipeline
    # rejects (synth_cutpaste.bank_crop_usable) are still counted: that check
    # needs mega_trainer, which the dashboard does not import.
    bank_root = _bank_root()
    if bank_root.is_dir():
        for sp in _CWD12:
            d = bank_root / _bank_dir_name(sp)
            if d.is_dir():
                out[sp]["exemplars"] = sum(
                    1 for p in d.rglob("*")
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                )

    # Aggregate row
    agg = {k: sum(out[sp][k] for sp in _CWD12)
           for k in ("gold", "auto", "unlabeled", "owl", "exemplars")}
    return JSONResponse({"per_species": out, "totals": agg,
                          "species": _cwd12_species_rows(),   # v3.60.0
                          "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})


@app.get("/manual", response_class=HTMLResponse)
def manual_page():
    """v3.0.72 — User manual: dual-agent architecture + button reference.

    Single-page documentation explaining what the dashboard does, the full
    data-collection pipeline, the role of each cluster_action button, and
    the recommended daily workflow. Linked from the unified controller's
    header nav. Audience: the user (Harry) + reviewers / professor."""
    html = '''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>📖 Manual — Weed-detection framework</title>
<style>
  :root {
    --bg: #0f172a; --bg-soft: #1e293b; --bg-card: #ffffff;
    --accent: #0e7c66; --accent-grad: linear-gradient(135deg,#0e7c66 0%,#0a9b7a 100%);
    --text: #1a1a1d; --text-soft: #555; --text-faint: #888;
    --border: #e2e8f0; --highlight: #fff8e0;
    --danger: #c53030; --warn: #c70; --ok: #2f855a;
  }
  body { font-family: -apple-system,BlinkMacSystemFont,"Segoe UI","Helvetica Neue",
         sans-serif; color: var(--text);
         background: linear-gradient(180deg,#f6f8fb 0%,#e9eef6 100%);
         margin: 0; padding: 0; line-height: 1.55; }
  .hero { background: var(--bg); color: #fff; padding: 3rem 2rem 2.5rem;
          text-align: center; box-shadow: 0 4px 30px rgba(0,0,0,.15); }
  .hero h1 { margin: 0 0 .5rem 0; font-size: 2.2rem; font-weight: 700; }
  .hero .sub { color: #9aa5b8; margin-top: .3rem; font-size: 1.05rem; }
  .nav { background: #fff; border-bottom: 1px solid var(--border);
         padding: .7rem 1rem; display: flex; gap: 14px; font-size: 14px;
         justify-content: center; flex-wrap: wrap; position: sticky; top: 0;
         z-index: 10; }
  .nav a { color: var(--accent); text-decoration: none; padding: 4px 10px;
           border-radius: 6px; }
  .nav a:hover { background: #eef4ff; }
  .container { max-width: 980px; margin: 0 auto; padding: 2rem 1.2rem 4rem; }
  h2 { color: var(--accent); margin-top: 2.5rem; font-size: 1.4rem;
       border-bottom: 2px solid var(--accent); padding-bottom: .35rem;
       display: inline-block; }
  h3 { color: var(--text); font-size: 1.05rem; margin-top: 1.6rem;
       margin-bottom: .4rem; }
  p { color: var(--text-soft); }
  .card { background: var(--bg-card); border-radius: 12px; padding: 1.5rem;
          box-shadow: 0 1px 3px rgba(0,0,0,.06); margin: 1rem 0; }
  .pipeline { display: grid; grid-template-columns: 1fr;
              gap: 12px; margin: 1.5rem 0; }
  .stage { background: var(--bg-card); border-radius: 10px;
           padding: 14px 18px; box-shadow: 0 1px 3px rgba(0,0,0,.06);
           border-left: 4px solid var(--accent); position: relative; }
  .stage .num { position: absolute; right: 16px; top: 14px;
                color: var(--text-faint); font-weight: 600; font-size: 13px; }
  .stage h4 { margin: 0 0 .3rem 0; color: var(--accent); font-size: 1rem; }
  .stage .who { display: inline-block; background: #eef4ff;
                color: var(--accent); padding: 1px 8px; border-radius: 10px;
                font-size: 11px; font-weight: 600; margin-right: 6px; }
  .stage .who.bot { background: #fff8e0; color: var(--warn); }
  .stage .who.h { background: #f0fff4; color: var(--ok); }
  .stage .desc { color: var(--text-soft); font-size: 14px; }
  .stage .btns { margin-top: .4rem; font-size: 12px; color: var(--text-faint); }
  .stage .btns code { background: #f4f6fb; padding: .1rem .35rem;
                       border-radius: 3px; color: var(--accent);
                       font-family: ui-monospace,Menlo,monospace; font-size: 11px; }
  .arrow { text-align: center; color: var(--text-faint); font-size: 22px;
           margin: -4px 0; }
  table.btn-table { width: 100%; border-collapse: collapse; font-size: 13px;
                    margin: .5rem 0; }
  table.btn-table th { text-align: left; background: #f4f6fb;
                       padding: 8px 10px; font-weight: 600; color: var(--text); }
  table.btn-table td { padding: 8px 10px; border-top: 1px solid var(--border);
                       vertical-align: top; }
  table.btn-table td.btn-name { font-family: ui-monospace,Menlo,monospace;
                                 color: var(--accent); white-space: nowrap;
                                 font-size: 12px; }
  .badge { display: inline-block; padding: 1px 7px; border-radius: 3px;
           font-size: 10px; font-weight: 600; text-transform: uppercase;
           letter-spacing: .3px; }
  .badge.sb { background: #fce4ec; color: #d62a55; }
  .badge.sub { background: #e7f5ff; color: #06c; }
  .badge.refresh { background: #f0fff4; color: var(--ok); }
  .badge.danger { background: #fff5f5; color: var(--danger); }
  .stat-row { display: grid; grid-template-columns: repeat(auto-fit,minmax(170px,1fr));
              gap: 10px; margin: 1rem 0; }
  .stat { background: var(--bg-card); border-radius: 8px; padding: 14px;
          text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,.06); }
  .stat .lbl { color: var(--text-faint); font-size: 12px;
               text-transform: uppercase; letter-spacing: .4px; }
  .stat .val { color: var(--accent); font-size: 26px; font-weight: 700;
               margin-top: 4px; font-family: ui-monospace,Menlo,monospace; }
  ol, ul { color: var(--text-soft); }
  .warn-box { background: #fff8e0; border-left: 4px solid var(--warn);
              padding: 12px 16px; border-radius: 6px; margin: 1rem 0;
              color: #856404; font-size: 14px; }
  .ok-box { background: #f0fff4; border-left: 4px solid var(--ok);
            padding: 12px 16px; border-radius: 6px; margin: 1rem 0;
            color: #2d6f4d; font-size: 14px; }
</style></head><body>
<div class="hero">
  <h1>📖 Weed-detection — User Manual</h1>
  <div class="sub">Dual-agent autonomous data collection + training pipeline · Bridges-2 cluster · MongoDB-backed · v3.0.89 (2026-06)</div>
</div>
<div class="nav">
  <a href="/">🏠 Dashboard</a>
  <a href="/manual">📖 Manual</a>
  <a href="/classes">📋 Classes</a>
  <a href="/slugs">📦 Slugs</a>
  <a href="/roboflow">📊 Roboflow</a>
  <a href="#status">↓ Status</a>
  <a href="#workflow">↓ Workflow</a>
  <a href="#buttons">↓ Buttons</a>
  <a href="#daily">↓ Daily</a>
</div>
<div class="container">

<h2 id="overview">1. The big picture</h2>
<div class="card">
<p>This framework is an <b>autonomous data-collection-and-training agent system</b>
targeting the <b>cottonweed-detection benchmark (cwd12)</b>.
Two agents collaborate via a shared dataset registry + Roboflow workspace:</p>

<div class="stat-row">
  <div class="stat"><div class="lbl">🤖 Agent 1</div><div class="val" style="font-size:18px">Data Collector</div></div>
  <div class="stat"><div class="lbl">🧠 Quality</div><div class="val" style="font-size:18px">DINOv2 Curator</div></div>
  <div class="stat"><div class="lbl">🎯 Auto-label</div><div class="val" style="font-size:18px">OWLv2</div></div>
  <div class="stat"><div class="lbl">🤖 Agent 2</div><div class="val" style="font-size:18px">Trainer (v1 coded)</div></div>
</div>

<p><b>Metric — two levels:</b> <i>interim baseline</i> = cwd12 holdout mAP50-95 ≥ <b>0.90</b>
(fixed 12-class benchmark, comparable to SOTA). <i>True target</i> = mAP50-95 ≥ 0.90 on the
<b>overall, all-species/all-domain, hand-verified, never-train test set</b> that grows as
collection matures. The dataset is the lever that lifts the overall number.</p>
</div>

<h2 id="status">1b. Current status (2026-06, honest)</h2>
<div class="card">
<p><b>✅ Built &amp; verified:</b></p>
<ul>
  <li><b>MongoDB backend</b> — cross-node, authenticated (SCRAM), live on the dashboard node.
      9 dataset slugs / 381 classes / 1 domain loaded. Dashboard <code>/classes</code> +
      <code>/slugs</code> read from Mongo; new harvest dual-writes to Mongo automatically.</li>
  <li><b>Multi-domain extensibility</b> (per Prof's "future flexibility") — every slug/class is
      scoped to a <code>domain</code>; "weed" is domain #1, a new agent (pest, crop-disease…) is an
      additive config entry, <b>no schema migration</b>. See <code>/api/domains</code>.</li>
  <li><b>Roboflow integration</b> — upload / folder mgmt / version gen / download-merge (pull
      labeled ground truth) all wired &amp; run.</li>
  <li><b>Roboflow→training closed loop is coded end-to-end</b> (<code>train_from_roboflow.py</code> +
      <code>run_v3_0_89_roboflow_loop.sh</code>): pull labeled data → train a real YOLO
      (class-remapped to canonical order) → eval on the cwd12 holdout (with stem-level leak
      guard) → report mAP. First real mAP run is pending cluster access.</li>
  <li><b>Honest per-action status</b> — buttons show real succeeded/running/failed (from sacct +
      logs), not just "launched". Holdout leak-protection verified (1,977 cwd12 stems).</li>
</ul>
<p><b>⚠️ Known gaps (being worked):</b></p>
<ul>
  <li><b>Four species reached the merged training set mislabelled before v3.60.0</b> — Purslane,
      Spotted spurge, Carpetweed and Ragweed (cwd12 ids 2-5, legacy labels Eclipta, Goosegrass,
      Morningglory, Nutsedge) are absent from cottonweed_sp8. Their cwd12 train boxes
      (639 / 636 / 613 / 581) are in the cottonweed_holdout copy, which the merge read through a
      stale four-name class list (0 of 3,113 boxes in the right slot). v3.60.0 maps that copy by
      its label ids; the fix applies from the next merge.</li>
  <li><b>~5,928 real weed-bbox vs a 50K target</b> (gap ~44K) — needs more harvesting biased to weeds.</li>
  <li><b>OWL auto-label</b> was over-proposing (~600 boxes/img, precision ≈0); fixed with NMS +
      per-image top-k (re-verification pending).</li>
  <li><b>First end-to-end training mAP</b> not yet produced (closed-loop coded, awaiting a clean
      cluster run).</li>
</ul>
</div>

<h2 id="workflow">2. The pipeline (8 stages)</h2>

<div class="pipeline">
  <div class="stage">
    <span class="num">stage 1</span>
    <h4>🌐 Discover</h4>
    <p class="desc">
      <span class="who bot">AGENT 1</span>
      Brain searches HuggingFace, Kaggle, GitHub, Roboflow Universe for new
      weed/crop datasets. Topic classifier filters out off-goal (disease,
      pest, tree, etc.) BEFORE downloading.
    </p>
    <div class="btns">Buttons: <code>brain_harvest</code> (configurable duration + strict mode), <code>refresh_registry</code></div>
  </div>
  <div class="arrow">↓</div>

  <div class="stage">
    <span class="num">stage 2</span>
    <h4>⬇️ Download</h4>
    <p class="desc">
      <span class="who bot">AGENT 1</span>
      Selected slugs downloaded to <code>datasets/&lt;slug&gt;/</code> on the cluster.
      Auto-classify topic + auto-detect any existing labels.
    </p>
    <div class="btns">Buttons: <code>download_known_slugs</code> (heavy)</div>
  </div>
  <div class="arrow">↓</div>

  <div class="stage">
    <span class="num">stage 3</span>
    <h4>🧹 Garbage audit</h4>
    <p class="desc">
      <span class="who bot">AGENT 1</span>
      Drop slugs with <code>&lt;100 labels</code> OR <code>classes=0</code>. Disk-first
      check (counts only .txt files with matching image stems + non-empty),
      so brain's fuzzy metadata can't cause false positives.
    </p>
    <div class="btns">Buttons: <code>audit_registry_garbage</code> (dry-run), <code>audit_registry_garbage_APPLY</code> (deletes files)</div>
  </div>
  <div class="arrow">↓</div>

  <div class="stage">
    <span class="num">stage 4</span>
    <h4>🔍 Bucket + classify</h4>
    <p class="desc">
      <span class="who bot">AGENT 1</span>
      Per-slug bucket assignment (A=detection-ready, B=class-only, C=unknown)
      + DINOv2-based CWD12 species routing.
    </p>
    <div class="btns">Buttons: <code>build_buckets</code>, <code>dinov2_route_classes</code>, <code>topic_backfill</code></div>
  </div>
  <div class="arrow">↓</div>

  <div class="stage">
    <span class="num">stage 5</span>
    <h4>🧠 DINOv2 quality filter</h4>
    <p class="desc">
      <span class="who bot">AGENT 1</span>
      Reference pool built from trusted bbox slugs (cwd12 family +
      weedsense + grass_weeds + ...). Score every new slug's mean cosine
      similarity. Below threshold → reject.
    </p>
    <div class="btns">Buttons: <code>dinov2_curate_registry</code> (4h GPU)</div>
  </div>
  <div class="arrow">↓</div>

  <div class="stage">
    <span class="num">stage 6</span>
    <h4>🎯 OWL auto-label</h4>
    <p class="desc">
      <span class="who bot">AGENT 1</span>
      Image-conditioned OWLv2 detection. Uses object_bank exemplars as
      visual queries → proposes bboxes on unlabeled targets. All proposals
      tagged <b>red</b> (= needs human approval).
    </p>
    <div class="btns">Buttons: <code>export_owl_exemplars</code>, <code>owl_preannotate_one</code> (sbatch GPU), <code>owl_upload_proposals</code></div>
  </div>
  <div class="arrow">↓</div>

  <div class="stage">
    <span class="num">stage 7</span>
    <h4>📡 Sync to Roboflow</h4>
    <p class="desc">
      <span class="who bot">AGENT 1</span>
      Upload (image + .txt YOLO labels) to <code>weed-crop-agent-dataset</code>
      project inside <code>weed_crop_agent_dataset</code> folder. Auto-skips
      garbage candidates. Folder placement is idempotent (PATCH /groups).
    </p>
    <div class="btns">Buttons: <code>sync_newest_slugs</code>, <code>roboflow_sync_cwd12_v1</code>, <code>roboflow_sync_agent_v1</code>, <code>roboflow_state_audit</code>, <code>roboflow_list_folders</code>, <code>roboflow_move_agent_to_folder</code>, <code>roboflow_generate_versions</code>, <code>roboflow_download_merge</code></div>
  </div>
  <div class="arrow">↓</div>

  <div class="stage">
    <span class="num">stage 8</span>
    <h4>👤 Human refinement</h4>
    <p class="desc">
      <span class="who h">HUMAN</span>
      Open Roboflow web UI. Red boxes → approve / correct. Approved boxes
      flip from red to green (= gold). The dashboard <code>/classes</code> page
      gives an alternative ✓/✗ approval flow with side-by-side originals.
    </p>
    <div class="btns">Dashboard pages: <code>/classes</code>, <code>/slugs</code></div>
  </div>
  <div class="arrow">↓ (FUTURE)</div>

  <div class="stage" style="border-left-color:#888;opacity:.85">
    <span class="num">stage 9</span>
    <h4>🚀 Agent 2: Trainer (future)</h4>
    <p class="desc">
      <span class="who bot" style="background:#f4f6fb;color:#888">AGENT 2</span>
      Pulls Roboflow Version of the curated agent project + cwd12
      benchmark. Fine-tunes YOLO/RF-DETR. Reports mAP back to dashboard.
      Targets ≥ 0.90 cwd12 mAP50-95.
    </p>
    <div class="btns">Not yet implemented. Planned: SBATCH script + new cluster_action.</div>
  </div>
</div>

<h2 id="buttons">3. Every dashboard button explained</h2>
<div class="card">
<p>21 cluster actions, grouped by phase. Click <code>/</code> to see them inline
with one-click triggers.</p>

<h3>Discovery + collection</h3>
<table class="btn-table">
  <tr><th>Button</th><th>Type</th><th>What it does</th></tr>
  <tr><td class="btn-name">brain_harvest</td><td><span class="badge sb">SBATCH 1-8h</span></td>
      <td>One round of dataset hunting on HF + Kaggle + GitHub + Roboflow.
          Form on dashboard: <b>time_h</b> (1/2/4/6h), <b>strict</b>
          (post-download quality gate: reject if labeled&lt;100 OR
          classes=0), <b>max_new</b> (cap per round).</td></tr>
  <tr><td class="btn-name">download_known_slugs</td><td><span class="badge sb danger">SBATCH heavy</span></td>
      <td>Bulk-download every <code>status=known</code> slug. Bandwidth-heavy.
          Rarely needed; brain_harvest covers the common case.</td></tr>
  <tr><td class="btn-name">refresh_registry</td><td><span class="badge refresh">refresh</span></td>
      <td>Wipe class-pool cache + reload registry index. Click after manual
          edits or to force re-fetch.</td></tr>
</table>

<h3>Quality + classification</h3>
<table class="btn-table">
  <tr><td class="btn-name">audit_registry_garbage</td><td><span class="badge sub">subprocess</span></td>
      <td>Dry-run scan: list slugs with labeled&lt;100 OR classes=0.
          Protects cwd12 baselines by default. Reports what would drop.</td></tr>
  <tr><td class="btn-name">audit_registry_garbage_APPLY</td><td><span class="badge sub danger">subprocess</span></td>
      <td>Actually drop the slugs the dry-run listed. Removes registry
          entries AND <code>rmtree</code>'s the downloaded files on disk.</td></tr>
  <tr><td class="btn-name">build_buckets</td><td><span class="badge sub">subprocess ~30s</span></td>
      <td>Audit each slug → A (detection-ready) / B (class-only) / C
          (unknown). Outputs <code>buckets.json</code>.</td></tr>
  <tr><td class="btn-name">topic_backfill</td><td><span class="badge sb">SBATCH 15min</span></td>
      <td>Ollama + topic classifier on slugs missing the topic_override
          field. Lets the harvest filter pre-reject off-goal slugs.</td></tr>
  <tr><td class="btn-name">dinov2_route_classes</td><td><span class="badge sb">SBATCH 1×V100 ~30min</span></td>
      <td>DINOv2 routes unknown bucket images to a CWD12 species via
          nearest-neighbor against the object_bank exemplars.</td></tr>
  <tr><td class="btn-name">dinov2_curate_registry</td><td><span class="badge sb">SBATCH 1×V100 ~4h</span></td>
      <td>Build DINOv2 reference pool from trusted bbox slugs, then score
          every registry slug. Ranked report at
          <code>results/framework/dinov2_curator/slug_scores.json</code>.</td></tr>
</table>

<h3>OWL auto-label</h3>
<table class="btn-table">
  <tr><td class="btn-name">export_owl_exemplars</td><td><span class="badge sub">subprocess ~3s</span></td>
      <td>Read object_bank/&lt;sp&gt;/* → write per-species exemplar JSON to
          <code>results/framework/owl_exemplars/&lt;sp&gt;.json</code>. Required
          before owl_preannotate.</td></tr>
  <tr><td class="btn-name">owl_preannotate_one</td><td><span class="badge sb">SBATCH 1×V100 ~10-30min</span></td>
      <td>OWLv2-large image-conditioned detection. Reads exemplars +
          target images, writes YOLO .txt labels marked
          <code>red conf=… src=owlv2</code> in
          <code>results/framework/owl_red_proposals_species/&lt;sp&gt;/</code>.</td></tr>
  <tr><td class="btn-name">owl_upload_proposals</td><td><span class="badge sub">subprocess ~5min</span></td>
      <td>Upload OWL-proposed (image, .txt) pairs to Roboflow tagged
          <code>batch=red</code> for human review.</td></tr>
</table>

<h3>Roboflow sync</h3>
<table class="btn-table">
  <tr><td class="btn-name">sync_newest_slugs</td><td><span class="badge sub">subprocess</span></td>
      <td>Iterate registry, upload any <code>status=downloaded</code> slug
          not yet <code>roboflow_synced</code>. Skips cwd12 baselines (frozen)
          + audit-garbage candidates + slug_verdicts.junk. After loop:
          place target project into the agent folder (idempotent PATCH).</td></tr>
  <tr><td class="btn-name">roboflow_sync_cwd12_v1</td><td><span class="badge sub">subprocess ~10min</span></td>
      <td>Upload the cwd12 frozen benchmark (598 images, 822 boxes,
          12 classes) to <code>cwd12-multiclass-v1</code>. Dedup-safe.</td></tr>
  <tr><td class="btn-name">roboflow_sync_agent_v1</td><td><span class="badge sub">subprocess ~10min</span></td>
      <td>Upload the same payload but to <code>weed-crop-agent-dataset</code>.
          Mostly for early testing; in steady state <code>sync_newest_slugs</code>
          replaces it.</td></tr>
  <tr><td class="btn-name">roboflow_state_audit</td><td><span class="badge sub">subprocess ~3s</span></td>
      <td>List every project in workspace + image / box / version counts.
          Writes <code>roboflow_state.json</code>.</td></tr>
  <tr><td class="btn-name">roboflow_generate_versions</td><td><span class="badge sub">subprocess ~30s</span></td>
      <td>Generate a Roboflow Version for the agent project (Public-tier
          generation can stall — paid tier is faster). Idempotent.</td></tr>
  <tr><td class="btn-name">roboflow_download_merge</td><td><span class="badge sub">subprocess ~5min</span></td>
      <td>Pull the latest Version back as YOLO zip, merge with cwd12 to
          form a unified multi-class training set. Requires a generated
          version.</td></tr>
  <tr><td class="btn-name">roboflow_list_folders</td><td><span class="badge sub">subprocess</span></td>
      <td>List all folders (groups) in workspace + their member projects.
          Verifies <code>weed-crop-agent-dataset</code> is inside
          <code>weed_crop_agent_dataset</code> folder.</td></tr>
  <tr><td class="btn-name">roboflow_move_agent_to_folder</td><td><span class="badge sub">subprocess</span></td>
      <td>PATCH the agent project into its folder. Idempotent — clicking
          when already in folder is a no-op (HTTP 204).</td></tr>
</table>

<h3>System</h3>
<table class="btn-table">
  <tr><td class="btn-name">restart_dashboard</td><td><span class="badge sb danger">restart_self</span></td>
      <td>Cancel + sbatch the dashboard server SLURM job. ~90s downtime,
          new tunnel URL minted. github.io tunnel_url.json auto-updates.
          Use sparingly — browser auth cache lost per restart.</td></tr>
</table>

<h3>Added since v3.0.72 (rounds, full-loop, training, all-sync)</h3>
<table class="btn-table">
  <tr><td class="btn-name">start_new_round</td><td><span class="badge sub">subprocess</span></td>
      <td>Begin a new harvest round v{N}→v{N+1} (creates the RF project; no data yet).</td></tr>
  <tr><td class="btn-name">harvest_full_round_e2e</td><td><span class="badge sb">sbatch 4h</span></td>
      <td>One-click round: bump round → harvest 4h → auto-sync survivors to the round's RF project.</td></tr>
  <tr><td class="btn-name">backfill_round_1</td><td><span class="badge sub">subprocess</span></td>
      <td>Stamp harvest_round=1 on pre-v3.0.74 slugs (idempotent).</td></tr>
  <tr><td class="btn-name">dinov2_filter_round_1</td><td><span class="badge sub">subprocess</span></td>
      <td>DINOv2-filter a round's unverified slugs → upload survivors as agent-v1-dinov2-v{X.Y}.</td></tr>
  <tr><td class="btn-name">sync_all_to_roboflow</td><td><span class="badge sub">subprocess</span></td>
      <td>Upload ALL slugs (incl. cwd12 baselines) to Roboflow for fast review.</td></tr>
  <tr><td class="btn-name">train_yolo_round_1</td><td><span class="badge sub">subprocess</span></td>
      <td>Send round-1 verified ✓ set to the trainer. NOTE: this button is still the
          v3.0.74 <b>placeholder stub</b>; the REAL training is the closed-loop
          <code>run_v3_0_89_roboflow_loop.sh</code> / <code>train_from_roboflow.py</code>
          (pull labeled RF data → train YOLO → eval cwd12 holdout → mAP).</td></tr>
</table>
<p style="color:#555"><b>Roboflow closed loop (top priority, professor-facing):</b> the real
training path is <code>train_from_roboflow.py</code> — pull human-labeled Roboflow ground truth →
train a real YOLO (classes remapped to canonical order) → eval on the cwd12 holdout with a
stem-level leak guard → report mAP50-95 + gap to 0.90. Run via
<code>run_v3_0_89_roboflow_loop.sh</code> (RF_DOWNLOAD=1).</p>

<p style="color:#555"><b>Storage:</b> the whole registry + classes + per-image metadata live in
<b>MongoDB</b> (cross-node, authenticated). The dashboard's 🗄️ card shows whether it's serving
from Mongo (🟢) or the JSON fallback. <code>/api/domains</code> lists collection-agent domains.</p>
</div>

<h2 id="daily">4. Recommended daily workflow</h2>
<div class="card">
<ol>
  <li><b>Morning</b>: Open <a href="/">🏠 dashboard</a> → check the live banner + the "Recent agent task runs" panel for overnight progress.</li>
  <li><b>Harvest</b>: Click <code>brain_harvest</code> with <b>strict ON</b>, <b>4h</b> duration. Walk away for a few hours.</li>
  <li><b>Check results</b>: when SBATCH brain_harvest job completes, return. Look at the stat-row TOTAL IMAGES — should have grown.</li>
  <li><b>Audit</b>: click <code>audit_registry_garbage</code> (dry-run first). Read the result. If happy → click <code>audit_registry_garbage_APPLY</code> to delete garbage.</li>
  <li><b>Quality score</b>: click <code>dinov2_curate_registry</code> for a fresh quality ranking (4h GPU; can run overnight).</li>
  <li><b>Sync to Roboflow</b>: click <code>sync_newest_slugs</code> → uploads survivors to the agent folder.</li>
  <li><b>Refine</b>: open Roboflow → <code>weed-crop-agent-dataset</code> project → annotate red boxes. Approve good ones (they flip green).</li>
  <li><b>Auto-label more</b>: for the next batch of unlabeled, click <code>export_owl_exemplars</code> then <code>owl_preannotate_one</code> then <code>owl_upload_proposals</code>.</li>
  <li><b>Repeat</b> until you have enough labeled data per species for Agent 2 to train.</li>
</ol>

<div class="ok-box"><b>📊 Watch the dashboard stats</b> while the loop runs —
the SLURM queue, Roboflow workspace panel, and CWD12 species snapshot all
auto-refresh.</div>
</div>

<h2 id="trouble">5. Troubleshooting</h2>
<div class="card">
<h3>"Cluster unreachable: TypeError: Failed to fetch"</h3>
<p>Fixed in v3.0.71.7 (CORS preflight). If you still see this, the
dashboard SLURM job may have just restarted — wait 90s and refresh.</p>

<h3>"Wrong password" after typing in github.io prompt</h3>
<p>Most common cause: trailing whitespace on copy-paste. The v3.0.71.5 page
strips whitespace automatically. If still rejected, verify the exact
characters match what's in <code>/jet/home/byler/.dashpass</code>.</p>

<h3>"5 wrong → IP locked 1h"</h3>
<p>Per-IP rate limit. Wait 1 hour OR restart the dashboard
(<code>restart_dashboard</code>) which clears the in-memory counter.</p>

<h3>Tunnel URL changed</h3>
<p>Quick cloudflared tunnels rotate per SLURM restart. The stable
github.io URL <code>harry567566.github.io/weed-dashboard/</code> reads
<code>tunnel_url.json</code> and redirects to the current URL. Always
bookmark the github.io URL, never the raw trycloudflare one.</p>

<h3>A button POSTs but the subprocess fails</h3>
<p>Click into the dashboard's recent agent task runs (📜 icon) to read the
log file for the action. Common issues: wrong path in argv (registry's
local_path != the path I assumed), missing exemplars, Roboflow API rate
limit.</p>
</div>

<div style="text-align:center;color:#999;font-size:12px;margin-top:3rem">
  v3.0.72 · 2026-06-01 · <a href="/" style="color:var(--accent)">back to dashboard</a>
</div>
</div>
</body></html>'''
    return HTMLResponse(html)


# ===========================================================================
# v3.0.74 (2026-06-01) — Round tracking + /rounds review UI
# ===========================================================================

@app.get("/api/rounds_state")
def api_rounds_state():
    """Return registry's round tracking: current_round + per-round slug list
    + per-slug class info + Other-bucket detection. Used by /rounds UI."""
    try:
        from weed_optimizer_framework.tools.rounds import status
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)})
    s = status()
    # Enrich per_round_slugs with each slug's class_names + verdict state
    try:
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
    except Exception:
        reg = {"datasets": {}}
    ds = reg.get("datasets", {}) or {}

    # Load existing slug + class verdicts
    sv = _slug_verdict_state()  # {slug: latest_verdict}
    # exemplar verdicts are per-image; we summarize per-class
    cv = {}  # {slug: {class: count_verified}}
    try:
        ev_path = REPO / "results" / "framework" / "exemplar_verdicts.jsonl"
        if ev_path.exists():
            for line in ev_path.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    e = json.loads(line)
                    sl = e.get("slug") or e.get("source_slug")
                    cl = e.get("class") or e.get("cls")
                    v = e.get("verdict")
                    if sl and cl and v == "exemplar":
                        cv.setdefault(sl, {}).setdefault(cl, 0)
                        cv[sl][cl] += 1
                except Exception:
                    continue
    except Exception:
        pass

    # v3.0.76.1: include EMPTY rounds too. The /rounds JS iterates `rounds`
    # and didn't show round 2/3 when they were just-created with 0 slugs —
    # user couldn't tell start_new_round had worked. Union of rounds_meta
    # keys and per_round_slugs ensures every round announced via
    # start_new_round shows up immediately.
    all_round_keys = set(s["per_round_slugs"].keys()) | set(
        str(k) for k in (s.get("rounds_meta") or {}).keys())
    enriched = {}
    for round_num in all_round_keys:
        slugs = s["per_round_slugs"].get(round_num, [])
        enriched[round_num] = []
        for slug in slugs:
            info = ds.get(slug, {})
            cn = info.get("class_names") or []
            # Detect "Other" bucket — numeric-only or empty class_names
            is_other = (
                len(cn) == 0
                or all(str(x).isdigit() for x in cn if x is not None)
            )
            enriched[round_num].append({
                "slug": slug,
                "local_images": info.get("local_images", 0),
                "source": info.get("source", "?"),
                "class_names": cn,
                "is_other": is_other,
                "slug_verdict": sv.get(slug),
                "class_verdicts": cv.get(slug, {}),
                "roboflow_synced": info.get("roboflow_synced", False),
            })
    return JSONResponse({
        "ok": True,
        "current_round": s["current_round"],
        "rounds_meta": s["rounds_meta"],
        "per_round_counts": s["per_round_counts"],
        "rounds": enriched,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })


@app.get("/rounds", response_class=HTMLResponse)
def rounds_page():
    """v3.0.74 — per-round review hub.

    User vision: each harvest round = a versioned snapshot. Show every slug
    in the round grouped by:
      • Has class names + bbox → 'Categorized'
      • Has class names only (digits or empty) → 'Other' bucket
      • Garbage slug (slug_verdict=junk) → already filtered out

    For each class within a slug: ✓ / ✗ / 🔄 (manual relabel).
    Click anywhere → AJAX POST verdict, panel updates immediately."""
    html = '''<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>🔄 Rounds — review per harvest version</title>
<style>
  body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
       color:#1a1a1d;background:linear-gradient(180deg,#f6f8fb 0%,#e9eef6 100%);
       margin:0;padding:0;min-height:100vh}
  .hero{background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%);
        color:#fff;padding:1.6rem 2rem 1.4rem;box-shadow:0 4px 30px rgba(0,0,0,.15)}
  .hero h1{margin:0;font-size:1.55rem;font-weight:700}
  .hero .sub{color:#9aa5b8;margin-top:.3rem;font-size:.9rem}
  .nav{background:#fff;border-bottom:1px solid #e2e8f0;padding:.7rem 1rem;
       display:flex;gap:14px;justify-content:center;flex-wrap:wrap}
  .nav a{color:#0e7c66;text-decoration:none;padding:4px 12px;
         border-radius:18px;border:1px solid #e2e8f0;font-size:13px;
         transition:all .15s;background:#fff}
  .nav a:hover{background:#0e7c66;color:#fff;transform:translateY(-1px)}
  .container{max-width:1200px;margin:0 auto;padding:1.5rem 1rem 4rem}
  .round-card{background:#fff;border-radius:14px;padding:1.2rem 1.5rem;
              margin:1rem 0;box-shadow:0 2px 8px rgba(15,23,42,.05),
              0 1px 3px rgba(15,23,42,.04);border:1px solid #f0f4f8}
  .round-card.current{border-left:4px solid #0e7c66;background:linear-gradient(180deg,#fff 0%,#f4faf8 100%)}
  .round-header{display:flex;align-items:center;justify-content:space-between;
                margin-bottom:1rem;border-bottom:1px solid #f0f4f8;padding-bottom:.6rem}
  .round-header h2{margin:0;font-size:1.2rem;color:#0f172a}
  .round-meta{font-size:.8rem;color:#888}
  .badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:11px;
         font-weight:600;background:#eef4ff;color:#0e7c66;margin-left:.4rem}
  .badge.cur{background:#0e7c66;color:#fff}
  .slug-row{background:#f7f9fc;border:1px solid #e8eef5;border-radius:8px;
            padding:10px 14px;margin:.5rem 0;display:grid;
            grid-template-columns:1fr auto auto;gap:10px;align-items:start}
  .slug-row.other{background:linear-gradient(135deg,#fff8e0,#fef3c7);
                  border-color:#fbbf24}
  .slug-row.junk{opacity:.5;background:#fef2f2;text-decoration:line-through}
  /* v3.0.76.1: visual feedback for kept slugs */
  .slug-row.kept{background:linear-gradient(135deg,#f0fff4,#dcfce7);
                 border-color:#22c55e;border-left:4px solid #0e7c66}
  .slug-row.kept .slug-name::before{content:"✓ ";color:#0e7c66;font-weight:700}
  .slug-name{font-weight:600;color:#0f172a;font-size:14px}
  .slug-name code{background:#fff;padding:.1rem .35rem;border-radius:3px;
                  font-family:ui-monospace,Menlo,monospace;font-size:11px;
                  color:#0e7c66}
  .slug-meta{font-size:11px;color:#888;margin-top:3px}
  .classes-list{margin-top:6px;display:flex;flex-wrap:wrap;gap:6px}
  .cls-chip{background:#fff;border:1px solid #d8e2eb;border-radius:14px;
            padding:3px 10px;font-size:11px;color:#444;
            display:inline-flex;align-items:center;gap:4px;cursor:pointer;
            transition:all .12s}
  .cls-chip:hover{background:#eef4ff;border-color:#0e7c66}
  .cls-chip.ok{background:linear-gradient(135deg,#f0fff4,#dcfce7);
               border-color:#22c55e;color:#0e7c66;font-weight:600}
  .cls-chip.ok::before{content:"✓ "}
  .cls-chip.bad{background:linear-gradient(135deg,#fee,#fecaca);
                border-color:#c44;color:#c44}
  .cls-chip.bad::before{content:"✗ "}
  .cls-chip.uncategorized{background:#fff8e0;border-color:#fbbf24;color:#c70}
  .cls-chip.uncategorized::before{content:"🔶 "}
  .actions{display:flex;flex-direction:column;gap:4px;align-items:flex-end}
  button.act{background:#fff;border:1px solid #d8e2eb;border-radius:6px;
             padding:3px 10px;font-size:11px;cursor:pointer;font-family:inherit}
  button.act.ok{background:#22c55e;color:#fff;border-color:#22c55e}
  button.act.bad{background:#c44;color:#fff;border-color:#c44}
  button.act:hover{transform:translateY(-1px);box-shadow:0 2px 6px rgba(0,0,0,.1)}
  .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
         gap:10px;margin:1rem 0}
  .stat{background:#fff;border-radius:8px;padding:10px 14px;
        box-shadow:0 1px 3px rgba(0,0,0,.05);text-align:center}
  .stat .lbl{font-size:10px;color:#888;text-transform:uppercase;letter-spacing:.4px}
  .stat .val{font-size:22px;font-weight:700;color:#0f172a;
             font-family:ui-monospace,Menlo,monospace}
  .rev-thumbs{display:flex;gap:6px;margin-top:8px;flex-wrap:wrap;align-items:center}
  .rev-thumbs img{width:84px;height:64px;object-fit:cover;border-radius:5px;
        border:1px solid #d7dde6;background:#eef1f5;cursor:zoom-in;transition:transform .12s}
  .rev-thumbs img:hover{transform:scale(1.04);border-color:#0e7c66}
  .rev-thumbs .th-load,.rev-thumbs .th-empty{font-size:11px;color:#94a3b8}
  .act.view{background:#0e7c66;color:#fff;border-color:#0e7c66;text-decoration:none;
        display:inline-block}
  .toast{position:fixed;bottom:20px;right:20px;background:#0e7c66;color:#fff;
         padding:10px 16px;border-radius:8px;font-size:13px;display:none;
         box-shadow:0 4px 12px rgba(14,124,102,.3);z-index:100}
  .toast.show{display:block;animation:slidein .2s ease-out}
  @keyframes slidein{from{transform:translateY(20px);opacity:0}to{transform:none;opacity:1}}
</style></head><body>
<div style="padding:10px 16px;background:#0b1220"><a href="/agent/weed" style="display:inline-block;text-decoration:none;background:#1e293b;color:#93c5fd;font-weight:600;font-size:13px;padding:7px 13px;border-radius:8px">&larr; Mission Control</a></div>
<div class="hero">
  <h1>🔄 Harvest Rounds — version-by-version review</h1>
  <div class="sub">Each round = a snapshot of what the agent collected. Click ✓/✗ on each class to flag for DINOv2.</div>
</div>
<div class="nav">
  <a href="/">🏠 Dashboard</a>
  <a href="/manual">📖 Manual</a>
  <a href="/rounds" style="background:#0e7c66;color:#fff">🔄 Rounds</a>
  <a href="/classes">📋 Classes</a>
  <a href="/slugs">📦 Slugs</a>
  <a href="/roboflow">📊 Roboflow</a>
</div>
<div class="container">
  <div style="background:linear-gradient(135deg,#dbeafe,#bfdbfe);border-left:4px solid #1d4ed8;
              padding:.9rem 1.2rem;border-radius:8px;margin-bottom:1rem;font-size:13px;color:#1e3a8a">
    <strong>💡 Workflow:</strong> harvest → sync to Roboflow → <b>review HERE</b>.
    Each slug now shows an inline <b>boxed preview</b> (YOLO boxes drawn server-side);
    click a thumb or <strong style="background:#fff;padding:.1rem .4rem;border-radius:3px;color:#0e7c66">🖼️ View all images + boxes</strong>
    for the full boxed gallery, judge quality, then <b>✓ keep / ✗ junk</b> right here — no need to
    leave for Roboflow. (📡 Roboflow ↗ still available for the web labeler / faster CDN.)
  </div>
  <div class="stats" id="stats">loading…</div>
  <div id="rounds-content">loading…</div>
</div>
<div class="toast" id="toast">saved</div>
<script>
function toast(msg){const t=document.getElementById('toast');t.textContent=msg;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),1500)}

async function loadRounds(){
  const r = await fetch('/api/rounds_state', {credentials:'include'});
  const d = await r.json();
  if(!d.ok){document.getElementById('rounds-content').innerHTML = 'err: '+(d.error||'?');return}
  const cur = d.current_round;
  // Stats row
  const totalSlugs = Object.values(d.per_round_counts||{}).reduce((a,b)=>a+b,0);
  const totalRounds = Object.keys(d.rounds||{}).length;
  let other = 0, categorized = 0;
  for(const r of Object.values(d.rounds||{}))
    for(const s of r){ if(s.is_other) other++; else categorized++; }
  document.getElementById('stats').innerHTML = `
    <div class="stat"><div class="lbl">Current Round</div><div class="val">v${cur}</div></div>
    <div class="stat"><div class="lbl">Total Rounds</div><div class="val">${totalRounds}</div></div>
    <div class="stat"><div class="lbl">Total Slugs</div><div class="val">${totalSlugs}</div></div>
    <div class="stat"><div class="lbl">Categorized</div><div class="val" style="color:#0e7c66">${categorized}</div></div>
    <div class="stat"><div class="lbl">🔶 Other</div><div class="val" style="color:#c70">${other}</div></div>
  `;
  // Render rounds, newest first
  const sorted = Object.keys(d.rounds||{}).map(Number).sort((a,b)=>b-a);
  let html = '';
  for(const rn of sorted){
    const slugs = d.rounds[rn] || [];
    const meta = (d.rounds_meta||{})[String(rn)] || {};
    const isCur = (rn === cur);
    // v3.0.76: each round → its own RF project (round 1 legacy name)
    const projName = (rn === 1) ? 'weed-crop-agent-dataset' : ('weed-crop-agent-v' + rn);
    const projUrl = `https://app.roboflow.com/a-test-of-will/${projName}/browse`;
    html += `<div class="round-card${isCur?' current':''}">
      <div class="round-header">
        <h2>Round v${rn}${isCur?' <span class="badge cur">CURRENT</span>':''}
          <a href="${projUrl}" target="_blank" style="font-size:.7em;color:#0e7c66;text-decoration:none;margin-left:.6rem;font-weight:500">
            📡 ${projName} ↗
          </a>
        </h2>
        <div class="round-meta">started: ${meta.started_at||'?'} · ${slugs.length} slugs · RF project: <code style="background:#f4f6fb;padding:.05rem .3rem;border-radius:3px">${projName}</code></div>
        ${(function(){
          const tr = meta.train_results || {};
          const m = (tr.map50_95!=null?tr.map50_95:(tr['mAP50-95']!=null?tr['mAP50-95']:meta.map50_95));
          const subv = meta.dinov2_subversions || [];
          let trainTxt;
          if(meta.trained){
            trainTxt = '<span style="color:#0e7c66;font-weight:600">✅ trained</span>';
            if(m!=null){
              trainTxt += ' · cwd12 mAP50-95 <b>'+m+'</b>';
              // research goal is locked at >= 0.90 — always show the gap
              const gap = (tr.gap_to_0_90!=null)?tr.gap_to_0_90:Math.round((0.90-m)*1e4)/1e4;
              if(gap>0) trainTxt += ' <span style="color:#dc2626">(gap to 0.90: '+gap.toFixed(4)+')</span>';
              else trainTxt += ' <span style="color:#16a34a">(✓ goal met)</span>';
              const parts=[];
              if(tr.cwd12_test_map50_95!=null) parts.push('test '+tr.cwd12_test_map50_95);
              if(tr.cwd12_valid_map50_95!=null) parts.push('valid '+tr.cwd12_valid_map50_95);
              if(parts.length) trainTxt += ' <span style="color:#64748b;font-size:.9em">['+parts.join(' · ')+']</span>';
              if(tr.model_label) trainTxt += ' <span style="color:#94a3b8;font-size:.9em">'+tr.model_label+'</span>';
            } else { trainTxt += ' · mAP pending'; }
            if(meta.trained_at) trainTxt += ' <span style="color:#94a3b8;font-size:.85em">@ '+meta.trained_at+'</span>';
          } else {
            trainTxt = '<span style="color:#94a3b8">⚪ not trained yet</span>';
          }
          const dinoTxt = subv.length ? (' · DINOv2: '+subv.join(', ')) : '';
          return '<div class="round-meta">Results: '+trainTxt+dinoTxt+'</div>';
        })()}
      </div>`;
    if(slugs.length === 0){
      html += '<div style="color:#888;font-size:13px">no slugs in this round yet — fire brain_harvest from the dashboard</div>';
    } else {
      // Sort: categorized first, then 🔶 Other
      slugs.sort((a,b)=> (a.is_other?1:0) - (b.is_other?1:0));
      for(const s of slugs){
        const cls_other = s.is_other ? ' other' : '';
        const cls_junk = (s.slug_verdict === 'junk') ? ' junk' : '';
        // v3.0.76.1: add visual kept styling so user sees ✓ flag immediately
        const cls_kept = (s.slug_verdict === 'keep') ? ' kept' : '';
        // v3.0.76: each round = its own Roboflow project, NOT batch tags.
        // Round 1 = legacy 'weed-crop-agent-dataset', round 2+ = 'weed-crop-agent-v{N}'.
        const projName = (rn === 1) ? 'weed-crop-agent-dataset' : ('weed-crop-agent-v' + rn);
        const rfBatchUrl = s.roboflow_synced
          ? `https://app.roboflow.com/a-test-of-will/${projName}/browse?queryText=tag%3A${encodeURIComponent(s.slug)}`
          : null;
        html += `<div class="slug-row${cls_other}${cls_junk}${cls_kept}">
          <div>
            <div class="slug-name">${s.is_other?'🔶 ':''}<code>${s.slug}</code></div>
            <div class="slug-meta">${s.local_images.toLocaleString()} imgs · ${s.source} ·
              ${s.roboflow_synced
                ? '<a href="'+rfBatchUrl+'" target="_blank" style="color:#0e7c66;font-weight:600">📡 on Roboflow ↗</a>'
                : '<span style="color:#c70">⚠ NOT on Roboflow yet — click sync_all_to_roboflow on dashboard</span>'
              }
            </div>
            <div class="classes-list">`;
        if(s.class_names && s.class_names.length){
          for(const cn of s.class_names){
            const verified = (s.class_verdicts||{})[cn] || 0;
            const cls = verified>0 ? 'ok' : '';
            html += `<span class="cls-chip ${cls}" title="${verified} verified" onclick="markClass('${s.slug}','${cn}','exemplar')">${cn}${verified>0?' ('+verified+')':''}</span>`;
          }
        } else {
          html += '<span class="cls-chip uncategorized">no class_names — needs manual labeling in Roboflow</span>';
        }
        html += `</div>
            <div class="rev-thumbs" id="th_${s.slug}" data-slug="${s.slug}"><span class="th-load">🖼️ Loading boxed previews…</span></div>
          </div>
          <div class="actions">
            <a class="act view" href="/gallery/${encodeURIComponent(s.slug)}" target="_blank">🖼️ View all images + boxes</a>
            <button class="act ok" onclick="markSlug('${s.slug}','keep')">✓ keep slug</button>
            <button class="act bad" onclick="markSlug('${s.slug}','junk')">✗ junk slug</button>
            ${s.roboflow_synced
              ? `<button class="act" onclick="window.open('${rfBatchUrl}','_blank')" style="background:#0e7c66;color:#fff;border-color:#0e7c66">📡 Roboflow ↗</button>`
              : `<button class="act" disabled title="Not synced yet" style="opacity:.5">⚠ Not synced</button>`}
          </div>
          <div></div>
        </div>`;
      }
    }
    html += '</div>';
  }
  document.getElementById('rounds-content').innerHTML = html || '<div class="round-card">no rounds yet — fire brain_harvest from the dashboard</div>';
  loadThumbs();
}

// v3.0.99: inline boxed-thumbnail preview per slug, so the human can VISUALLY
// review each round's images (with bboxes) WITHOUT leaving for Roboflow. Thumbs
// come from /api/sample (server renders YOLO boxes); cached so the 30s refresh
// doesn't refetch. Click a thumb → full boxed gallery /gallery/{slug}.
const thumbCache = {};
async function loadThumbs(){
  const boxes = document.querySelectorAll('.rev-thumbs[data-slug]');
  for(const box of boxes){
    const slug = box.dataset.slug;
    try{
      let files = thumbCache[slug];
      if(files === undefined){
        const r = await fetch('/api/slug/'+encodeURIComponent(slug)+'/samples?n=4', {credentials:'include'});
        const d = await r.json();
        files = d.samples || [];
        thumbCache[slug] = files;
      }
      if(!files.length){ box.innerHTML = '<span class="th-empty">— no local images —</span>'; continue; }
      box.innerHTML = files.map(f =>
        '<a href="/gallery/'+encodeURIComponent(slug)+'" target="_blank" title="'+f+' — click for full boxed gallery">'+
        '<img loading="lazy" src="/api/sample/'+encodeURIComponent(slug)+'/'+encodeURIComponent(f)+'"/></a>'
      ).join('');
    }catch(e){ box.innerHTML = '<span class="th-empty">preview failed</span>'; }
  }
}

// v3.0.75.1 (2026-06-01): real-test caught both AJAX calls were broken.
//   - slug_verdict endpoint is POST /api/slug_verdict/{slug} (path param)
//     with JSON body {verdict, note}. NOT query string ?slug=...&verdict=...
//   - exemplar endpoint requires 'img' (not 'image') as the key.
// Bugs found by curl-testing my own page and getting 404.
async function markSlug(slug, verdict){
  const note = verdict==='junk' ? (prompt('Reason (optional, why junk?)', '') || '') : '';
  if(verdict==='junk' && note === null) return;
  try {
    const r = await fetch('/api/slug_verdict/' + encodeURIComponent(slug), {
      method:'POST', credentials:'include',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({verdict: verdict, note: note}),
    });
    if(r.ok){ toast('✓ saved: '+slug+' → '+verdict); loadRounds(); }
    else { const t = await r.text(); toast('err HTTP '+r.status+': '+t.slice(0,80)); }
  } catch(e){ toast('err: '+e) }
}

async function markClass(slug, cls, verdict){
  try {
    const r = await fetch('/api/exemplar/' + encodeURIComponent(cls), {
      method:'POST', credentials:'include',
      headers:{'Content-Type':'application/json'},
      // Server requires 'img' key (NOT 'image'), and 'verdict' in
      // (exemplar|bad|rebox|clear). Img is a path/identifier; we use
      // the slug as a stable identifier for round-level flags.
      body: JSON.stringify({img: 'rounds:'+slug+':'+cls, verdict: verdict}),
    });
    if(r.ok){ toast('✓ saved: '+slug+'/'+cls+' → '+verdict); loadRounds(); }
    else { const t = await r.text(); toast('err HTTP '+r.status+': '+t.slice(0,80)); }
  } catch(e){ toast('err: '+e) }
}

loadRounds();
setInterval(loadRounds, 30000);  // 30s auto-refresh
</script>
</body></html>'''
    return HTMLResponse(html)


# --------------------------------------------------------------------------- #
# v3.20.0 — robot live ingest (/api/robot/* + /robot/live): the platform half of
# the 241robot cloud uplink (contract: 241robot docs/CLOUD_UPLINK_PLAN.md rev 1.1).
# Kept in its own module; the monolith's helpers are injected explicitly so the
# module has no import-time dependency back into this file.
# --------------------------------------------------------------------------- #
try:
    from . import robot_ingest as _robot_ingest
    _robot_ingest.mount(app, {
        "repo": REPO,
        "log": log,
        "actor": _actor_from_request,
        "append_manual_upload": _append_manual_upload,
        "read_manual_uploads": _read_manual_uploads,
        "current_round": _registry_current_round,
    })
    log.info("[robot] live ingest mounted (/api/robot/*, /robot/live)")
except Exception as _e:
    log.error(f"[robot] ingest module failed to mount: {_e}")

# v3.22.0 — platform-relayed robot driving (uplink contract P6/§8.2): an approved
# user drives the robot console through /drive/<robot>/* (HTTP and WebSocket) — the
# platform (a tailnet member) proxies to the robot's tailnet address; viewers install
# nothing. Who may drive: ~/.drive_access.json (see robot_proxy).
try:
    from . import robot_proxy as _robot_proxy
    _robot_proxy.mount(app, {"log": log, "session_user": _session_user,
                             "api_key": _check_api_key})
    log.info("[drive] robot console proxy mounted (/drive/*)")
except Exception as _e:
    log.error(f"[drive] proxy module failed to mount: {_e}")

# v3.24.0 — weed detection service (SUPERWEED_PLAN S6): the campaign's own model,
# applied to the frames the robots are streaming right now. Closes the loop from
# collection through training back to the robot that collected the data.
try:
    from . import weed_detect as _weed_detect
    _weed_detect.mount(app, {
        "log": log,
        "actor": _actor_from_request,
        "latest_frame": _robot_ingest.latest_frame_bytes,
    })
    log.info("[detect] weed detection service mounted (/api/detect/*)")
except Exception as _e:
    log.error(f"[detect] service failed to mount: {_e}")

# v3.22.9 — unattended round scheduler (SUPERWEED_PLAN S4): per-project continuous
# collect→filter→train→eval cycling over the rounds ledger, disabled by default,
# admin-toggled, stop-loss guarded. The project page's compounding chart reads the
# same ledger the scheduler writes.
try:
    from . import round_scheduler as _round_scheduler
    from . import db as _rs_db
    _round_scheduler.mount(app, {
        "log": log,
        "db": _rs_db,
        "actor": _actor_from_request,
        "is_admin": _is_admin,
        "record_step": _rs_db.record_round_step,
        "slurm": _slurm,
        "slurm_sh": (lambda s, timeout=60: _slurm(["bash", "-lc", s], timeout)),
        # v3.25.0: the loop was the only thing on the platform that could start a
        # GPU job without leaving a row in cluster_actions.jsonl, so the history
        # panel and every audit built on it under-reported its spend entirely.
        "log_action": _log_action,
        # The tick heartbeat must land where the alarm reads it. Both sides
        # resolve a repo root of their own otherwise, and a disagreement would
        # read as a permanently dead scheduler.
        "repo": str(REPO),
    })
    log.info("[rounds] scheduler mounted (disabled by default; /api/rounds/scheduler)")
except Exception as _e:
    log.error(f"[rounds] scheduler failed to mount: {_e}")

# v3.24.3 — sync freshness alarm. The heartbeat this reads is written by
# deploy/sync_from_cluster.sh; the verdict is driven by the AGE of the last
# successful run, so a wedged, killed, crashed or never-scheduled sync all
# surface identically instead of looking like silence.
try:
    from . import sync_health as _sync_health
    _sync_health.mount(app, {"log": log, "repo": str(REPO)})
    log.info("[health] sync freshness alarm mounted (/api/health/sync)")
except Exception as _e:
    log.error(f"[health] sync alarm failed to mount: {_e}")

# v3.25.0 — round-scheduler liveness alarm. Reads the tick heartbeat the
# scheduler writes to results/framework/scheduler_status.json, so a stop-loss
# pause, a dead scheduler thread and a dead process all surface as the same red
# banner instead of as six quiet days.
try:
    from .brain import scheduler_health as _sched_health
    _sched_health.mount(app, {"log": log, "repo": str(REPO)})
    log.info("[health] scheduler alarm mounted (/api/health/scheduler)")
except Exception as _e:
    log.error(f"[health] scheduler alarm failed to mount: {_e}")

# v3.56.0 — supervision-layer alarm. scheduler_health answers "is the loop
# running"; this answers "is the layer that watches it in a state whose output
# may be reported", which is the question nobody could answer while nine reviews
# came off the lab's 3060 looking entirely correct on disk.
try:
    from .brain import supervision_health as _sup_health
    _sup_health.mount(app, {"log": log, "repo": str(REPO)})
    log.info("[health] supervision alarm mounted (/api/health/supervision)")
except Exception as _e:
    log.error(f"[health] supervision alarm failed to mount: {_e}")

# v3.31.0 — read-only HTTP surface over the supervision layer. Every part of it
# has to be readable from the platform itself, by a person with a browser and no
# agent session anywhere in the picture; a layer whose state is only visible from
# a terminal is a private tool with a web page next to it. Writes deliberately do
# not live here: corrections go through the single-writer channel and actions
# through the policy gate in api_cluster_action.
try:
    from .brain import api as _brain_api
    from . import db as _brain_api_db          # not a module-level name here
    _brain_api.mount(app, {"log": log, "repo": str(REPO), "db": _brain_api_db,
                           # The approval route identifies the person from the
                           # signed session and checks they manage this agent;
                           # without these hooks it refuses rather than
                           # recording a decision with no author.
                           "actor_of": _actor_from_request,
                           "can_manage": lambda actor, dom: _is_admin(actor)
                                                            or _can_use_cluster(actor),
                           "log_action": _log_action})
    log.info("[brain] supervision API mounted (/api/brain/{domain}/...)")
except Exception as _e:
    log.error(f"[brain] supervision API failed to mount: {_e}")

# v3.61.0 — the INC campaign surface (docs/INC_AUTOPILOT.md (e)): the /inc page,
# lab-local reads of what the campaign ticker (inc_autopilot/campaign.py, run by
# the round scheduler) records (no ssh per request), the admin campaign settings
# through campaign.configure / pause / set_goal, and manual actions, which go
# through inc_autopilot.executor as the signed-in person. /api/health/inc is the
# alarm. The ticker writes under model.LAB_REPO; the page says so when REPO is
# another tree.
try:
    from . import inc_dashboard as _inc_dashboard
    from . import db as _inc_db
    _inc_dashboard.mount(app, {
        "log": log, "repo": str(REPO), "db": _inc_db,
        # Identity comes from the session / key / Basic login, never the body,
        # and not from the X-User header either: these routes execute R3,
        # grant autonomy and pause in a person's name.
        "actor_of": lambda request: _actor_from_request(request, trust_x_user=False),
        "is_admin": _is_admin,
        "can_use_cluster": _can_use_cluster,
        # The executor's one batched remote call per request; reads never get it.
        "slurm_sh": (lambda s, timeout=60: _slurm(["bash", "-lc", s], timeout)),
        "log_action": _log_action,
    })
    log.info("[inc] campaign page mounted (/inc, /api/inc/*, /api/health/inc)")
except Exception as _e:
    log.error(f"[inc] campaign page failed to mount: {_e}")
