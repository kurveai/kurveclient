"""Kurve browser login and authenticated API requests."""

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests

from .app import browser_code
from ._device import authorize

DEMO = "https://demo.kurve.ai"
API_BASE = os.getenv("KURVE_API_ENDPOINT", DEMO).rstrip("/")
TIMEOUT = (5, 45)
# Hosted kernels get only an expiring SDK token, scoped to the current process and server.
_device_sessions = {}


def _config():
    origin = urlsplit(API_BASE)
    if (
        not origin.hostname
        or origin.username
        or origin.password
        or origin.query
        or origin.fragment
    ):
        raise ValueError("Set KURVE_API_ENDPOINT to the base URL of the Kurve server.")
    local = origin.hostname in {"127.0.0.1", "localhost", "::1"}
    if origin.scheme != "https" and not (local and origin.scheme == "http"):
        raise ValueError("Use HTTPS for remote Kurve servers.")
    # Existing installations use config.json for demo. Never forward those
    # credentials to an endpoint selected for a different deployment.
    filename = (
        "config.json"
        if API_BASE == DEMO
        else hashlib.sha256(API_BASE.encode()).hexdigest() + ".json"
    )
    return Path.home() / ".kurve" / filename


def _load_tokens():
    path = _config()
    if not path.is_file():
        raise RuntimeError("Call kurveclient.login() first.")
    tokens = json.loads(path.read_text())
    if not all(tokens.get(key) for key in ("access_token", "refresh_token")):
        raise RuntimeError("Incomplete Kurve credentials.")
    return tokens


def _save_tokens(tokens):
    path = _config()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(tokens, tmp)
    os.replace(tmp.name, path)


def _remote_kernel():
    return "google.colab" in sys.modules or any(
        os.getenv(name)
        for name in (
            "COLAB_RELEASE_TAG",
            "COLAB_BACKEND_VERSION",
            "KAGGLE_KERNEL_RUN_TYPE",
            "JUPYTERHUB_USER",
            "SSH_CONNECTION",
        )
    )


def do_auth(*, force=False, device=None):
    """Use browser approval for remote runtimes and loopback for desktop Python."""
    config = _config()
    if device is None:
        device = _remote_kernel() or API_BASE in _device_sessions
    if device:
        cached = _device_sessions.get(API_BASE)
        if not force and cached and time.monotonic() < cached[1]:
            return
        _device_sessions.pop(API_BASE, None)
        _device_sessions[API_BASE] = authorize(API_BASE, TIMEOUT)
        return
    _device_sessions.pop(API_BASE, None)
    if not force and config.is_file():
        response = requests.post(
            f"{API_BASE}/tokenstatus", json=_load_tokens(), timeout=TIMEOUT, allow_redirects=False
        )
        if response.status_code == 200:
            status = response.json()
            if status.get("access_expired") is False and status.get("refresh_expired") is False:
                return
        elif response.status_code not in (401, 403):
            raise RuntimeError(f"Unexpected token check status {response.status_code}.")

    with requests.Session() as session:
        start = session.get(
            f"{API_BASE}/login_auth0?client_callback=true", timeout=TIMEOUT, allow_redirects=False
        )
        url = start.headers.get("Location", "")
        state = parse_qs(urlsplit(url).query).get("state", [""])[0]
        if (
            not start.is_redirect
            or not url.startswith("https://")
            or not state.startswith("kurve-client-")
        ):
            raise RuntimeError("This Kurve server did not offer a Python client login.")
        code = browser_code(url, state)
        result = session.post(
            f"{API_BASE}/clientcallback",
            data={"code": code, "state": state},
            timeout=TIMEOUT,
            allow_redirects=False,
        )
        if result.status_code != 200:
            raise PermissionError("Kurve sign-in failed. Run kurveclient.login() again.")
        tokens = result.json()
        _save_tokens({key: tokens[key] for key in ("access_token", "refresh_token")})


def login(*, force=False, device=None):
    """Sign in to Kurve. Use device=True for a remote terminal or notebook.

    Colab detects this automatically. Set device=False to use desktop loopback
    or force=True to bypass a cached session.
    """
    do_auth(force=force, device=device)
    _signed_request(f"{API_BASE}/v1/whoami", "get").raise_for_status()


def _signed_request(endpoint, method, payload=None, *, headers=None):
    if not endpoint.startswith(API_BASE + "/"):
        raise ValueError("Unexpected Kurve API origin.")
    if API_BASE in _device_sessions:
        token, expires = _device_sessions[API_BASE]
        if time.monotonic() >= expires:
            raise PermissionError("Python session expired. Run kurveclient.login() again.")
        cookies = {"jwt_access_cookie": token}
    else:
        tokens = _load_tokens()
        cookies = {
            "jwt_access_cookie": tokens["access_token"],
            "jwt_refresh_cookie": tokens["refresh_token"],
        }
    kwargs = {}
    if payload is not None:
        kwargs = {
            "data": json.dumps(payload, default=str),
            "headers": {"Content-Type": "application/json", **(headers or {})},
        }
    response = requests.request(
        method, endpoint, cookies=cookies, timeout=TIMEOUT, allow_redirects=False, **kwargs
    )
    if response.status_code in (401, 403) or response.is_redirect:
        if response.status_code == 401 and API_BASE in _device_sessions:
            _device_sessions[API_BASE] = ("", 0)
        raise PermissionError("Check your access or sign in again with kurveclient.login().")
    return response
