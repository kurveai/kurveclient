"""Interactive approval for notebooks and terminals without a loopback browser."""

import html
import re
import sys
import time

import requests


def _prompt(url, code, seconds):
    message = f"Enter code {code} within {seconds // 60} minutes. Do not share this code."
    if "IPython" in sys.modules:
        from IPython import get_ipython
        from IPython.display import HTML, display

        if getattr(get_ipython(), "kernel", None) is not None:
            link = html.escape(url, quote=True)
            return display(
                HTML(
                    f'<a href="{link}" target="_blank" rel="noopener noreferrer">'
                    f"Sign in to Kurve at {link}</a><br>{message}"
                ),
                display_id=True,
            )
    print(f"Sign in at {url}\n{message}", flush=True)
    return None


def authorize(origin, timeout):
    """Poll with the private device code. Only the short user code is displayed."""
    base = f"{origin}/v1/client/device"
    started = time.monotonic()
    response = requests.post(f"{base}/start", json={}, timeout=timeout, allow_redirects=False)
    if response.status_code in (404, 405):
        raise RuntimeError("This Kurve server does not support notebook sign-in yet.")
    if response.status_code == 429:
        raise RuntimeError("Too many sign-in requests. Try again in a minute.")
    if response.status_code != 200:
        raise RuntimeError("Kurve could not start notebook sign-in.")
    data = response.json()
    secret, code = data.get("device_code"), data.get("user_code")
    interval, duration = data.get("interval", 5), data.get("expires_in")
    if not (
        isinstance(secret, str)
        and re.fullmatch(r"[a-zA-Z0-9_-]{43}", secret)
        and isinstance(code, str)
        and re.fullmatch(r"[A-Z0-9]{5}-[A-Z0-9]{5}", code)
        and type(interval) is int
        and 1 <= interval <= 60
        and type(duration) is int
        and 60 <= duration <= 1800
    ):
        raise RuntimeError("Unexpected Kurve sign-in response.")
    # Never follow a verification URL supplied by a redirect or response body.
    handle = _prompt(f"{origin}/activate", code, duration)
    deadline = started + duration
    outcome = "Kurve sign-in request closed."
    try:
        while time.monotonic() + interval < deadline:
            time.sleep(interval)
            if time.monotonic() >= deadline:
                break
            try:
                response = requests.post(
                    f"{base}/token",
                    json={"device_code": secret},
                    timeout=timeout,
                    allow_redirects=False,
                )
            except requests.Timeout:
                interval = min(interval * 2, 60)
                continue
            if response.status_code == 200:
                payload = response.json()
                token, lifetime = payload.get("access_token"), payload.get("expires_in")
                if not isinstance(token, str) or not token or type(lifetime) is not int:
                    raise RuntimeError("Invalid Kurve session.")
                outcome = "Python connected to Kurve."
                return token, time.monotonic() + lifetime - 5
            if response.status_code == 429:
                interval += 5
                continue
            if response.status_code != 400:
                raise RuntimeError("Kurve could not complete sign-in.")
            reason = response.json().get("error")
            if reason == "slow_down":
                interval += 5
            elif reason == "access_denied":
                raise PermissionError("Kurve sign-in was declined.")
            elif reason == "expired_token":
                break
            elif reason != "authorization_pending":
                raise RuntimeError("Kurve could not complete sign-in.")
        raise TimeoutError("Kurve sign-in expired. Run kurveclient.login() again.")
    finally:
        if handle is not None:
            handle.update(outcome)
