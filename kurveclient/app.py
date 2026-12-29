"""Short-lived loopback receiver for the Auth0 authorization code."""

import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit


def browser_code(url, state, timeout=120):
    code = None
    denied = False

    class Callback(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(3)

        def log_message(self, *args):
            # The request path includes an authorization code.
            pass

        def do_GET(self):
            nonlocal code, denied
            request = urlsplit(self.path)
            params = parse_qs(request.query)
            if (
                self.headers.get("Host") != "127.0.0.1:9843"
                or request.path != "/client_callback"
                or params.get("state") != [state]
            ):
                self.send_error(400, "Unexpected login callback")
                return
            code = params.get("code", [None])[0]
            denied = not code or "error" in params
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(b"Return to Python to finish signing in to Kurve.")

    with HTTPServer(("127.0.0.1", 9843), Callback) as listener:
        if not webbrowser.open(url):
            print(f"Open this link on this computer to sign in to Kurve:\n{url}")
        deadline = time.monotonic() + timeout
        while not code:
            listener.timeout = deadline - time.monotonic()
            if listener.timeout <= 0:
                raise TimeoutError("Timed out waiting for Kurve sign-in.")
            listener.handle_request()
            if denied:
                raise PermissionError("Kurve sign-in was declined.")
    return code
