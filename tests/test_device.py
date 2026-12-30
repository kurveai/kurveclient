"""Remote kernel sign-in never starts a localhost listener or writes login credentials."""

import io
import os
import sys
from contextlib import redirect_stdout
from unittest import TestCase
from unittest.mock import Mock, call, patch

import requests

import kurveclient
from kurveclient import auth


def response(status, **fields):
    result = Mock(status_code=status, is_redirect=False)
    result.json.return_value = fields
    return result


def start():
    return response(
        200,
        device_code="S" * 43,
        user_code="ABCDE-23456",
        expires_in=600,
        interval=5,
    )


class DeviceLoginTests(TestCase):
    def setUp(self):
        for change in (
            patch.dict(auth._device_sessions, {}, clear=True),
            patch.object(auth, "API_BASE", "https://kurve.example"),
            patch.object(auth, "browser_code", side_effect=AssertionError("loopback")),
            patch.object(auth, "_save_tokens", side_effect=AssertionError("saved credentials")),
        ):
            change.start()
            self.addCleanup(change.stop)

    def test_colab_uses_only_scoped_token_in_memory(self):
        out = io.StringIO()
        granted = response(200, access_token="grant", expires_in=28800)
        with (
            patch.dict(sys.modules, {"google.colab": Mock()}),
            patch(
                "requests.post",
                side_effect=[
                    start(),
                    response(400, error="authorization_pending"),
                    response(400, error="slow_down"),
                    granted,
                    start(),
                    granted,
                ],
            ) as post,
            patch("requests.request", return_value=response(200)) as verify,
            patch("kurveclient._device.time.sleep") as sleep,
            redirect_stdout(out),
        ):
            kurveclient.login()
            self.assertEqual(sleep.call_args_list, [call(5), call(5), call(10)])
            self.assertIn("https://kurve.example/activate", out.getvalue())
            self.assertIn("ABCDE-23456", out.getvalue())
            self.assertNotIn("S" * 43, out.getvalue())
            self.assertNotIn("grant", out.getvalue())
            self.assertTrue(all(not c.kwargs["allow_redirects"] for c in post.call_args_list))
            self.assertEqual(post.call_args.kwargs["json"], {"device_code": "S" * 43})
            self.assertEqual(verify.call_args.kwargs["cookies"], {"jwt_access_cookie": "grant"})
            kurveclient.login()
            self.assertEqual(post.call_count, 4)
            kurveclient.login(force=True)
            self.assertEqual(post.call_count, 6)
            with patch.object(auth, "API_BASE", "https://other.example"):
                self.assertNotIn(auth.API_BASE, auth._device_sessions)
            auth._device_sessions[auth.API_BASE] = ("grant", 0)
            with self.assertRaisesRegex(PermissionError, "expired"):
                auth._signed_request(f"{auth.API_BASE}/v1/whoami", "get")

    def test_errors_and_untrusted_redirect(self):
        for result, expected in [
            ([start(), response(400, error="access_denied")], PermissionError),
            ([start(), response(400, error="expired_token")], TimeoutError),
            ([response(404)], RuntimeError),
            ([response(302)], RuntimeError),
            ([response(200, device_code="private", user_code="other")], RuntimeError),
        ]:
            with (
                self.subTest(error=expected),
                patch("requests.post", side_effect=result),
                patch("kurveclient._device.time.sleep"),
                redirect_stdout(io.StringIO()),
                self.assertRaises(expected),
            ):
                kurveclient.login(device=True)
            self.assertFalse(auth._device_sessions)

    def test_remote_terminal_backoff_and_timeout(self):
        with (
            patch.dict(os.environ, {"SSH_CONNECTION": "test"}),
            patch("requests.post", side_effect=[start(), requests.Timeout()]),
            patch("kurveclient._device.time.sleep") as sleep,
            patch("kurveclient._device.time.monotonic", side_effect=[0, 0, 5, 600]),
            redirect_stdout(io.StringIO()),
            self.assertRaises(TimeoutError),
        ):
            kurveclient.login()
        sleep.assert_called_once_with(5)
