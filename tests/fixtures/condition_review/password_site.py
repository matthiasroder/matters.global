"""Loopback-only disposable account form for reviewer integration tests."""
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

password = os.environ["REVIEW_FIXTURE_OLD_PASSWORD"]
account = os.environ["REVIEW_FIXTURE_USER"]


class Site(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def page(self, form, signed=False, notice=""):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        if signed:
            self.send_header("Set-Cookie", "fixture_session=active; HttpOnly; SameSite=Strict; Path=/")
        self.end_headers()
        self.wfile.write(("<title>Disposable account</title><p>" + notice + "</p>" + form).encode())

    def login(self, notice=""):
        self.page('<h1>Sign in</h1><form method="post" action="/login">'
                  '<label>User <input name="user"></label><label>Password '
                  '<input name="password" type="password"></label><button>Sign in</button></form>', notice=notice)

    def settings(self, notice="", signed=False):
        self.page('<h1>Account settings</h1><form method="post" action="/change">'
                  '<label>New password <input name="new" type="password"></label>'
                  '<button>Change password</button></form>', signed, notice)

    def do_GET(self):
        if self.headers.get("Cookie") == "fixture_session=active":
            self.settings()
        else:
            self.login()

    def do_POST(self):
        global password
        data = parse_qs(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        if self.path == "/login" and data.get("user") == [account] and data.get("password") == [password]:
            self.settings("Signed in", signed=True)
        elif self.path == "/change" and self.headers.get("Cookie") == "fixture_session=active" and data.get("new"):
            password = data["new"][0]
            self.settings("Password changed")
        else:
            self.login("Sign-in failed")


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1])), Site).serve_forever()
