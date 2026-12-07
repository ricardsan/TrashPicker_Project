"""A mock RobotStudio: a socket that speaks the TrashPickerStation add-in's side of the protocol.

conftest's autouse `station_requests` fixture replaces StationFeed._exchange outright, so a test
using it never touches a socket, a PNG or the cloud file -- convenient, but it would pass a change
that broke the wire format. This is the other half: the real _exchange put back, against a server
that answers like robot/rapid/TrashPickerStation/StationAddin.cs, so the whole path runs --
floor_picture, write_cloud, the daemon sender thread, the socket, and a reply.

Use the `robotstudio` fixture in conftest.py; it restores the real _exchange and cleans the servers
up. test_station_feed.py also checks these constants against the .cs itself, so the mock cannot
drift away from the add-in it stands in for.
"""
from __future__ import annotations

import json
import socket
import threading

from robot import station_feed as sf

# Captured at import, i.e. at collection, before the autouse fixture swaps in its recorder.
REAL_EXCHANGE = sf.StationFeed._exchange


class FakeAddin:
    """Listens like StationAddin.cs. `mode`: 'ok', 'error', 'silent' (never answers), 'close'."""

    def __init__(self, mode="ok"):
        self.mode, self.requests = mode, []
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.release = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            with conn:
                data = b""
                while not data.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                request = json.loads(data)
                self.requests.append(request)
                if self.mode == "silent":
                    self.release.wait(10)
                elif self.mode == "ok":
                    conn.sendall(json.dumps({"ok": True, "points": request.get("points")}).encode()
                                 + b"\n")
                elif self.mode == "error":
                    conn.sendall(b'{"ok": false, "error": "no part called BoardOverlay"}\n')

    def shown(self) -> list[dict]:
        """Only the frame pushes, dropping the visibility request a run opens with."""
        return [request for request in self.requests if request.get("cmd") == "show"]

    def close(self):
        self.release.set()
        self.server.close()
