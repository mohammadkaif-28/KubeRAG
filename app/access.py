"""Single-worker controls for the public portfolio demo."""
from collections import deque
from hmac import compare_digest
import os
from time import monotonic

from fastapi import HTTPException, Request


def deployment_key():
    mode = os.getenv("KUBERAG_ENV", "local")
    key = os.getenv("KUBERAG_API_KEY", "").strip()
    if mode not in {"local", "production"}:
        raise RuntimeError("Unknown KUBERAG_ENV")
    if mode == "production" and len(key) < 32:
        raise RuntimeError("Production requires a random KUBERAG_API_KEY of at least 32 characters")
    if key and not key.isascii():
        raise RuntimeError("Use an ASCII API key")
    return key


class Access:
    def __init__(self):
        self.key = deployment_key()
        self.calls = deque()
        self.active = set()
        self.sessions = {}

    async def authenticate(self, request: Request):
        if self.key:
            supplied = request.headers.get("Authorization", "").encode()
            if not compare_digest(supplied, ("Bearer " + self.key).encode()):
                raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})
        elif not request.client or request.client.host not in {"127.0.0.1", "::1", "testclient"}:
            raise HTTPException(403, "Local access only")

    def begin(self, thread, clear):
        # Synchronous admission on the event loop. A global ceiling also covers new threads.
        now = monotonic()
        while self.calls and now - self.calls[0] >= 86400:
            self.calls.popleft()
        if thread in self.active or len(self.active) >= 2:
            raise HTTPException(429, "Busy", headers={"Retry-After": "5"})
        if self.key:
            if len(self.calls) >= 100 or (len(self.calls) >= 10 and now - self.calls[-10] < 60):
                first = self.calls[0] + 86400 if len(self.calls) >= 100 else self.calls[-10] + 60
                raise HTTPException(429, "Request limit reached",
                                    headers={"Retry-After": str(int(first - now) + 1)})
            self.calls.append(now)
        for name, (last, turns) in list(self.sessions.items()):
            if name not in self.active and (now - last >= 1800 or (name == thread and turns >= 12)):
                clear(name)
                del self.sessions[name]
        if thread not in self.sessions and len(self.sessions) >= 32:
            oldest = next(k for k in self.sessions if k not in self.active)
            clear(oldest)
            del self.sessions[oldest]
        turns = self.sessions.pop(thread, (now, 0))[1]
        self.sessions[thread] = (now, turns + 1)
        self.active.add(thread)
