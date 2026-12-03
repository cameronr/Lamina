"""Queue ordering: a request must never be served ahead of one that started waiting earlier.

lamina's admission gates used to be barging timed_mutexes: a waiter slept in the kernel for up to 10 s and
re-armed behind everybody, so requests that arrived seconds later took the turn the moment it freed. The
repro measured six waiters beaten by three later arrivals. This test pins the hand-off: during one long
turn, six waiters queue first and a stream of short requests queues behind them; at the release every
first token lands in submission order.

    set LAMINA_TEST_GGUF=<a Qwen3.8-Flash-Next GGUF (its first shard)>
    python -m unittest discover -s tests/server            (from the clone's folder)
"""
import json
import os
import threading
import time
import unittest
import urllib.request

from test_http import config_file, mock_server, wait_ready


class Stream:
    """One streamed request: when it submitted and when its first real token arrived."""

    def __init__(self, port, name, max_tokens):
        self.port, self.name, self.max_tokens = port, name, max_tokens
        self.submitted = None
        self.first_token = None
        self.error = None

    def run(self):
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": self.max_tokens,
                           "stream": True}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        self.submitted = time.monotonic()
        try:
            with urllib.request.urlopen(req) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    if line[5:].strip() == "[DONE]":
                        break
                    if self.first_token is not None:
                        continue
                    try:
                        delta = json.loads(line[5:].strip())["choices"][0].get("delta", {})
                    except (ValueError, KeyError, IndexError):
                        continue
                    # the role chunk opens the stream the moment the request is accepted, queued or not
                    if any(isinstance(v, str) and v for k, v in delta.items() if k != "role"):
                        self.first_token = time.monotonic()
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class QueueOrdering(unittest.TestCase):

    def test_later_arrivals_never_go_first(self):
        script = " ".join(f"w{k}" for k in range(1600))
        port, proc, log = mock_server(self, "--config", config_file(script_delay=0.01), "--script", script)
        wait_ready(port, proc, "lamina-server", log)
        streams = []

        def submit(name, max_tokens, at):
            s = Stream(port, name, max_tokens)
            streams.append(s)

            def fire():
                t0 = time.monotonic()
                while time.monotonic() - t0 < at:
                    time.sleep(0.001)
                s.run()

            t = threading.Thread(target=fire)
            t.start()
            self.addCleanup(t.join, 120)

        submit("long", 1300, 0.0)                      # one ~13 s turn
        for k in range(6):                              # waiters queue in while the turn is held
            submit(f"w{k}", 3, 1.0 + 0.1 * k)
        at = 2.0                                        # a stream of later arrivals until after the release
        i = 0
        while at < 13.4:
            submit(f"s{i}", 3, at)
            at += 0.35
            i += 1
        # every thread above ends through its addCleanup join; gather the timings
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and any(s.submitted is None or (s.first_token is None and s.error is None)
                                                  for s in streams):
            time.sleep(0.05)
        self.assertEqual([s.error for s in streams if s.error], [])
        # every submitted request must produce a token: ordering among the requests that did run would pass
        # with the six original waiters starved, and starvation is the failure this test exists to catch
        missing = sorted(s.name for s in streams if s.first_token is None)
        self.assertEqual(missing, [], "requests that never produced a token: " + ", ".join(missing))
        got = streams
        t0 = min(s.submitted for s in got)
        order = sorted(got, key=lambda s: s.submitted)
        barges = []
        for i, a in enumerate(order):
            for b in order[i + 1:]:
                if b.submitted - a.submitted > 0.05 and b.first_token < a.first_token:
                    barges.append(f"{a.name} (submitted {a.submitted - t0:.2f}s, token at {a.first_token - t0:.2f}s)"
                                  f" beaten by {b.name} (submitted {b.submitted - t0:.2f}s)")
        if barges:
            self.fail("later requests served first: " + "; ".join(barges))


if __name__ == "__main__":
    unittest.main()
