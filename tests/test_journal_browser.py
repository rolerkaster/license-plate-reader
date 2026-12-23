"""Set JOURNAL_CHROME to a Chrome or Chromium executable to run this test."""

import os
import socket
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import time

import cv2
import numpy as np
import uvicorn
from fastapi import Response

from plate_reader.journal import Journal
from plate_reader.tracking import Recognition
from plate_reader.web import create_app


@unittest.skipUnless(os.getenv("JOURNAL_CHROME"), "Set JOURNAL_CHROME to run browser tests")
class JournalBrowserTest(unittest.TestCase):
    def test_search_updates_only_results(self):
        directory = Path(self.enterContext(TemporaryDirectory(ignore_cleanup_errors=True)))
        journal = Journal(directory / "journal.sqlite3")
        image = cv2.imencode(".jpg", np.zeros((20, 40, 3), np.uint8))[1].tobytes()
        for plate in ("М155МК186", "А123ВС77"):
            journal.append(Recognition("1", "Въезд", plate, None, time(), image))
        app = create_app(journal, list)

        @app.get("/test.js")
        def browser_test():
            return Response("""
                (async () => {
                  const check = (ok, step) => {
                    if (!ok) throw new Error(step);
                  };
                  const field = document.querySelector('[name=plate]');
                  const rows = () => document.querySelectorAll('tbody tr');
                  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
                  check(!sessionStorage.started, 'document reloaded');
                  sessionStorage.started = 'yes';
                  check(!rows().length, 'initial page');
                  field.focus();
                  field.value = '155';
                  field.dispatchEvent(new Event('input', {bubbles: true}));
                  await wait(800);
                  check(rows().length === 1 && rows()[0].textContent.includes('155'), 'live search');
                  check(document.activeElement === field && field.selectionStart === 3, 'cursor');
                  check(!new URLSearchParams(location.search).has('page'), 'first page');
                  // Hold a real response until a newer search has finished.
                  const original = window.fetch;
                  let release;
                  const delayed = new Promise(resolve => { release = resolve; });
                  window.fetch = async (url, options) => {
                    const response = await original(url, options);
                    if (String(url).includes('plate=999')) await delayed;
                    return response;
                  };
                  field.value = '999';
                  field.form.requestSubmit();
                  field.value = '123';
                  field.form.requestSubmit();
                  await wait(300);
                  check(rows().length === 1 && rows()[0].textContent.includes('123'), 'submit');
                  check(new URLSearchParams(location.search).get('plate') === '123', 'URL');
                  release();
                  await wait(300);
                  check(rows().length === 1 && rows()[0].textContent.includes('123'), 'stale response');
                  field.value = '999';
                  field.dispatchEvent(new Event('input', {bubbles: true}));
                  await wait(900);
                  check(!rows().length, 'empty results');
                  document.querySelector('#entries a').click();
                  await wait(300);
                  check(!field.value && !location.search && rows().length === 2, 'reset');
                  field.value = '155';
                  field.dispatchEvent(new Event('input', {bubbles: true}));
                  document.querySelector('.filters a').click();
                  await wait(500);
                  check(!field.value && !location.search && rows().length === 2, 'reset while typing');
                  document.body.dataset.result = 'passed';
                })().catch(error => document.body.dataset.result = error.message);
            """, media_type="application/javascript")

        @app.middleware("http")
        async def inject_test(request, call_next):
            response = await call_next(request)
            if request.url.path != "/":
                return response
            html = b"".join([chunk async for chunk in response.body_iterator])
            return Response(html.replace(b"</body>", b'<script defer src="/test.js"></script></body>'),
                            media_type="text/html")

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
            thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            try:
                page = subprocess.check_output([
                    os.environ["JOURNAL_CHROME"], "--headless", "--disable-gpu", "--no-first-run",
                    "--disable-background-networking",
                    f"--user-data-dir={directory / 'profile'}", "--virtual-time-budget=5000", "--dump-dom",
                    f"http://127.0.0.1:{sock.getsockname()[1]}/?page=2",
                ], timeout=30)
            finally:
                server.should_exit = True
                thread.join(timeout=5)
        self.assertIn(b'data-result="passed"', page.partition(b"<body")[2][:100])
