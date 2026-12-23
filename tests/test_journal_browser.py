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
        for plate in ("М155МК186", "А123ВС77", *["А456ВС77"] * 8):
            camera = ("1", "Въезд") if "155" in plate else ("2", "Выезд")
            journal.append(Recognition(*camera, plate, None, time(), image, image))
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
                  check(!field.value && !location.search && rows().length === 10, 'reset');
                  field.value = '155';
                  field.dispatchEvent(new Event('input', {bubbles: true}));
                  document.querySelector('.filters a').click();
                  await wait(500);
                  check(!field.value && !location.search && rows().length === 10, 'reset while typing');
                  // The camera previews occupy the space above the journal on the live page.
                  document.querySelector('.heading').style.minHeight = '100vh';
                  const form = field.form;
                  form.scrollIntoView();
                  const top = form.getBoundingClientRect().top;
                  const stable = () => Math.abs(form.getBoundingClientRect().top - top) < 1;
                  field.focus({preventScroll: true});
                  field.value = '999';
                  form.requestSubmit();
                  await wait(400);
                  check(!rows().length && stable(), 'jump to cameras on empty results');
                  document.querySelector('.filters a').click();
                  await wait(400);
                  check(rows().length === 10 && stable(), 'jump on reset');
                  const retained = rows()[9];
                  const change = async (control, value) => {
                    control.value = value;
                    control.dispatchEvent(new Event('change', {bubbles: true}));
                    await wait(600);
                  };
                  await change(form.elements.camera, '1');
                  check(rows().length === 1 && stable(), 'camera');
                  check(rows()[0] === retained, 'replaced matching row');
                  await change(form.elements.since, '2099-01-01T00:00');
                  check(!rows().length && stable(), 'since');
                  await change(form.elements.since, '');
                  check(rows().length === 1 && stable(), 'clear since');
                  await change(form.elements.until, '2000-01-01T00:00');
                  check(!rows().length && stable(), 'until');
                  await change(form.elements.until, '');
                  check(rows().length === 1 && stable(), 'clear until');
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
                    f"--user-data-dir={directory / 'profile'}", "--virtual-time-budget=12000", "--dump-dom",
                    f"http://127.0.0.1:{sock.getsockname()[1]}/?page=2",
                ], timeout=30)
            finally:
                server.should_exit = True
                thread.join(timeout=5)
        self.assertIn(b'data-result="passed"', page.partition(b"<body")[2][:100])
