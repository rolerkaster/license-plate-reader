// Coordinates stay in source pixels even for a small preview or a large zoom.
function viewport(feed, onQualityChange) {
  const img = feed.querySelector('img');
  const canvas = feed.querySelector('.markers');
  const context = canvas.getContext('2d');
  const toggle = feed.querySelector('.markers-toggle');
  const zoomIn = feed.querySelector('.zoom-in');
  const zoomOut = feed.querySelector('.zoom-out');
  const reset = feed.querySelector('.zoom-reset');
  const check = feed.querySelector('.scan-frame');
  let width = 0, height = 0, objects = [];
  let zoom = 1, x = 0, y = 0, drag;

  function draw() {
    const w = feed.clientWidth, h = feed.clientHeight;
    if (!width || !height || !w || !h) return;
    const scale = Math.min(w / width, h / height) * zoom;
    const limitX = Math.max(0, (width * scale - w) / 2);
    const limitY = Math.max(0, (height * scale - h) / 2);
    x = Math.max(-limitX, Math.min(x, limitX));
    y = Math.max(-limitY, Math.min(y, limitY));
    img.style.transform = `translate(${x}px, ${y}px) scale(${zoom})`;
    const visible = objects.length && toggle.getAttribute('aria-pressed') === 'true';
    canvas.hidden = !visible;
    if (!visible) return;

    const ratio = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, w, h);
    context.lineWidth = 2;
    context.font = 'bold 14px monospace';
    for (const [left, top, right, bottom, plate] of objects) {
      const px = x + w / 2 + (left - width / 2) * scale;
      const py = y + h / 2 + (top - height / 2) * scale;
      const color = plate ? '#52e76e' : '#ffc230';
      context.strokeStyle = color;
      context.strokeRect(px, py, (right - left) * scale, (bottom - top) * scale);
      if (plate) {
        const labelWidth = context.measureText(plate).width + 12;
        const labelX = Math.min(w - labelWidth, px);
        const labelY = py < 24 ? py : py - 23;
        context.fillStyle = color;
        context.fillRect(labelX, labelY, labelWidth, 23);
        context.fillStyle = '#0c231d';
        context.fillText(plate, labelX + 6, labelY + 16);
      }
    }
  }

  function setZoom(value, cx = 0, cy = 0) {
    const next = Math.min(8, Math.max(1, value));
    x = cx + (x - cx) * next / zoom;
    y = cy + (y - cy) * next / zoom;
    zoom = next;
    zoomOut.disabled = zoom === 1;
    zoomIn.disabled = zoom === 8;
    reset.textContent = zoom + '×';
    if (check) check.textContent = zoom === 1 ? 'Проверить кадр' : 'Проверить фрагмент';
    feed.classList.toggle('pannable', zoom > 1);
    draw();
    onQualityChange();
  }

  zoomIn.onclick = () => setZoom(zoom * 2);
  zoomOut.onclick = () => setZoom(zoom / 2);
  reset.onclick = () => setZoom(1);
  img.ondblclick = event => {
    const box = feed.getBoundingClientRect();
    setZoom(zoom > 1 ? 1 : 2, event.clientX - box.left - box.width / 2, event.clientY - box.top - box.height / 2);
  };
  img.onpointerdown = event => {
    if (zoom === 1 || !event.isPrimary) return;
    img.setPointerCapture(event.pointerId);
    drag = {x: event.clientX - x, y: event.clientY - y};
  };
  img.onpointermove = event => {
    if (!drag || !img.hasPointerCapture(event.pointerId)) return;
    x = event.clientX - drag.x;
    y = event.clientY - drag.y;
    draw();
  };
  img.onlostpointercapture = () => { drag = null; };
  toggle.onclick = () => {
    toggle.setAttribute('aria-pressed', toggle.getAttribute('aria-pressed') !== 'true');
    draw();
  };
  new ResizeObserver(draw).observe(feed);
  return {
    zoomed: () => zoom > 1,
    async capture(blob) {
      if (zoom === 1) return blob;
      // Take pixels from the decoded image. Exclude letterboxing, overlays and controls.
      const w = feed.clientWidth, h = feed.clientHeight;
      const scale = Math.min(w / img.naturalWidth, h / img.naturalHeight) * zoom;
      const left = (w - img.naturalWidth * scale) / 2 + x;
      const top = (h - img.naturalHeight * scale) / 2 + y;
      const sx = Math.max(0, Math.round(-left / scale));
      const sy = Math.max(0, Math.round(-top / scale));
      const crop = document.createElement('canvas');
      crop.width = Math.min(img.naturalWidth, Math.round((w - left) / scale)) - sx;
      crop.height = Math.min(img.naturalHeight, Math.round((h - top) / scale)) - sy;
      crop.getContext('2d').drawImage(img, sx, sy, crop.width, crop.height, 0, 0, crop.width, crop.height);
      return new Promise(resolve => crop.toBlob(resolve, 'image/png'));
    },
    show(size, vehicles) {
      [width, height] = size;
      objects = vehicles;
      draw();
    },
    clear() { canvas.hidden = true; objects = []; }
  };
}

function showFrames(feed) {
  const img = feed.querySelector('img');
  const card = feed.closest('.camera');
  const state = card.querySelector('.state');
  const message = feed.querySelector('.feed-message');
  const outage = feed.querySelector('.outage');
  const quality = feed.querySelector('.quality');
  const freeze = feed.querySelector('.freeze');
  const badge = feed.querySelector('.freeze-bar');
  const check = feed.querySelector('.scan-frame');
  const expand = feed.querySelector('.expand');
  const rate = card.querySelector('.browser-rate');
  const sourceSize = card.querySelector('.source-size');
  const browserSize = card.querySelector('.browser-size');
  const view = viewport(feed, refreshQuality);
  const preference = 'quality:' + card.dataset.camera;
  let tag, loadedQuality, frameBlob, pending = false, timer, frozen = false;
  let lastReceived;
  let frames = 0;
  let started = performance.now();

  try {
    const saved = localStorage.getItem(preference);
    if ([...quality.options].some(option => option.value === saved)) quality.value = saved;
  } catch { /* Storage can be disabled. */ }

  function profile() {
    if (quality.value !== 'auto') return quality.value;
    return document.fullscreenElement === card || view.zoomed() ? 'source' : 'hd';
  }

  function refreshQuality() {
    if (profile() !== loadedQuality) requestFrame();
  }

  quality.onchange = () => {
    try { localStorage.setItem(preference, quality.value); } catch { /* Session only. */ }
    refreshQuality();
  };

  if (document.fullscreenEnabled) {
    expand.hidden = false;
    expand.onclick = () => document.fullscreenElement ? document.exitFullscreen() : card.requestFullscreen();
    card.onfullscreenchange = () => {
      expand.title = document.fullscreenElement ? 'Выйти из полноэкранного режима' : 'На весь экран';
      expand.setAttribute('aria-label', expand.title + ' · ' + card.querySelector('h2').textContent);
      refreshQuality();
    };
  }

  freeze.onclick = () => {
    frozen = !frozen;
    freeze.setAttribute('aria-pressed', frozen);
    freeze.title = frozen ? 'Возобновить просмотр' : 'Остановить просмотр';
    freeze.setAttribute('aria-label', freeze.title);
    quality.disabled = frozen;
    badge.querySelector('time').textContent = ' · ' + new Date().toLocaleTimeString('ru');
    badge.hidden = !frozen;
    if (!frozen) tag = null;
    requestFrame();
  };

  if (check) check.onclick = async () => {
    if (!frozen || !frameBlob) return;
    check.disabled = true;
    try {
      const capture = await view.capture(frameBlob);
      if (!capture) throw new Error();
      if (!frozen) return;
      if (document.fullscreenElement) await document.exitFullscreen();
      const name = card.querySelector('h2').textContent + ' · стоп-кадр';
      const extension = capture.type === 'image/png' ? '.png' : '.jpg';
      await scanFile(new File([capture], name + extension, {type: capture.type}));
    } catch {
      check.textContent = 'Повторить проверку';
    } finally {
      check.disabled = false;
    }
  };

  function interrupted(text) {
    tag = null;
    freeze.disabled = true;
    view.clear();
    if (!frameBlob || !img.naturalWidth) {
      img.hidden = true;
      message.textContent = text;
      if (sourceSize) sourceSize.textContent = browserSize.textContent = '—';
      return;
    }
    feed.classList.add('interrupted');
    const label = text + ' · Последний кадр в ' + lastReceived.toLocaleTimeString('ru');
    if (outage.textContent !== label) outage.textContent = label;
    outage.hidden = false;
  }

  async function loadFrame(mode) {
    const url = new URL(img.dataset.src);
    url.searchParams.set('quality', mode);
    url.searchParams.set('overlay', 'separate');
    const headers = tag && mode === loadedQuality ? {'If-None-Match': tag} : {};
    const response = await get(url, headers);
    if (frozen) return;
    if (response.status === 204) {
      interrupted(state.dataset.state === 'reconnecting' ? 'Поток прерван' : 'Ожидание кадра');
      return;
    }
    if (response.status !== 200) return;
    const blob = await response.blob();
    if (frozen) return;
    const objectURL = URL.createObjectURL(blob);
    try {
      const next = new Image();
      next.src = objectURL;
      await next.decode();
      if (frozen) return;
      img.src = objectURL;
      frameBlob = blob;
      lastReceived = new Date();
      feed.classList.remove('interrupted');
      outage.hidden = true;
      img.hidden = false;
      freeze.disabled = false;
      loadedQuality = mode;
      tag = response.headers.get('ETag');
      const size = response.headers.get('X-Source-Size').split('x').map(Number);
      view.show(size, JSON.parse(response.headers.get('X-Vehicles')));
      if (sourceSize) {
        sourceSize.textContent = size.join(' × ');
        browserSize.textContent = next.naturalWidth + ' × ' + next.naturalHeight;
      }
      frames++;
      // Keep the URL valid until the visible image has adopted the decoded pixels.
      await img.decode();
    } finally {
      URL.revokeObjectURL(objectURL);
    }
  }

  async function requestFrame() {
    if (pending) return;
    clearTimeout(timer);
    if (frozen || monitorView.hidden || document.hidden ||
        (document.fullscreenElement && document.fullscreenElement !== card)) {
      started = performance.now();
      frames = 0;
      if (rate) rate.textContent = '—';
      if (!frozen) timer = setTimeout(requestFrame, 500);
      return;
    }
    pending = true;
    try {
      await loadFrame(profile());
    } catch {
      if (!frozen) interrupted('Не удалось получить кадр');
    } finally {
      pending = false;
    }
    const now = performance.now();
    if (rate && now - started >= 3000) {
      rate.textContent = (frames * 1000 / (now - started)).toFixed(1) + ' кадр/с';
      frames = 0;
      started = now;
    }
    if (tag && profile() === loadedQuality && ['done', 'error'].includes(state.dataset.state)) return;
    timer = setTimeout(requestFrame, !tag ? 750 : 0);
  }
  requestFrame();
}

document.querySelectorAll('.feed').forEach(showFrames);
