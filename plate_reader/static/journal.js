const monitorView = document.getElementById('monitor');
const entries = document.getElementById('entries');
const refreshError = document.getElementById('refresh-error');
const cards = new Map(Array.from(document.querySelectorAll('[data-camera]'), card => [card.dataset.camera, card]));
const page = Number(new URLSearchParams(location.search).get('page')) || 1;
const preview = document.getElementById('preview');
const photo = preview.querySelector('.photo');
const image = photo.querySelector('img');
const unavailable = photo.querySelector('span');
const previous = document.getElementById('previous');
const next = document.getElementById('next');
const compact = matchMedia('(max-width: 1050px)');
let lastEntries = null;
let selectedId = null;
let autoPreview = true;

function selectRecord(row) {
  entries.querySelector('[aria-current]')?.removeAttribute('aria-current');
  row.setAttribute('aria-current', 'true');
  previous.disabled = !row.previousElementSibling;
  next.disabled = !row.nextElementSibling;
  if (row.dataset.id === selectedId) return;
  selectedId = row.dataset.id;
  const [plate, camera, appeared, read] = row.cells;
  preview.querySelector('.plate').textContent = plate.textContent;
  document.getElementById('camera-name').textContent = camera.textContent;
  document.getElementById('appeared').textContent = appeared.textContent;
  document.getElementById('read').textContent = read.textContent;
  photo.href = row.querySelector('.snapshot').href;
  unavailable.hidden = true;
  image.hidden = false;
  image.src = photo.href;
  if (!preview.open) {
    if (compact.matches) preview.showModal();
    else preview.open = true;
  }
}

function closePreview() {
  entries.querySelector('[aria-current]')?.removeAttribute('aria-current');
  selectedId = null;
  preview.close();
  image.removeAttribute('src');
  photo.removeAttribute('href');
}

function syncPreview() {
  const first = entries.querySelector('tbody tr');
  if (autoPreview && !compact.matches && first) {
    selectRecord(first);
  } else if (selectedId) {
    const row = entries.querySelector('tr[data-id="' + selectedId + '"]');
    if (row) selectRecord(row);
    else closePreview();
  }
}

image.addEventListener('error', () => {
  image.hidden = true;
  unavailable.hidden = false;
});

entries.addEventListener('click', event => {
  const row = event.target.closest('tr[data-id]');
  if (!row || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  autoPreview = false;
  selectRecord(row);
});

function dismiss() {
  autoPreview = false;
  closePreview();
}

preview.querySelector('.close').addEventListener('click', dismiss);
preview.addEventListener('cancel', dismiss);

function step(direction) {
  const row = entries.querySelector('[aria-current]');
  const target = direction === 1 ? row?.nextElementSibling : row?.previousElementSibling;
  if (!target) return;
  autoPreview = false;
  selectRecord(target);
  if (!compact.matches) target.scrollIntoView({block: 'nearest'});
}

previous.addEventListener('click', () => step(-1));
next.addEventListener('click', () => step(1));
document.addEventListener('keydown', event => {
  if (monitorView.hidden || !preview.open || event.target.closest('form') || event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.key === 'Escape') dismiss();
  if (event.key === 'ArrowLeft') step(-1);
  if (event.key === 'ArrowRight') step(1);
});

compact.addEventListener('change', () => {
  closePreview();
  autoPreview = true;
  syncPreview();
});
syncPreview();

async function get(path, headers = {}) {
  const response = await fetch(path, {headers, cache: 'no-store', signal: AbortSignal.timeout(6000)});
  if (response.redirected) {
    location.assign(response.url);
    throw new Error('Сеанс завершён');
  }
  if (!response.ok && response.status !== 304) throw new Error('Журнал недоступен');
  return response;
}

function canRefreshEntries() {
  return !entries.contains(document.activeElement) || document.activeElement.matches('.snapshot');
}

async function refresh() {
  try {
    if (!monitorView.hidden && !document.hidden) {
      const results = [get('/camera-status').then(response => response.json())];
      if (page <= 1 && canRefreshEntries()) {
        results.push(get('/entries' + location.search).then(response => response.text()));
      }
      const [cameras, rows] = await Promise.all(results);
      updatePlayback(cameras);
      for (const camera of cameras) {
        const card = cards.get(camera.id);
        if (!card) continue;
        const state = card.querySelector('.state');
        state.dataset.state = camera.state;
        state.textContent = camera.label;
        card.querySelector('.performance').textContent = camera.performance;
        const diagnostics = card.querySelector('.diagnostics');
        if (diagnostics) {
          diagnostics.querySelector('.interruptions').textContent = camera.reconnects ? '· сбоев ' + camera.reconnects : '';
          diagnostics.querySelector('.input-rate').textContent = camera.input_fps.toFixed(1) + ' кадр/с';
          diagnostics.querySelector('.last-failure').textContent = camera.last_failure || 'Сбоев не было';
        }
      }
      if (rows !== undefined && rows !== lastEntries && canRefreshEntries()) {
        const focused = document.activeElement.closest('tr[data-id]')?.dataset.id;
        entries.innerHTML = rows;
        lastEntries = rows;
        syncPreview();
        if (focused) {
          entries.querySelector('tr[data-id="' + focused + '"] .snapshot')?.focus({preventScroll: true});
        }
      }
      refreshError.hidden = true;
    }
  } catch (error) {
    refreshError.hidden = false;
  } finally {
    setTimeout(refresh, document.getElementById("playback") ? 650 : 2000);
  }
}

setTimeout(refresh, document.getElementById("playback") ? 650 : 2000);

const playback = document.querySelector('#playback button');
function updatePlayback(cameras) {
  if (!playback) return;
  const finished = cameras.every(camera => ['done', 'error'].includes(camera.state));
  playback.disabled = finished;
  if (finished) playback.textContent = 'Обработка завершена';
  else if (cameras.some(camera => camera.state === 'paused')) playback.textContent = 'Продолжить';
}

function showFrames(img) {
  const card = img.closest('.camera');
  const state = card.querySelector('.state');
  const message = card.querySelector('.feed span');
  const expand = card.querySelector('.expand');
  if (document.fullscreenEnabled) {
    expand.hidden = false;
    expand.onclick = () => document.fullscreenElement ? document.exitFullscreen() : card.requestFullscreen();
    card.onfullscreenchange = () => {
      expand.title = document.fullscreenElement ? 'Выйти из полноэкранного режима' : 'На весь экран';
      expand.setAttribute('aria-label', expand.title + ' · ' + card.querySelector('h2').textContent);
    };
  }
  const rate = card.querySelector('.browser-rate');
  let tag;
  let frames = 0;
  let started = performance.now();
  async function requestFrame() {
    if (monitorView.hidden || document.hidden) {
      started = performance.now();
      frames = 0;
      if (rate) rate.textContent = '—';
      setTimeout(requestFrame, 500);
      return;
    }
    try {
      const response = await get(img.dataset.src, tag ? {'If-None-Match': tag} : {});
      if (response.status === 204) {
        img.hidden = true;
        tag = null;
        message.textContent = state.dataset.state === 'reconnecting' ? 'Поток прерван' : 'Ожидание кадра';
      } else if (response.status === 200) {
        const url = URL.createObjectURL(await response.blob());
        try {
          img.src = url;
          await img.decode();
          img.hidden = false;
          tag = response.headers.get('ETag');
          frames++;
        } finally {
          URL.revokeObjectURL(url);
        }
      }
    } catch {
      img.hidden = true;
      tag = null;
      message.textContent = 'Не удалось получить кадр';
    }
    const now = performance.now();
    if (rate && now - started >= 3000) {
      rate.textContent = (frames * 1000 / (now - started)).toFixed(1) + ' кадр/с';
      frames = 0;
      started = now;
    }
    if (tag && ['done', 'error'].includes(state.dataset.state)) return;
    setTimeout(requestFrame, !tag ? 750 : 0);
  }
  requestFrame();
}

document.querySelectorAll('.feed img').forEach(showFrames);
