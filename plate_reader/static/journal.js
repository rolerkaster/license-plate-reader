const monitorView = document.getElementById('monitor');
const entries = document.getElementById('entries');
const refreshError = document.getElementById('refresh-error');
const cards = new Map(Array.from(document.querySelectorAll('[data-camera]'), card => [card.dataset.camera, card]));
const filters = document.querySelector('.filters');
const preview = document.getElementById('preview');
const photo = preview.querySelector('.photo.number');
const vehiclePhoto = preview.querySelector('.photo.vehicle');
const vehicleImage = vehiclePhoto.querySelector('img');
const vehicleUnavailable = vehiclePhoto.querySelector('span');
const image = photo.querySelector('img');
const snapshotSize = document.getElementById('snapshot-size');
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
  document.getElementById('appearance-hint').hidden = !appeared.hasAttribute('data-unknown');
  document.getElementById('read').textContent = read.textContent;
  photo.href = row.querySelector('.snapshot:not(.vehicle)').href;
  const vehicle = row.querySelector('.snapshot.vehicle');
  if (vehicle) {
    vehiclePhoto.hidden = false;
    vehiclePhoto.href = vehicle.href;
    vehicleUnavailable.hidden = true;
    vehicleImage.hidden = false;
    vehicleImage.src = vehicle.href;
  } else {
    clearVehicle();
  }
  snapshotSize.textContent = '—';
  unavailable.hidden = true;
  image.hidden = false;
  image.src = photo.href;
  if (!preview.open) {
    if (compact.matches) preview.showModal();
    else preview.open = true;
  }
}

function clearVehicle() {
  vehiclePhoto.hidden = true;
  vehicleImage.removeAttribute('src');
  vehiclePhoto.removeAttribute('href');
}

vehicleImage.addEventListener('error', () => {
  vehicleImage.hidden = true;
  vehicleUnavailable.hidden = false;
});

function closePreview() {
  entries.querySelector('[aria-current]')?.removeAttribute('aria-current');
  selectedId = null;
  preview.close();
  image.removeAttribute('src');
  photo.removeAttribute('href');
  clearVehicle();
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

image.addEventListener('load', () => {
  snapshotSize.textContent = image.naturalWidth + ' × ' + image.naturalHeight + ' пикс.';
});

image.addEventListener('error', () => {
  snapshotSize.textContent = '—';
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
  if (monitorView.hidden || !preview.open || event.target.closest('form, select') || event.altKey || event.ctrlKey || event.metaKey) return;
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
  if (!response.ok && response.status !== 304) throw new Error('Журнал недоступен');
  return response;
}

function canRefreshEntries() {
  return !entries.contains(document.activeElement) || document.activeElement.matches('.snapshot');
}

let searchTimer;
let entriesRevision = 0;
let loadingEntries = false;
let entriesFailed = false;
let camerasFailed = false;

function updateResults(html) {
  const template = document.createElement('template');
  template.innerHTML = html;
  const nextResults = template.content;
  // Keep the filters in place when a short result would clamp the page's scroll position.
  const top = entries.getBoundingClientRect().top;
  entries.style.minHeight = window.scrollY > 0 && top > 0
    ? Math.max(0, document.documentElement.clientHeight - top) + 'px' : '';

  const body = entries.querySelector('tbody');
  const incoming = nextResults.querySelector('tbody');
  if (!body || !incoming) {
    entries.replaceChildren(nextResults);
    return;
  }

  // Journal records are immutable. Reuse matching rows and their loaded snapshots.
  const rows = Array.from(incoming.rows);
  const wanted = new Set(rows.map(row => row.dataset.id));
  for (const row of Array.from(body.rows)) {
    if (!wanted.has(row.dataset.id)) row.remove();
  }
  // Both lists are sorted by reading time and ID, so retained rows stay in order.
  for (const [index, row] of rows.entries()) {
    const current = body.rows.item(index);
    if (current?.dataset.id !== row.dataset.id) body.insertBefore(row, current);
  }
  entries.querySelector('.count').textContent = body.rows.length;
  const pagination = entries.querySelector('.pagination');
  const links = nextResults.querySelector('.pagination');
  if (links) {
    if (pagination) pagination.replaceWith(links);
    else entries.append(links);
  } else {
    pagination?.remove();
  }
}

async function loadEntries(search = false) {
  const revision = ++entriesRevision;
  loadingEntries = true;
  try {
    const response = await get('/entries' + location.search);
    const rows = await response.text();
    if (revision !== entriesRevision) return;
    entriesFailed = false;
    if (rows === lastEntries || (!search && !canRefreshEntries())) return;
    const focused = document.activeElement.closest('tr[data-id]')?.dataset.id;
    updateResults(rows);
    lastEntries = rows;
    syncPreview();
    if (focused) {
      entries.querySelector('tr[data-id="' + focused + '"] .snapshot')?.focus({preventScroll: true});
    }
  } catch {
    if (revision === entriesRevision) entriesFailed = true;
  } finally {
    if (revision === entriesRevision) loadingEntries = false;
    refreshError.hidden = !entriesFailed && !camerasFailed;
  }
}

function applyFilters() {
  clearTimeout(searchTimer);
  searchTimer = null;
  const url = new URL(location.href);
  url.search = '';
  for (const [name, value] of new FormData(filters)) {
    if (value) url.searchParams.set(name, value);
  }
  history.replaceState(history.state, '', url);
  loadEntries(true);
}

filters.elements.plate.addEventListener('input', () => {
  // Ignore responses for the previous value even during the typing delay.
  entriesRevision++;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(applyFilters, 250);
});
filters.addEventListener('change', event => {
  if (event.target !== filters.elements.plate) applyFilters();
});
filters.addEventListener('submit', event => {
  event.preventDefault();
  applyFilters();
});
monitorView.addEventListener('click', event => {
  if (!event.target.closest('[data-reset-filters]') || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  for (const field of filters.querySelectorAll('input, select')) field.value = '';
  applyFilters();
});

let fpsRevision = 0;
for (const [camera, card] of cards) {
  const picker = card.querySelector('.fps-mode');
  if (!picker) continue;
  const error = card.querySelector('.fps-error');
  picker.dataset.saved = picker.value;
  picker.addEventListener('change', async () => {
    picker.disabled = true;
    error.hidden = true;
    try {
      const response = await fetch(picker.dataset.url, {
        method: 'POST',
        body: new URLSearchParams({camera, fps: picker.value, csrf: picker.dataset.csrf}),
        signal: AbortSignal.timeout(15000),
      });
      if (!response.ok) throw new Error();
      picker.dataset.saved = picker.value;
    } catch {
      picker.value = picker.dataset.saved;
      error.hidden = false;
    } finally {
      fpsRevision++;
      picker.disabled = false;
    }
  });
}

async function refresh() {
  try {
    if (!monitorView.hidden && !document.hidden) {
      const revision = fpsRevision;
      const page = Number(new URLSearchParams(location.search).get('page')) || 1;
      if (page <= 1 && !searchTimer && !loadingEntries && canRefreshEntries()) {
        loadEntries();
      }
      const response = await get('/camera-status');
      const cameras = await response.json();
      for (const camera of cameras) {
        const card = cards.get(camera.id);
        if (!card) continue;
        for (const state of card.querySelectorAll('.state')) {
          state.dataset.state = camera.state;
          state.textContent = camera.label;
        }
        card.querySelector('.performance').textContent = camera.performance;
        const picker = card.querySelector('.fps-mode');
        if (picker && !picker.disabled && revision === fpsRevision) {
          const mode = String(camera.fps_mode ?? 'auto');
          if (picker.value !== mode) picker.value = mode;
          picker.dataset.saved = mode;
        }
        const focusButton = card.querySelector('.focus-open');
        if (focusButton) focusButton.dataset.area = JSON.stringify(camera.focus);
        const diagnostics = card.querySelector('.diagnostics dl');
        if (diagnostics) {
          diagnostics.querySelector('.input-rate').textContent = camera.input_fps.toFixed(1) + ' кадр/с';
          const requested = diagnostics.querySelector('.requested-rate');
          if (requested) requested.textContent = camera.requested_fps + ' кадр/с';
          const bandwidth = diagnostics.querySelector('.bandwidth');
          bandwidth.hidden = !Number.isFinite(camera.input_mbps);
          if (!bandwidth.hidden) bandwidth.querySelector('dd').textContent = camera.input_mbps.toFixed(2) + ' Мбит/с';
          diagnostics.querySelector('.analysis-delay').textContent =
            Number.isFinite(camera.analysis_ms) ? camera.analysis_ms.toFixed(1) + ' мс' : '—';
          diagnostics.querySelector('.detected-count').textContent = camera.detections?.total ?? '—';
          diagnostics.querySelector('.confirmed-count').textContent = camera.detections?.confirmed ?? '—';
          diagnostics.querySelector('.interruptions').textContent = camera.reconnects;
          diagnostics.querySelector('.last-failure').textContent = camera.last_failure || 'Сбоев не было';
          const errors = diagnostics.querySelector('.analysis-errors');
          errors.hidden = !camera.analysis_errors;
          if (!errors.hidden) errors.querySelector('dd').textContent = camera.analysis_errors + ' · ' + camera.last_analysis_error;
        }
      }
      camerasFailed = false;
    }
  } catch (error) {
    camerasFailed = true;
  } finally {
    refreshError.hidden = !entriesFailed && !camerasFailed;
    setTimeout(refresh, 2000);
  }
}

setTimeout(refresh, 2000);
