const monitorView = document.getElementById('monitor');
const entries = document.getElementById('entries');
const refreshError = document.getElementById('refresh-error');
const cards = new Map(Array.from(document.querySelectorAll('[data-camera]'), card => [card.dataset.camera, card]));
const page = Number(new URLSearchParams(location.search).get('page')) || 1;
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
      const results = [get('/camera-status').then(response => response.json())];
      if (page <= 1 && canRefreshEntries()) {
        results.push(get('/entries' + location.search).then(response => response.text()));
      }
      const [cameras, rows] = await Promise.all(results);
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
        const diagnostics = card.querySelector('.diagnostics');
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
    setTimeout(refresh, 2000);
  }
}

setTimeout(refresh, 2000);
