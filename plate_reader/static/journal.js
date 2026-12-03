const entries = document.getElementById('entries');
const refreshError = document.getElementById('refresh-error');
const cards = new Map(Array.from(document.querySelectorAll('[data-camera]'), card => [card.dataset.camera, card]));
const page = Number(new URLSearchParams(location.search).get('page')) || 1;
let lastEntries = null;

async function get(path) {
  const response = await fetch(path, {cache: 'no-store', signal: AbortSignal.timeout(6000)});
  if (response.redirected) {
    location.assign(response.url);
    throw new Error('Сеанс завершён');
  }
  if (!response.ok) throw new Error('Журнал недоступен');
  return response;
}

async function refresh() {
  try {
    if (document.visibilityState === 'visible') {
      const results = [get('/camera-status').then(response => response.json())];
      if (page <= 1 && !entries.contains(document.activeElement)) {
        results.push(get('/entries' + location.search).then(response => response.text()));
      }
      const [cameras, rows] = await Promise.all(results);
      for (const camera of cameras) {
        const card = cards.get(camera.id);
        if (!card) continue;
        const state = card.querySelector('.state');
        state.dataset.state = camera.state;
        state.textContent = camera.label;
        card.querySelector('.performance').textContent = camera.performance;
      }
      if (rows !== undefined && rows !== lastEntries && !entries.contains(document.activeElement)) {
        entries.innerHTML = rows;
        lastEntries = rows;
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
