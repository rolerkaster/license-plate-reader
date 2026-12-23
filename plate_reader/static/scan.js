const monitorPanel = document.getElementById('monitor');
const filePanel = document.getElementById('file');
const tabs = document.querySelectorAll('.tabs a');
const zone = document.getElementById('drop-zone');
const maxBytes = Number(zone.dataset.maxBytes);
const tooLarge = `Выберите файл до ${maxBytes / (1024 * 1024)} МиБ.`;
const chooser = document.getElementById('file-input');
const detail = document.getElementById('scan-detail');
const clearFile = document.getElementById('clear-file');
const statusLine = document.getElementById('scan-status');
const readings = document.getElementById('readings');
const still = detail.querySelector('img');
const movie = detail.querySelector('video');
const fallback = detail.querySelector('.media span');
let currentScan;
let fileURL;

function switchPanel() {
  const checking = location.hash === '#file';
  monitorPanel.hidden = checking;
  filePanel.hidden = !checking;
  if (!checking) movie.pause();
  for (const link of tabs) {
    if (link.hash === (checking ? '#file' : '#monitor')) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('hashchange', switchPanel);
switchPanel();

function timecode(seconds) {
  const tenths = Math.round(seconds * 10);
  return [Math.floor(tenths / 600), Math.floor(tenths / 10) % 60]
    .map(n => String(n).padStart(2, '0')).join(':') + '.' + tenths % 10;
}

function jpegURL(data) {
  const bytes = Uint8Array.from(atob(data), value => value.charCodeAt(0));
  return URL.createObjectURL(new Blob([bytes], {type: 'image/jpeg'}));
}

function showScene(time) {
  still.src = time.dataset.scene;
  still.alt = 'Кадр из видео · ' + time.textContent;
  still.hidden = false;
  fallback.hidden = true;
}

function readingPhoto(data, title, plate) {
  const link = document.createElement('a');
  link.className = 'reading-photo';
  link.target = '_blank';
  link.rel = 'noopener';
  link.href = jpegURL(data);
  const size = document.createElement('span');
  size.textContent = title;
  const crop = document.createElement('img');
  crop.onload = () => {
    size.textContent = title + ' · ' + crop.naturalWidth + ' × ' + crop.naturalHeight;
  };
  crop.src = link.href;
  crop.alt = title + ' · ' + plate;
  link.append(crop, size);
  return link;
}

function addReading(result) {
  const row = document.createElement('li');
  const label = document.createElement('strong');
  label.className = 'plate';
  label.textContent = result.plate;
  row.append(label);
  if (result.vehicle) row.append(readingPhoto(result.vehicle, 'Автомобиль в кадре', result.plate));
  row.append(readingPhoto(result.jpeg, 'Снимок номера', result.plate));
  if (result.seconds !== null) {
    const time = document.createElement('button');
    time.className = 'timestamp';
    time.textContent = timecode(result.seconds);
    time.title = 'Перейти к моменту в видео';
    time.dataset.scene = jpegURL(result.scene);
    if (movie.hidden && !readings.children.length) showScene(time);
    time.onclick = () => {
      if (movie.hidden) return showScene(time);
      movie.pause();
      movie.currentTime = result.seconds;
    };
    row.append(time);
  }
  readings.append(row);
}

function markScanBusy(busy) {
  for (const button of document.querySelectorAll('.scan-frame')) {
    button.disabled = busy;
    button.title = busy ? 'Уже идёт проверка файла' : 'Распознать видимую часть кадра без записи в журнал';
  }
}

function resetScan() {
  currentScan?.abort();
  currentScan = null;
  markScanBusy(false);
  movie.pause();
  movie.removeAttribute('src');
  movie.load();
  still.removeAttribute('src');
  if (fileURL) URL.revokeObjectURL(fileURL);
  fileURL = null;
  readings.querySelectorAll('img').forEach(img => URL.revokeObjectURL(img.src));
  readings.querySelectorAll('.timestamp').forEach(button => URL.revokeObjectURL(button.dataset.scene));
  readings.replaceChildren();
  movie.hidden = still.hidden = true;
  detail.hidden = true;
  zone.hidden = false;
  fallback.hidden = true;
  chooser.value = '';
}

function showFile(file) {
  const isVideo = file.type.startsWith('video/') || /\.(mov|mp4|webm|mkv|avi)$/i.test(file.name);
  movie.hidden = !isVideo;
  still.hidden = isVideo;
  still.alt = 'Загруженное фото';
  const media = isVideo ? movie : still;
  fileURL = URL.createObjectURL(file);
  media.onerror = () => {
    if (!media.hasAttribute('src')) return;
    media.hidden = true;
    fallback.hidden = false;
    const time = readings.querySelector('.timestamp');
    if (isVideo && time) showScene(time);
  };
  media.src = fileURL;
}

async function scanFile(file) {
  if (!file || currentScan) return;
  if (filePanel.hidden) location.hash = 'file';
  resetScan();
  zone.hidden = true;
  detail.hidden = false;
  document.getElementById('file-name').textContent = file.name;
  statusLine.className = 'pending';
  statusLine.textContent = 'Загрузка файла…';
  clearFile.textContent = 'Отменить';
  const controller = new AbortController();
  currentScan = controller;
  markScanBusy(true);
  try {
    if (file.size > maxBytes) throw new Error(tooLarge);
    if (!file.size) throw new Error('Файл пуст.');
    showFile(file);
    const response = await fetch(zone.dataset.url, {
      method: 'POST', body: file, signal: controller.signal,
      headers: {'X-CSRF-Token': zone.dataset.csrf}
    });
    if (response.redirected) {
      location.assign(response.url);
      return;
    }
    if (response.status === 413) throw new Error(tooLarge);
    if (response.status === 409) throw new Error('Уже идёт проверка. Повторите через несколько секунд.');
    if (response.status === 415) throw new Error('Формат файла не поддерживается.');
    if (!response.ok) throw new Error('Не удалось загрузить файл. Обновите страницу и повторите.');
    statusLine.textContent = 'Распознавание…';
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '';
    let finished = false;
    while (true) {
      const {value, done} = await reader.read();
      if (controller.signal.aborted) return;
      if (done) break;
      const lines = (buffer + value).split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        const result = JSON.parse(line);
        if (result.error) throw new Error(result.error);
        if (result.plate) addReading(result);
        if (result.position !== undefined) statusLine.textContent = 'Проверено до ' + timecode(result.position);
        if (result.done) finished = true;
      }
    }
    if (!finished) throw new Error('Проверка прервалась. Попробуйте ещё раз.');
    statusLine.className = '';
    statusLine.textContent = readings.children.length
      ? 'Найдено номеров · ' + readings.children.length
      : 'Номер не прочитан. Попробуйте более крупный или чёткий кадр.';
  } catch (error) {
    if (controller.signal.aborted) return;
    statusLine.className = 'error';
    statusLine.textContent = error instanceof TypeError ? 'Нет связи с сервисом. Повторите попытку.' : error.message;
  } finally {
    if (controller === currentScan) {
      clearFile.textContent = 'Другой файл';
      currentScan = null;
      markScanBusy(false);
    }
  }
}

clearFile.onclick = () => {
  resetScan();
  document.getElementById('choose').focus();
};
document.getElementById('choose').onclick = () => chooser.click();
chooser.onchange = () => scanFile(chooser.files[0]);
document.addEventListener('paste', event => {
  if (event.clipboardData.files.length) {
    event.preventDefault();
    scanFile(event.clipboardData.files[0]);
  }
});
document.addEventListener('dragover', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  zone.classList.add('dragging');
});
document.addEventListener('dragleave', event => {
  if (!event.relatedTarget) zone.classList.remove('dragging');
});
document.addEventListener('drop', event => {
  event.preventDefault();
  zone.classList.remove('dragging');
  scanFile(event.dataTransfer.files[0]);
});
