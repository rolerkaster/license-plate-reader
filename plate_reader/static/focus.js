(() => {
  const dialog = document.getElementById('focus-dialog');
  const form = dialog.querySelector('form');
  const canvas = dialog.querySelector('canvas');
  const context = canvas.getContext('2d');
  const fields = [...form.querySelectorAll('input[type=number]')];
  const info = dialog.querySelector('[role=status]');
  const remove = document.getElementById('remove-focus');
  const apply = form.querySelector('button[type=submit]');
  const close = dialog.querySelector('.close');
  let button, source, drag, pending = false;
  let generation = 0;

  function values() {
    return fields.map(field => field.valueAsNumber / 100);
  }

  function showMessage(text, error = false) {
    info.textContent = text;
    info.classList.toggle('error', error);
  }

  function draw() {
    if (!source) return;
    const [left, top, right, bottom] = values();
    const w = canvas.width, h = canvas.height;
    const x = Math.round(left * w), y = Math.round(top * h);
    const width = Math.round(right * w) - x, height = Math.round(bottom * h) - y;
    context.drawImage(source, 0, 0);
    const valid = left >= 0 && top >= 0 && right <= 1 && bottom <= 1 &&
      width >= 12 && height >= 12 && (width < w || height < h);
    apply.disabled = !valid || pending;
    if (!valid) {
      showMessage(fields.some(field => field.value) ? 'Выделите часть кадра от 12 × 12 пикселей' : 'Выделите зону на кадре');
      return;
    }
    context.fillStyle = '#09162ab0';
    context.beginPath();
    context.rect(0, 0, w, h);
    context.rect(x, y, width, height);
    context.fill('evenodd');
    const unit = Math.max(1, w / canvas.clientWidth);
    context.strokeStyle = '#80c6ff';
    context.lineWidth = 2 * unit;
    context.strokeRect(x, y, width, height);
    context.fillStyle = 'white';
    for (const cx of [x, x + width]) {
      for (const cy of [y, y + height]) context.fillRect(cx - 3 * unit, cy - 3 * unit, 6 * unit, 6 * unit);
    }
    showMessage(width + ' × ' + height + ' пикс.');
  }

  function select(area) {
    fields.forEach((field, index) => {
      field.value = area ? Number((area[index] * 100).toFixed(3)) : '';
    });
    draw();
  }

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    const clamp = value => Math.max(0, Math.min(value, 1));
    return [clamp((event.clientX - rect.left) / rect.width), clamp((event.clientY - rect.top) / rect.height)];
  }

  canvas.onpointerdown = event => {
    if (!event.isPrimary || event.button !== 0 || pending) return;
    canvas.setPointerCapture(event.pointerId);
    drag = point(event);
    if (apply.disabled) return;
    const [left, top, right, bottom] = values();
    for (const x of [left, right]) {
      for (const y of [top, bottom]) {
        if (Math.abs(drag[0] - x) * canvas.clientWidth < 12 && Math.abs(drag[1] - y) * canvas.clientHeight < 12) {
          drag = [x === left ? right : left, y === top ? bottom : top];
          return;
        }
      }
    }
  };
  canvas.onpointermove = event => {
    if (!drag || !canvas.hasPointerCapture(event.pointerId)) return;
    const [x, y] = point(event);
    select([Math.min(x, drag[0]), Math.min(y, drag[1]), Math.max(x, drag[0]), Math.max(y, drag[1])]);
  };
  canvas.onlostpointercapture = () => { drag = null; };
  fields.forEach(field => { field.oninput = draw; });

  async function open(card) {
    const request = ++generation;
    button = card.querySelector('.focus-open');
    const area = JSON.parse(button.dataset.area);
    remove.hidden = !area;
    dialog.querySelector('h2 span').textContent = card.querySelector('h2').textContent;
    dialog.querySelector('details').open = false;
    canvas.hidden = true;
    apply.disabled = true;
    select(area);
    showMessage('Получаем последний кадр…');
    dialog.showModal();
    const url = new URL(card.querySelector('.feed img').dataset.src);
    url.searchParams.set('quality', 'source');
    url.searchParams.set('overlay', 'separate');
    try {
      const response = await get(url);
      if (response.status !== 200) throw new Error();
      const bitmap = await createImageBitmap(await response.blob());
      if (request !== generation || !dialog.open) return bitmap.close();
      source = bitmap;
      canvas.width = source.width;
      canvas.height = source.height;
      canvas.hidden = false;
      draw();
    } catch {
      if (request === generation) showMessage('Кадр недоступен. Повторите после подключения камеры.', true);
    }
  }

  async function save(action) {
    if (pending) return;
    const disabled = apply.disabled;
    const data = new FormData(form);
    data.set('camera', button.closest('.camera').dataset.camera);
    data.set('action', action);
    const coordinates = values();
    fields.forEach((field, index) => data.set(field.name, coordinates[index]));
    pending = remove.disabled = apply.disabled = close.disabled = true;
    try {
      const response = await fetch(form.action, {method: 'POST', body: data, signal: AbortSignal.timeout(6000)});
      if (response.redirected) return location.assign(response.url);
      const result = await response.json();
      if (!response.ok) return showMessage(result.detail || 'Не удалось сохранить зону.', true);
      button.dataset.area = JSON.stringify(result.focus);
      dialog.close();
    } catch {
      showMessage('Не удалось сохранить зону. Повторите попытку.', true);
    } finally {
      pending = remove.disabled = close.disabled = false;
      apply.disabled = disabled;
    }
  }

  form.onsubmit = event => {
    event.preventDefault();
    if (!apply.disabled) save('set');
  };
  remove.onclick = () => save('reset');
  close.onclick = () => dialog.close();
  dialog.oncancel = event => { if (pending) event.preventDefault(); };
  dialog.onclose = () => {
    generation++;
    source?.close();
    source = drag = null;
    canvas.width = canvas.height = 1;
  };
  document.querySelectorAll('.focus-open').forEach(item => {
    item.onclick = () => open(item.closest('.camera'));
  });
})();
