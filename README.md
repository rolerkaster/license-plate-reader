# Распознавание российских госномеров

Сервис читает госномера с камер ZoneMinder и хранит проезды со снимками в веб-журнале 30 дней. В журнале можно искать по номеру, камере и времени чтения.

## Установка на Linux

Нужны Git, Docker Engine с плагином Compose, доступ к ZoneMinder и подключение к VPN.

```bash
git clone --branch develop https://github.com/rolerkaster/license-plate-reader.git ~/plate-reader
cd ~/plate-reader
cp config.example.json config.json
touch .env
chmod 600 .env config.json
ip -br -4 addr
```

1. В `.env` укажите VPN-адрес сервера с префиксом из вывода последней команды, например `PLATE_VPN=10.10.0.1/24`. Выберите доверенную подсеть, поскольку журнал открывается без пароля.
2. В `config.json` замените `zoneminder.stream_url` на адрес видеопотока и укажите для каждой камеры уникальный `id`, название `name` и номер монитора `monitor`.
3. Если ZoneMinder требует входа, укажите `zoneminder.login_url` и добавьте в `.env` переменные `ZONEMINDER_USER` и `ZONEMINDER_PASSWORD`. Если вход не нужен, удалите `login_url` из `config.json`.

Контейнер читает `config.json` от имени пользователя с UID 1000. Если `id -u` показывает другой UID, дайте доступ командой `setfacl -m u:1000:r config.json`.

## Запуск

```bash
cd ~/plate-reader
docker compose up -d --build
docker compose ps
```

Когда статус станет `healthy`, откройте в VPN адрес `http://<VPN-адрес-сервера>:8080/`. Для примера выше это `http://10.10.0.1:8080/`.
