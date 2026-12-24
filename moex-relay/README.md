# MOEX ISS Relay для BondDate

Небольшой закрытый HTTPS-шлюз: Render обращается к этому сервису, а он запрашивает данные у публичного MOEX ISS. Шлюз не принимает произвольные URL и проксирует только два FORTS endpoint.

## Требования

- VPS с Ubuntu 22.04/24.04 и публичным IPv4.
- Домен или поддомен, A-запись которого указывает на IPv4 VPS (например, `moex-relay.example.com`).
- Открытые входящие TCP-порты 80 и 443. Caddy автоматически получит TLS-сертификат.
- Docker Engine и Docker Compose plugin.

## Развёртывание

1. Установите Docker на VPS по официальной инструкции Docker для Ubuntu.
2. Создайте DNS A-запись для поддомена на IPv4 VPS и дождитесь её обновления.
3. Получите код репозитория на VPS и перейдите в каталог `moex-relay`:

   ```bash
   git clone https://github.com/mainarkler/Bond_date_old.git
   cd Bond_date_old/moex-relay
   ```

4. Создайте файл `.env` на основе примера и задайте настоящий домен и уникальный секрет:

   ```bash
   cp .env.example .env
   openssl rand -hex 32
   nano .env
   ```

   Вставьте сгенерированную строку в `RELAY_API_TOKEN`. Не публикуйте `.env` и не отправляйте токен в чат.

5. Запустите сервис:

   ```bash
   docker compose up -d --build
   docker compose ps
   ```

6. Проверьте публичный health endpoint в браузере: `https://ВАШ-ПОДДОМЕН/health`. Должен вернуться JSON с `"ok": true`.

## Настройка Render

В Render откройте Web Service → Environment и добавьте две переменные:

- `MOEX_PROXY_URL` = `https://ВАШ-ПОДДОМЕН`
- `MOEX_PROXY_TOKEN` = то же значение, что `RELAY_API_TOKEN` на VPS

Сохраните изменения и выполните deploy/restart. После запуска проверьте `/api/v1/vm` или сформируйте VM-отчёт.

## Безопасность и эксплуатация

- Не отключайте TLS-проверку; используйте домен с валидным сертификатом Caddy.
- Не открывайте порт 8000 наружу: наружу доступны только 80/443 через Caddy.
- Храните `.env` только на VPS; ограничьте SSH-доступ и обновляйте ОС/Docker.
- Health endpoint проверяет процесс relay, но не доступность MOEX. Реальная проверка выполняется запросом VM.
- Логи: `docker compose logs -f app` и `docker compose logs -f caddy`.
- Обновление: `git pull` и `docker compose up -d --build`.
