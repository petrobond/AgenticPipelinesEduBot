# Russian Trusted CA certificates

Публичные корневые сертификаты, необходимые для TLS-соединения с API GigaChat
(`ngw.devices.sberbank.ru`, `api.giga.chat`). Источник — официальный дистрибутив
«Russian Trusted Sub CA» / «Russian Trusted Root CA» (Минцифры России).
Сертификаты не являются секретом и распространяются как публичные.

- `russian_trusted_root_ca.crt` — корневой сертификат;
- `russian_trusted_sub_ca.crt` — промежуточный.

Использование: `GIGACHAT_CA_BUNDLE=deploy/certs/russian_trusted_root_ca.crt`.
В Dockerfile сертификаты дополнительно устанавливаются в системное хранилище.
