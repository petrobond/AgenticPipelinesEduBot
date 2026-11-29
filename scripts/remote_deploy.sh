#!/usr/bin/env bash
set -euo pipefail
exec </dev/null

: "${TAG:?TAG is required}"
: "${APP_IMAGE:?APP_IMAGE is required}"
: "${APP_VERSION:?APP_VERSION is required}"

APP_DIR=/opt/agentic-pipelines-edu
cd "$APP_DIR"
mkdir -p backups
STAMP="$(date +%Y%m%d-%H%M%S)"
COMPOSE=(sudo -n docker compose -p litrag --env-file deploy/.env -f deploy/docker-compose.yml)

PREV_IMAGE="$(grep -E '^APP_IMAGE=' deploy/.env | cut -d= -f2- || true)"
PREV_IMAGE="${PREV_IMAGE:-litrag:local}"
echo "$PREV_IMAGE" | sudo -n tee deploy/.previous_image >/dev/null

sudo -n cp -p deploy/.env "backups/deploy.env.$STAMP"
sudo -n chmod 600 "backups/deploy.env.$STAMP"

git fetch --tags origin
git checkout -f "$TAG"

sudo -n sed -i "s|^APP_IMAGE=.*|APP_IMAGE=$APP_IMAGE|" deploy/.env
grep -q '^APP_IMAGE=' deploy/.env || echo "APP_IMAGE=$APP_IMAGE" | sudo -n tee -a deploy/.env >/dev/null
sudo -n sed -i "s|^APP_VERSION=.*|APP_VERSION=$APP_VERSION|" deploy/.env
grep -q '^APP_VERSION=' deploy/.env || echo "APP_VERSION=$APP_VERSION" | sudo -n tee -a deploy/.env >/dev/null
if [ -n "${CORPUS_VERSION:-}" ]; then
  sudo -n sed -i "s|^CORPUS_VERSION=.*|CORPUS_VERSION=$CORPUS_VERSION|" deploy/.env
fi

"${COMPOSE[@]}" pull app bot data || true
"${COMPOSE[@]}" up -d --remove-orphans

ok=0
for _ in $(seq 1 45); do
  body="$(curl -fsS http://localhost:8001/health || true)"
  if echo "$body" | grep -q "\"version\":\"$APP_VERSION\""; then
    ok=1
    break
  fi
  sleep 2
done

if [ "$ok" != "1" ]; then
  echo "health check failed, rolling back image to $PREV_IMAGE"
  sudo -n sed -i "s|^APP_IMAGE=.*|APP_IMAGE=$PREV_IMAGE|" deploy/.env
  "${COMPOSE[@]}" up -d
  exit 1
fi

TOKEN="$(grep -E '^INTERNAL_API_TOKEN=' deploy/.env | cut -d= -f2- || true)"
curl -fsS -X POST http://localhost:8001/api/search \
  -H 'Content-Type: application/json' \
  -H "X-Internal-Token: ${TOKEN}" \
  -d '{"query":"self-healing data pipelines","top_k":1}' \
  | grep -q '"hits"'

sudo -n docker image prune -f >/dev/null 2>&1 || true
echo "deploy ok: $TAG ($APP_VERSION)"
