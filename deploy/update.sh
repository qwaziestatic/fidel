#!/usr/bin/env bash
# Update (or roll back) the running release to a version tag:
#
#   deploy/update.sh v0.2.0
#
# 1. back up the database (deploy/backup.sh), 2. pull the tag's images, 3. apply new SQL
# migrations from the new API image, 4. write FIDEL_VERSION to .env, 5. recreate the
# containers and wait until they are healthy, then recreate Caddy so it reads the Caddyfile this
# update unpacked. A failure in steps 1-3 leaves .env and the
# running containers as they were. Migrations only go forward: rolling back past one means
# restoring the backup taken in step 1 (deploy/README.md, "Roll back").
set -euo pipefail

cd "$(dirname "$0")/.."
COMPOSE=${COMPOSE:-docker compose -f docker-compose.prod.yml}
ENV_FILE=${ENV_FILE:-.env}

tag=${1:-}
if [[ ! "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "usage: deploy/update.sh vMAJOR.MINOR.PATCH (a release tag; never latest)" >&2
    exit 2
fi
previous=$(grep -E '^FIDEL_VERSION=' "$ENV_FILE" | cut -d= -f2- || true)
echo "== $previous -> $tag"

echo "== 1/5 backup"
bash deploy/backup.sh

echo "== 2/5 pull $tag"
# A variable in the environment beats the one in .env, so nothing changes until step 4.
FIDEL_VERSION=$tag $COMPOSE pull api bot

echo "== 3/5 migrations"
FIDEL_VERSION=$tag $COMPOSE run --rm migrate

echo "== 4/5 .env: FIDEL_VERSION=$tag"
sed -i.bak "s/^FIDEL_VERSION=.*/FIDEL_VERSION=$tag/" "$ENV_FILE"
rm -f "$ENV_FILE.bak"
chmod 600 "$ENV_FILE"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $previous -> $tag" >> deploy/releases.log

echo "== 5/5 restart"
$COMPOSE up -d --wait --wait-timeout 300
# deploy/Caddyfile is a single-file bind mount. Unpacking a release replaces the file (a new
# inode), but the container still sees the old one, and `up -d` does not recreate Caddy when
# only the file changed. A new container mounts the current file. Certificates stay in the
# caddy_data volume; HTTPS is down for a second or two.
$COMPOSE up -d --wait --wait-timeout 60 --force-recreate --no-deps caddy
$COMPOSE ps
echo "== running $tag (previous: $previous). Roll back: deploy/update.sh $previous"
