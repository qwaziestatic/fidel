#!/usr/bin/env bash
# Nightly Postgres backup: pg_dump (custom format) into backups/, checked with pg_restore
# --list, files older than KEEP_DAYS (default 7) deleted. Run from cron (deploy/README.md):
#
#   15 3 * * * /usr/bin/bash /opt/fidel/deploy/backup.sh >> /opt/fidel/backups/backup.log 2>&1
#
# COMPOSE overrides the compose command (tests use the development docker-compose.yml).
set -euo pipefail

cd "$(dirname "$0")/.."
COMPOSE=${COMPOSE:-docker compose -f docker-compose.prod.yml}
KEEP_DAYS=${KEEP_DAYS:-7}
BACKUP_DIR=${BACKUP_DIR:-backups}

umask 077
mkdir -p "$BACKUP_DIR"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="$BACKUP_DIR/fidel-$stamp.dump"
part="$out.part"
trap 'rm -f "$part"' EXIT

# The dump streams to the host over stdout, so the file belongs to the user running cron.
# Single quotes on purpose: the variables expand inside the db container, not on the host.
# shellcheck disable=SC2016
$COMPOSE exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' > "$part"
# An unreadable or truncated dump fails here instead of replacing a good one.
$COMPOSE exec -T db pg_restore --list < "$part" > /dev/null
mv "$part" "$out"

# Keep KEEP_DAYS days: -mtime +N matches files at least N+1 days old.
find "$BACKUP_DIR" -maxdepth 1 -name 'fidel-*.dump' -type f -mtime +"$((KEEP_DAYS - 1))" -delete

size=$(du -h "$out" | cut -f1)
kept=$(find "$BACKUP_DIR" -maxdepth 1 -name 'fidel-*.dump' -type f | wc -l)
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) backup ok: $out ($size), $kept kept"
