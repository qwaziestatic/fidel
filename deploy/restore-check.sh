#!/usr/bin/env bash
# Restore a backup into a scratch database next to the live one, compare row counts, drop it.
# Proves a dump can actually be restored, without touching the live database.
#
#   deploy/restore-check.sh                          # the newest backups/fidel-*.dump
#   deploy/restore-check.sh backups/fidel-....dump   # a given dump
#
# Exit status 0 only if the restore succeeds and the corpus counts (documents, chunks,
# embedded chunks, embedding models, migrations) equal the live database's.
set -euo pipefail

cd "$(dirname "$0")/.."
COMPOSE=${COMPOSE:-docker compose -f docker-compose.prod.yml}
SCRATCH=${SCRATCH:-fidel_restore_check}

dump=${1:-$(find "${BACKUP_DIR:-backups}" -maxdepth 1 -name 'fidel-*.dump' -type f | sort | tail -n 1)}
if [[ -z "$dump" || ! -s "$dump" ]]; then
    echo "no backup to check (backups/fidel-*.dump)" >&2
    exit 1
fi
if [[ ! "$SCRATCH" =~ ^fidel_[a-z_]+$ ]]; then
    echo "refusing scratch database name $SCRATCH" >&2
    exit 1
fi

psql_in() {  # psql_in <database>: run SQL from stdin as the Postgres user
    $COMPOSE exec -T db sh -c "psql -U \"\$POSTGRES_USER\" -d '$1' -v ON_ERROR_STOP=1 -q -At -F'|'"
}

echo "checking $dump"
echo "DROP DATABASE IF EXISTS $SCRATCH; CREATE DATABASE $SCRATCH;" | psql_in postgres
trap 'echo "DROP DATABASE IF EXISTS $SCRATCH;" | psql_in postgres || true' EXIT

$COMPOSE exec -T db sh -c \
    "pg_restore -U \"\$POSTGRES_USER\" -d '$SCRATCH' --no-owner --exit-on-error" < "$dump"

# Single quotes on purpose: $POSTGRES_DB expands inside the db container, not on the host.
# shellcheck disable=SC2016
live_db=$($COMPOSE exec -T db sh -c 'printf %s "$POSTGRES_DB"')
restored=$(psql_in "$SCRATCH" < deploy/counts.sql)
live=$(psql_in "$live_db" < deploy/counts.sql)

status=0
printf '%-18s %-44s %s\n' "count" "restored" "live"
while IFS='|' read -r name value; do
    live_value=$(printf '%s\n' "$live" | awk -F'|' -v n="$name" '$1 == n { print $2 }')
    mark=""
    case "$name" in
        bot_questions | feedback) ;;  # these grow after the dump was taken
        *) if [[ "$value" != "$live_value" ]]; then mark="  <- differs"; status=1; fi ;;
    esac
    printf '%-18s %-44s %s%s\n' "$name" "${value:0:44}" "${live_value:0:44}" "$mark"
done <<< "$restored"

if [[ $status -eq 0 ]]; then
    echo "restore ok: corpus counts match the live database"
else
    echo "restore check FAILED: corpus counts differ" >&2
fi
exit $status
