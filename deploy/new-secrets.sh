#!/usr/bin/env bash
# Fill the production secrets in .env with new random values, in place, and make .env mode 600.
# Only values still set to a "your-..." placeholder are replaced, so running it twice changes
# nothing. Prints names, never values.
#
#   cp deploy/env.prod.example .env && deploy/new-secrets.sh
#
# Generated: POSTGRES_PASSWORD, BOT_API_KEY, MCP_API_KEY, FEEDBACK_SALT (64 hex characters,
# safe in a database URL). You still type LLM_API_KEY, TELEGRAM_BOT_TOKEN and the rest.
set -euo pipefail

cd "$(dirname "$0")/.."
ENV_FILE=${ENV_FILE:-.env}

if [[ ! -f "$ENV_FILE" ]]; then
    echo "$ENV_FILE not found: cp deploy/env.prod.example $ENV_FILE first" >&2
    exit 1
fi
umask 077
chmod 600 "$ENV_FILE"

for name in POSTGRES_PASSWORD BOT_API_KEY MCP_API_KEY FEEDBACK_SALT; do
    if grep -Eq "^${name}=your-" "$ENV_FILE"; then
        value=$(openssl rand -hex 32)
        # Hex only, so the value needs no escaping in sed.
        sed -i.bak "s/^${name}=your-.*/${name}=${value}/" "$ENV_FILE"
        rm -f "$ENV_FILE.bak"
        echo "generated $name"
    elif grep -Eq "^${name}=." "$ENV_FILE"; then
        echo "kept $name (already set)"
    else
        echo "missing $name in $ENV_FILE" >&2
        exit 1
    fi
done

left=$(grep -Ec '^[A-Z_]+=.*your-' "$ENV_FILE" || true)
echo "$ENV_FILE is mode $(stat -c %a "$ENV_FILE" 2>/dev/null || echo 600); $left placeholder(s) left to fill in:"
grep -Eo '^[A-Z_]+=.*your-' "$ENV_FILE" | cut -d= -f1 | sed 's/^/  /' || true
