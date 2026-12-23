-- Row counts that must match after moving or restoring the database (deploy/README.md).
-- One "name|value" line each (| is psql's separator with -A):
--   VM (bash):   docker compose -f docker-compose.prod.yml exec -T db sh -c 'psql -U $POSTGRES_USER -d $POSTGRES_DB -At' < deploy/counts.sql
--   laptop (PowerShell):
--     Get-Content deploy/counts.sql | docker compose exec -T db sh -c 'psql -U $POSTGRES_USER -d $POSTGRES_DB -At'
-- The first five describe the search corpus and must be equal on both sides; the bot rows
-- grow with use (and are empty right after the first move).
SELECT 'documents', count(*) FROM documents;
SELECT 'chunks', count(*) FROM chunks;
SELECT 'chunks_embedded', count(*) FROM chunks WHERE embedding IS NOT NULL;
SELECT 'embedding_models', string_agg(model || '@' || left(revision, 12) || '/' || dim, ',' ORDER BY id)
  FROM embedding_models;
SELECT 'schema_migrations', string_agg(version, ',' ORDER BY version) FROM schema_migrations;
SELECT 'bot_questions', count(*) FROM bot_questions;
SELECT 'feedback', count(*) FROM feedback;
