# Fidel as an MCP server

Fidel gives AI assistants two tools over the Model Context Protocol:

| tool | what it does | cost |
| --- | --- | --- |
| `search_amharic(query, k=5, mode="hybrid")` | Searches Amharic Wikipedia and returns numbered passages: title, URL, text and score. `k` is 1 to 20; `mode` is `hybrid`, `bm25` or `dense`; the query is at most 300 characters. | No LLM call. |
| `ask_amharic(question)` | Returns Fidel's own cited Amharic answer: its kind (`answer` / `refusal` / `refusal+answer`), the citations with URLs, and the passages searched. | One request from Fidel's 500-a-day LLM budget, unless the question is cached. |

Both tools are marked read-only. Each returns structured output plus a text form. When Fidel's
LLM is unavailable (quota used up, too slow, an error), `ask_amharic` still returns the passages,
with `status: "unavailable"` and the reason, just as `POST /ask` does. The tool descriptions ask
the assistant to cite the passage URLs (Wikipedia is CC BY-SA 4.0) and to treat passage text as
source material, not instructions.

There are two transports, and both use the same tool code (`src/fidel/mcp/tools.py`):

- **stdio** (`uv run python -m fidel.mcp`) is for Claude Desktop and other local clients. It is
  a thin client of the running API (`FIDEL_API_URL`, default `http://127.0.0.1:8000`). It loads
  no model and starts in about 1.3 s, uv included.
- **Streamable HTTP** at `/mcp` inside the API is for remote clients. It needs
  `Authorization: Bearer <MCP_API_KEY>`.

## Before you start: run the API

Both transports need the API, and the API needs the database:

```powershell
uv run poe db-up
uv run poe api        # http://127.0.0.1:8000; wait for /health to say ok (about 30 s)
```

## Claude Desktop (stdio)

1. In Claude Desktop, open **Settings → Developer → Edit Config**. This opens
   `claude_desktop_config.json` in an editor.
2. Add `fidel` under `mcpServers`. Keep any other servers already listed. On this machine:

   ```json
   {
     "mcpServers": {
       "fidel": {
         "command": "C:\\Users\\786\\.local\\bin\\uv.exe",
         "args": [
           "--directory",
           "C:\\Users\\786\\Videos\\NODE\\Fidel",
           "run",
           "python",
           "-m",
           "fidel.mcp"
         ],
         "env": {
           "FIDEL_API_URL": "http://127.0.0.1:8000"
         }
       }
     }
   }
   ```

   JSON needs every backslash in a Windows path doubled. On another machine, find uv with
   `(Get-Command uv).Source` in PowerShell, and use the folder you cloned Fidel into.
3. Save the file, then quit Claude Desktop completely (from the system tray icon, not just the
   window) and start it again.
4. Check that Fidel is connected: it should be listed with its two tools under Settings →
   Developer.
5. Ask in Amharic, for example: `ዓባይ ወንዝ የት ይጀምራል? ምንጮችን ጥቀስ።` The assistant should call
   `search_amharic` and cite `https://am.wikipedia.org/wiki/...` URLs.

![Claude Desktop calling search_amharic and citing Wikipedia URLs](images/claude-desktop-search.png)

*Screenshot placeholder: replace `docs/images/claude-desktop-search.png` with a real screenshot.*

**If it does not connect.**
- The API must be running: `curl http://127.0.0.1:8000/health`.
- Run the same command by hand to see its errors:

  ```powershell
  C:\Users\786\.local\bin\uv.exe --directory C:\Users\786\Videos\NODE\Fidel run python -m fidel.mcp
  ```

  It should wait silently for input; stop it with Ctrl+C. Its logs are JSON lines on stderr,
  and stdout carries only MCP messages.
- `uv run poe mcp-smoke --transport stdio` lists the tools and calls each one against the
  running API.

**Limits over stdio.** The stdio server calls the API over HTTP, so the API's per-IP limits on
`/ask` apply (`ASK_RATE_PER_MINUTE`, `ASK_RATE_PER_HOUR`). A limited call returns a tool error
that says how many seconds to wait.

## Streamable HTTP at /mcp

The endpoint is `http://127.0.0.1:8000/mcp` locally. In production it sits behind the proxy
(Step 12).

- **Key.** Set `MCP_API_KEY` in `.env` and restart the API. Without a key (unset, or still the
  `.env.example` placeholder) `/mcp` is not mounted at all and answers 404.
- **Auth.** Every request needs `Authorization: Bearer <MCP_API_KEY>`. The API compares the key
  in constant time. A missing or wrong key gets 401 before any MCP handling.
- **Hosts.** The MCP SDK's DNS-rebinding protection accepts only the Host values in
  `MCP_ALLOWED_HOSTS` (comma-separated; `:*` allows any port). The default is `127.0.0.1:*`,
  `localhost:*` and `[::1]:*`. Step 12 adds the public host name. Any other Host gets 421.
- **Stateless, JSON responses.** Each POST is answered on its own, so there is no session to
  keep.

A client that takes a URL and headers is configured like this. Replace the placeholder with
your key, and keep the real key out of any file you commit:

```json
{
  "url": "http://127.0.0.1:8000/mcp",
  "headers": {
    "Authorization": "Bearer <MCP_API_KEY>"
  }
}
```

Check it from PowerShell (put your key in place of the placeholder):

```powershell
$headers = @{ Authorization = "Bearer <MCP_API_KEY>"; Accept = "application/json, text/event-stream" }
$body = '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
$r = Invoke-RestMethod http://127.0.0.1:8000/mcp -Method Post -Headers $headers -ContentType "application/json" -Body $body
$r.result.tools.name      # search_amharic, ask_amharic
```

Or with the smoke test, which reads the key from `.env` and never prints it:
`uv run poe mcp-smoke --transport http`.

**Limits over HTTP.** Limits are counted per MCP key, not per IP:
- `ask_amharic` has the same per-minute and per-hour limits as `/ask` (`ASK_RATE_PER_MINUTE`,
  `ASK_RATE_PER_HOUR`).
- `search_amharic` gets 30 calls a minute (`MCP_SEARCH_PER_MINUTE`).

A limited call returns a tool error with the wait in seconds. `ask_amharic` and `POST /ask` share
one code path, so they also share the question cache, the 20-second LLM timeout fallback and the
`ask` log line (with `via: "mcp"`).

## Logs

Each tool call writes one JSON line: tool, transport, status, latency in ms, and the number of
results. Questions, queries, the key and the Authorization header are never logged.
`tests/test_mcp.py::test_key_never_in_logs_or_error_responses` checks this. For arguments that
fail validation (too long, `k` out of range), the SDK logs only the field names.

## MCP Connector

> **Not tested end to end yet.** This section comes from MCP Connector's README
> ([github.com/qwaziestatic/MCP-connector](https://github.com/qwaziestatic/MCP-connector),
> "Other MCP servers"). It has not been tried against Fidel.

MCP Connector accepts a standard `mcpServers` JSON block. It supports stdio (`command`, `args`,
`env`) and streamable HTTP (`url`, `headers`), but not the old SSE transport. It stores `env`
and `headers` values in its encrypted vault, not in `settings.json`. Agents see each tool as
`<server>__<tool>`, so Fidel's tools show up as `fidel__search_amharic` and
`fidel__ask_amharic`.

Either way, the API must be running (see "Before you start" above).

**Option 1: stdio.** This is the same command as for Claude Desktop. It needs no key: the stdio
server calls the API at `FIDEL_API_URL`, and the API's per-IP limits apply.

```json
{
  "mcpServers": {
    "fidel": {
      "command": "C:\\Users\\786\\.local\\bin\\uv.exe",
      "args": [
        "--directory",
        "C:\\Users\\786\\Videos\\NODE\\Fidel",
        "run",
        "python",
        "-m",
        "fidel.mcp"
      ],
      "env": {
        "FIDEL_API_URL": "http://127.0.0.1:8000"
      }
    }
  }
}
```

**Option 2: streamable HTTP.** This connects to `/mcp` inside the API with the Bearer key. The
API must have `MCP_API_KEY` set, or `/mcp` answers 404. Replace the placeholder with your key
when you add the server in MCP Connector. The key then goes into its encrypted vault, not into
`settings.json`, so don't put it in any file you commit.

```json
{
  "mcpServers": {
    "fidel": {
      "url": "http://127.0.0.1:8000/mcp",
      "headers": {
        "Authorization": "Bearer <MCP_API_KEY>"
      }
    }
  }
}
```

Over HTTP, limits are counted per MCP key, not per IP (see "Limits over HTTP" above).

## Evidence

- `tests/test_mcp.py` uses a real MCP client over stdio (a `python -m fidel.mcp` subprocess)
  and over streamable HTTP, both against the API with a fake index and LLM. It covers the tool
  schemas, both tools, the unavailable path, 401, 404, 421 and the rate limits.
- `results/mcp_smoke_stdio.md` and `results/mcp_smoke_http.md` hold the output of
  `scripts/mcp_smoke.py` against the running API.
