"""Run the API: python -m fidel.api [--host 0.0.0.0] [--port 8000]."""

from __future__ import annotations

import argparse


def main() -> None:
    import uvicorn

    from fidel.api.app import create_app
    from fidel.api.logs import setup_logging

    parser = argparse.ArgumentParser(description="Fidel API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    setup_logging()
    # proxy_headers off: the app reads X-Forwarded-For itself, only from TRUSTED_PROXIES.
    uvicorn.run(
        create_app(),
        host=args.host,
        port=args.port,
        proxy_headers=False,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
