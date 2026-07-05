"""``python -m nexorion.dashboard`` launcher."""

from __future__ import annotations

import argparse

from .app import run


def main():
    p = argparse.ArgumentParser(description="Launch the Nexorion mission workbench dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    print(f"Nexorion Mission Workbench -> http://{args.host}:{args.port}")
    run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
