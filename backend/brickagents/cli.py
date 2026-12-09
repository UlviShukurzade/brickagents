"""`brickagents` command: start the app."""

import argparse
import webbrowser


def main() -> None:
    ap = argparse.ArgumentParser(prog="brickagents", description="Design AI agents visually and watch how they behave.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--reload", action="store_true", help="auto-reload on code changes (development)")
    args = ap.parse_args()

    import uvicorn

    if not args.no_browser:
        webbrowser.open(f"http://{args.host}:{args.port}")
    uvicorn.run("brickagents.server:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
