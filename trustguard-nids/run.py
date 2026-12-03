#!/usr/bin/env python3
"""Start the TrustGuard-NIDS web app:  python run.py  ->  http://127.0.0.1:8000"""
import argparse
import threading
import time
import webbrowser

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description="TrustGuard-NIDS web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    a = ap.parse_args()
    if not a.no_browser:
        threading.Thread(target=lambda: (time.sleep(1.5), webbrowser.open(f"http://{a.host}:{a.port}")), daemon=True).start()
    uvicorn.run("trustguard.api.server:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
