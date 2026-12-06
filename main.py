"""Lightweight Replit entrypoint launching the TalkHier AI Product Dashboard."""

import os
import sys
import uvicorn

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.pm_dashboard:app", host="0.0.0.0", port=port, reload=False)
