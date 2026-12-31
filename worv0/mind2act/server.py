"""Compatibility entry point for the shared control server."""

from worv0.server import ControlServer as Mind2ActModelServer
from worv0.server import Stream, main

__all__ = ["Mind2ActModelServer", "Stream"]

if __name__ == "__main__":
    main()
