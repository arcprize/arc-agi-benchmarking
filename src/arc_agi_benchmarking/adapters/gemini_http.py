"""HTTP transport settings for long-running Gemini requests."""

import os
import socket
from functools import lru_cache
from urllib.request import getproxies

import httpx
import httpx2


@lru_cache(maxsize=1)
def _keepalive_socket_options() -> tuple[tuple[int, int, int], ...]:
    candidates = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    # macOS names the idle interval TCP_KEEPALIVE instead of TCP_KEEPIDLE.
    idle_option = getattr(socket, "TCP_KEEPIDLE", None)
    if idle_option is None:
        idle_option = getattr(socket, "TCP_KEEPALIVE", None)
    if idle_option is not None:
        candidates.append((socket.IPPROTO_TCP, idle_option, 60))
    for name, value in (("TCP_KEEPINTVL", 15), ("TCP_KEEPCNT", 4)):
        option = getattr(socket, name, None)
        if option is not None:
            candidates.append((socket.IPPROTO_TCP, option, value))

    # Defined constants can still be unsupported by the running kernel. Check
    # once on an unconnected socket so optional tuning cannot break requests.
    accepted = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            for option in candidates:
                try:
                    probe.setsockopt(*option)
                except OSError:
                    if option == candidates[0]:
                        return ()
                else:
                    accepted.append(option)
    except OSError:
        return ()
    return tuple(accepted)


def gemini_http_client_args() -> dict[str, object]:
    """Enable keepalive while preserving backend and environment proxy routing."""
    # Supplying a transport disables httpx's automatic environment proxy setup.
    # Retain SDK defaults for proxied connections rather than bypassing a proxy.
    proxies = getproxies()
    if any(proxies.get(scheme) for scheme in ("http", "https", "all")):
        return {}
    options = _keepalive_socket_options()
    if not options:
        return {}
    # Both clients are pinned dependencies. Match SDK 3's httpx2 default and
    # continue honoring its explicit legacy-backend environment override.
    backend = os.environ.get("GOOGLE_GENAI_HTTP_CLIENT", "").strip().lower()
    client = httpx if backend == "httpx" else httpx2
    return {"transport": client.HTTPTransport(socket_options=options)}
