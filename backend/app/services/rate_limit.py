"""In-memory sliding-window rate limiter with per-scope isolation and trusted-proxy IP parsing."""

from __future__ import annotations

import ipaddress
import os
import time
from collections import deque

from fastapi import HTTPException, Request, status

_MAX_KEYS_PER_SCOPE = 2048
_buckets: dict[str, dict[str, deque[float]]] = {}

# Domyślnie ufamy nagłówkom proxy wyłącznie gdy połączenie TCP przyszło z lokalnego proxy
# (loopback lub prywatna sieć kontenerowa Docker/Azure Ingress).
_DEFAULT_TRUSTED = (
    "127.0.0.0/8",
    "::1/128",
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
)


def _parse_trusted_nets() -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    raw = os.getenv("TRUSTED_PROXIES", "").strip()
    entries = [x.strip() for x in raw.split(",") if x.strip()] if raw else list(_DEFAULT_TRUSTED)
    nets = []
    for item in entries:
        try:
            nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue
    return nets


_TRUSTED_NETS = _parse_trusted_nets()


def _is_trusted_proxy(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(ip in net for net in _TRUSTED_NETS)


def client_ip(request: Request) -> str:
    """Resolve real client IP safely: honor proxy headers only from trusted proxy hops."""
    peer = request.client.host if request.client else ""
    if not peer or not _is_trusted_proxy(peer):
        return peer or "unknown"

    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        # Prawo-do-lewa: pierwszy adres spoza zaufanych proxy (odporne na dopisanie fałszywego IP na początku)
        parts = [p.strip() for p in forwarded.split(",") if p.strip()]
        for candidate in reversed(parts):
            if not _is_trusted_proxy(candidate):
                return candidate
        if parts:
            return parts[0]

    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        return real_ip.strip()
    return peer


def _prune_scope(scope_map: dict[str, deque[float]], now: float) -> None:
    """Keep per-scope memory bounded without ever evicting other scopes (e.g. auth_login)."""
    if len(scope_map) <= _MAX_KEYS_PER_SCOPE:
        return
    stale = [k for k, dq in scope_map.items() if not dq or now - dq[-1] > 3600]
    for k in stale:
        scope_map.pop(k, None)
    if len(scope_map) > _MAX_KEYS_PER_SCOPE:
        ordered = sorted(scope_map.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0)
        for k, _ in ordered[: len(scope_map) // 2]:
            scope_map.pop(k, None)


def check_rate_limit(scope: str, key: str, max_requests: int, window_seconds: int) -> None:
    """Raise HTTP 429 if `key` exceeded `max_requests` within `window_seconds`."""
    now = time.monotonic()
    scope_map = _buckets.setdefault(scope, {})
    _prune_scope(scope_map, now)
    dq = scope_map.get(key)
    if dq is None:
        dq = deque()
        scope_map[key] = dq
    cutoff = now - window_seconds
    while dq and dq[0] <= cutoff:
        dq.popleft()
    if len(dq) >= max_requests:
        retry_after = max(1, int(window_seconds - (now - dq[0])))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Zbyt wiele zapytań. Spróbuj ponownie za chwilę.",
            headers={"Retry-After": str(retry_after)},
        )
    dq.append(now)


def rate_limit(scope: str, max_requests: int, window_seconds: int):
    """FastAPI dependency enforcing an IP-based rate limit."""

    def _dependency(request: Request) -> None:
        check_rate_limit(scope, client_ip(request), max_requests, window_seconds)

    return _dependency
