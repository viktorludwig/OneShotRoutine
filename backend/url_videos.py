"""Import direct video-file URLs for same-origin frame capture in the browser."""

from __future__ import annotations

import hashlib
import ipaddress
import socket
import threading
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit
from uuid import uuid4

import httpx


MAX_VIDEO_BYTES = 512 * 1024 * 1024
MAX_CACHE_BYTES = 2 * 1024 * 1024 * 1024
MAX_REDIRECTS = 5
cache_lock = threading.Lock()
VIDEO_TYPES = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".m4v": "video/mp4",
}
CONTENT_SUFFIXES = {
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/x-m4v": ".m4v",
}


class VideoImportError(ValueError):
    pass


def resolve_video_url(url: str) -> str:
    """Turn Hugging Face dataset file pages into downloadable file URLs."""
    parsed = urlsplit(url)
    parts = parsed.path.split("/")
    if (parsed.hostname in {"huggingface.co", "www.huggingface.co"}
            and len(parts) > 6 and parts[1] == "datasets" and parts[4] == "blob"):
        parts[4] = "resolve"
        return urlunsplit(parsed._replace(path="/".join(parts), fragment=""))
    return url


def validate_public_url(url: str, resolver=socket.getaddrinfo) -> None:
    parsed = urlsplit(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise VideoImportError("Ungültiger Video-URL-Port") from exc
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username or parsed.password or port == 0):
        raise VideoImportError("Bitte eine öffentliche HTTP- oder HTTPS-Video-URL eingeben")
    try:
        literal = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        literal = None
    if literal is not None and not literal.is_global:
        raise VideoImportError("Video-URL darf nicht auf lokale oder private Adressen zeigen")
    try:
        addresses = resolver(parsed.hostname, port or (443 if parsed.scheme == "https" else 80),
                             type=socket.SOCK_STREAM)
    except (OSError, ValueError) as exc:
        raise VideoImportError(f"Video-Host konnte nicht aufgelöst werden: {exc}") from exc
    if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise VideoImportError("Video-URL darf nicht auf lokale oder private Adressen zeigen")


def trim_video_cache(cache_dir: Path, keep: Path) -> None:
    with cache_lock:
        files = [path for path in cache_dir.iterdir() if path.is_file() and path.suffix in VIDEO_TYPES]
        total = sum(path.stat().st_size for path in files)
        for path in sorted(files, key=lambda item: item.stat().st_mtime):
            if total <= MAX_CACHE_BYTES:
                break
            if path == keep:
                continue
            size = path.stat().st_size
            path.unlink(missing_ok=True)
            total -= size


def import_video_url(
    url: str, cache_dir: Path, client: httpx.Client | None = None,
    resolver=socket.getaddrinfo,
) -> tuple[str, Path, str]:
    """Download an MP4/WebM/MOV file, bounded to 512 MiB."""
    url = resolve_video_url(url.strip())
    validate_public_url(url, resolver)
    parsed = urlsplit(url)
    name = Path(unquote(parsed.path)).name or "Video"
    suffix = Path(name).suffix.lower()
    cache_dir.mkdir(parents=True, exist_ok=True)
    video_id = hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]
    for existing in cache_dir.glob(f"{video_id}.*"):
        if existing.suffix in VIDEO_TYPES and existing.is_file():
            existing.touch()
            return video_id, existing, name

    own_client = client is None
    if own_client:
        client = httpx.Client(follow_redirects=False, trust_env=False,
                              timeout=httpx.Timeout(30.0, connect=10.0))
    part = cache_dir / f"{video_id}.{uuid4().hex}.part"
    try:
        current_url = url
        for redirect_count in range(MAX_REDIRECTS + 1):
            validate_public_url(current_url, resolver)
            with client.stream("GET", current_url, follow_redirects=False) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location or redirect_count == MAX_REDIRECTS:
                        raise VideoImportError("Zu viele oder ungültige Video-Weiterleitungen")
                    current_url = urljoin(current_url, location)
                    continue
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                chosen_suffix = CONTENT_SUFFIXES.get(content_type) or (suffix if suffix in VIDEO_TYPES else None)
                if content_type.startswith("text/") or chosen_suffix is None:
                    raise VideoImportError("Die URL muss auf eine MP4-, WebM- oder MOV-Datei zeigen")
                declared_size = response.headers.get("content-length")
                if declared_size:
                    try:
                        declared_bytes = int(declared_size)
                    except ValueError as exc:
                        raise VideoImportError("Ungültige Größenangabe der Video-URL") from exc
                    if declared_bytes > MAX_VIDEO_BYTES:
                        raise VideoImportError("Video ist größer als 512 MiB")
                size = 0
                with part.open("wb") as output:
                    for chunk in response.iter_bytes(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_VIDEO_BYTES:
                            raise VideoImportError("Video ist größer als 512 MiB")
                        output.write(chunk)
                if not size:
                    raise VideoImportError("Die URL lieferte ein leeres Video")
                break
        target = cache_dir / f"{video_id}{chosen_suffix}"
        part.replace(target)
        trim_video_cache(cache_dir, target)
        return video_id, target, name
    except (httpx.HTTPError, OSError) as exc:
        raise VideoImportError(f"Video konnte nicht geladen werden: {exc}") from exc
    finally:
        part.unlink(missing_ok=True)
        if own_client:
            client.close()


def cached_video_path(video_id: str, cache_dir: Path) -> Path:
    if len(video_id) != 32 or any(char not in "0123456789abcdef" for char in video_id):
        raise FileNotFoundError("Ungültige Video-ID")
    for path in cache_dir.glob(f"{video_id}.*"):
        if path.suffix in VIDEO_TYPES and path.is_file():
            return path
    raise FileNotFoundError("Video nicht im Cache gefunden")
