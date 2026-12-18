import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from backend import app as api
from backend.api import demos as demos_api
from backend.demos.url_videos import VideoImportError, import_video_url, trim_video_cache, validate_public_url


def public_resolver(_host, port, **_kwargs):
    return [(None, None, None, None, ("93.184.216.34", port))]


class UrlVideoTests(unittest.TestCase):
    def test_import_and_serve_with_range(self):
        payload = b"video-bytes" * 20
        calls = []

        def respond(request):
            calls.append(request.url)
            return httpx.Response(200, headers={"content-type": "video/mp4"}, content=payload)

        with tempfile.TemporaryDirectory() as directory, httpx.Client(transport=httpx.MockTransport(respond)) as client:
            cache = Path(directory)
            video_id, path, name = import_video_url("https://example.org/clip.mp4", cache, client, public_resolver)
            self.assertEqual(name, "clip.mp4")
            self.assertEqual(path.read_bytes(), payload)
            import_video_url("https://example.org/clip.mp4", cache, client, public_resolver)
            self.assertEqual(len(calls), 1)
            with patch.object(demos_api, "VIDEO_CACHE_DIR", cache):
                response = TestClient(api.app).get(
                    f"/api/video-url/{video_id}", headers={"Range": "bytes=0-10"}
                )
            self.assertEqual(response.status_code, 206)
            self.assertEqual(response.content, payload[:11])

    def test_hugging_face_dataset_file_page(self):
        url = ("https://huggingface.co/datasets/jrkhf/so101_wrist_top_cameras_set_2"
               "/blob/main/videos/observation.images.wrist/chunk-000/file-000.mp4")
        requested = []

        def respond(request):
            requested.append(str(request.url))
            return httpx.Response(200, headers={"content-type": "video/mp4"}, content=b"mp4 bytes")

        with tempfile.TemporaryDirectory() as directory, httpx.Client(transport=httpx.MockTransport(respond)) as client:
            cache = Path(directory)
            video_id, path, name = import_video_url(url, cache, client, public_resolver)
            self.assertEqual(requested, [url.replace("/blob/", "/resolve/")])
            self.assertEqual(name, "file-000.mp4")
            self.assertEqual(path.read_bytes(), b"mp4 bytes")
            import_video_url(url.replace("/blob/", "/resolve/"), cache, client, public_resolver)
            self.assertEqual(len(requested), 1)

    def test_rejects_web_pages_and_oversized_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            for content_type, headers in (
                ("text/html", {}),
                ("video/mp4", {"content-length": str(513 * 1024 * 1024)}),
            ):
                def respond(_):
                    return httpx.Response(200, headers={"content-type": content_type, **headers}, content=b"x")
                with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                    with self.assertRaises(VideoImportError):
                        import_video_url("https://example.org/clip.mp4", cache, client, public_resolver)
            self.assertEqual(list(cache.iterdir()), [])

    def test_rejects_private_url_and_redirect(self):
        for url in ("http://127.0.0.1/video.mp4", "http://192.168.1.2/video.mp4",
                    "http://[::1]/video.mp4"):
            with self.assertRaises(VideoImportError):
                validate_public_url(url)

        def redirect(_request):
            return httpx.Response(302, headers={"location": "http://127.0.0.1/private.mp4"})
        with tempfile.TemporaryDirectory() as directory, httpx.Client(transport=httpx.MockTransport(redirect)) as client:
            with self.assertRaises(VideoImportError):
                import_video_url("https://example.org/video.mp4", Path(directory), client, public_resolver)

    def test_public_redirect_is_imported(self):
        requested = []
        def respond(request):
            requested.append(str(request.url))
            if len(requested) == 1:
                return httpx.Response(302, headers={"location": "https://cdn.example.org/file.mp4"})
            return httpx.Response(200, headers={"content-type": "video/mp4"}, content=b"video")
        with tempfile.TemporaryDirectory() as directory, httpx.Client(transport=httpx.MockTransport(respond)) as client:
            _, path, _ = import_video_url("https://example.org/video.mp4", Path(directory), client, public_resolver)
            self.assertEqual(path.read_bytes(), b"video")
        self.assertEqual(requested, ["https://example.org/video.mp4", "https://cdn.example.org/file.mp4"])

    def test_cache_removes_oldest_video(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            old = cache / ("a" * 32 + ".mp4")
            current = cache / ("b" * 32 + ".mp4")
            old.write_bytes(b"old")
            current.write_bytes(b"new")
            with patch("backend.demos.url_videos.MAX_CACHE_BYTES", 3):
                trim_video_cache(cache, current)
            self.assertFalse(old.exists())
            self.assertTrue(current.exists())


if __name__ == "__main__":
    unittest.main()
