"""A project's icon as a picture (2026-12-18).

The owner or an admin uploads a picture (POST /api/agent/icon_image {domain, image, crop?}); it is cut square
(a given crop, else the centred square), stored as a 256 x 256 JPEG without EXIF and shown in a frame instead of
the emoji: on the card at /, in the project page header and as icon_url in /api/domains. remove: true takes it
away and the emoji shows again.

Run:  python -m pytest tests/test_project_icon_image.py     (or) python tests/test_project_icon_image.py
"""
import base64
import json
import os
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TMP = pathlib.Path(tempfile.mkdtemp(prefix="project_icon_image_"))
os.environ["REPO_ROOT"] = str(TMP)
(TMP / "dashpass").write_text("test-pass\n")
os.environ["DASHPASS_FILE"] = str(TMP / "dashpass")
os.environ["DASH_USER"] = "tester"
os.environ["ROBOFLOW_KEY_FILE"] = str(TMP / "no_roboflow_key")
os.environ["PROJECT_ICONS_DIR"] = str(TMP / "icons")
os.environ["DASH_NO_WARMERS"] = "1"
(TMP / "results" / "framework").mkdir(parents=True, exist_ok=True)
(TMP / "results" / "framework" / "dataset_registry.json").write_text('{"datasets": {}}')

from weed_optimizer_framework.tools import db as _db  # noqa: E402


class _R:
    def __init__(self, n):
        self.matched_count = n


class _Coll:
    def __init__(self):
        self.docs = {}

    def find(self, q=None):
        return [dict(d) for d in self.docs.values()]

    def find_one(self, q):
        d = self.docs.get(q.get("_id"))
        return dict(d) if d else None

    def update_one(self, q, upd):
        d = self.docs.get(q.get("_id"))
        if d is None:
            return _R(0)
        d.update(upd.get("$set") or {})
        return _R(1)

    def insert_one(self, doc):
        self.docs.setdefault(doc.get("_id"), dict(doc))


class _FakeDB:
    def __init__(self):
        self.colls = {}

    def __getitem__(self, name):
        return self.colls.setdefault(name, _Coll())


FAKE = _FakeDB()
DOMS = FAKE[_db.COLL_DOMAINS]
DOMS.docs["unitree_go2"] = {"_id": "unitree_go2", "display_name": "Unitree Go2",
                            "owner": "owner@example.org", "agents": []}
DOMS.docs["unitree_r1"] = {"_id": "unitree_r1", "display_name": "Unitree R1",
                           "owner": "owner@example.org", "agents": []}
DOMS.docs["weed"] = {"_id": "weed", "display_name": "Weed Detection", "owner": "system"}
_db._get_db = lambda: FAKE
_db.list_slugs = lambda *a, **k: []

from weed_optimizer_framework.tools import dashboard_server as D  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(D.app)
client.headers["Authorization"] = "Basic " + base64.b64encode(b"tester:test-pass").decode()
D._can_manage_agent = lambda actor, dom: bool(dom) and dom.get("_id") != "unitree_r1"


from PIL import Image  # noqa: E402
import io  # noqa: E402


def _png(w, h, left=(200, 30, 30), right=(30, 30, 200), orientation=None):
    im = Image.new("RGB", (w, h), right)
    im.paste(Image.new("RGB", (w // 2, h), left), (0, 0))
    buf = io.BytesIO()
    if orientation:
        ex = Image.Exif()
        ex[274] = orientation
        im.save(buf, "JPEG", exif=ex.tobytes())
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_picture_is_cut_square_and_shown_on_card_page_and_api():
    DOMS.docs["unitree_go2"]["icon"] = "\U0001F415"
    r = client.post("/api/agent/icon_image", json={"domain": "unitree_go2", "image": _png(1200, 600, orientation=None)})
    assert r.status_code == 200, r.text
    url = r.json()["url"]
    assert url.startswith("/project_icon/unitree_go2?v=")
    im = Image.open(TMP / "icons" / "unitree_go2.jpg")
    assert im.size == (256, 256) and im.format == "JPEG" and not dict(im.getexif())
    px_l, px_r = im.getpixel((10, 128)), im.getpixel((245, 128))
    assert px_l[0] > 150 and px_r[2] > 150            # centred square: half red, half blue
    g = client.get("/project_icon/unitree_go2")
    assert g.status_code == 200 and g.headers["content-type"] == "image/jpeg"
    home = client.get("/").text
    assert '<div class="ic"><img class="picon" src="%s"' % url in home and '<div class="ic">\U0001F415</div>' not in home
    page = client.get("/agent/unitree_go2").text
    assert '<h1><img class="picon" src="%s" alt="" width="48" height="48"' % url in page
    assert "Remove picture" in page and "iconPicture(this)" in page
    api = {d["domain"]: d for d in client.get("/api/domains").json()["domains"]}
    assert api["unitree_go2"]["icon_url"] == url and api["unitree_go2"]["icon"] == "\U0001F415"
    assert api["weed"]["icon_url"] is None


def test_crop_and_orientation():
    r = client.post("/api/agent/icon_image", json={"domain": "unitree_go2", "image": _png(1200, 600),
                                                   "crop": [0, 0, 0.5, 1]})
    assert r.status_code == 200, r.text
    im = Image.open(TMP / "icons" / "unitree_go2.jpg")
    assert im.getpixel((10, 128))[0] > 150 and im.getpixel((245, 128))[0] > 150   # left half only: red
    r = client.post("/api/agent/icon_image", json={"domain": "unitree_go2", "image": _png(600, 300, orientation=6)})
    assert r.status_code == 200, r.text                # turned upright (300 x 600), then the centred square
    im = Image.open(TMP / "icons" / "unitree_go2.jpg")
    assert im.size == (256, 256) and not dict(im.getexif())


def test_refusals():
    assert client.post("/api/agent/icon_image", json={"domain": "unitree_r1", "image": _png(64, 64)}).status_code == 403
    assert client.post("/api/agent/icon_image", json={"domain": "nope", "image": _png(64, 64)}).status_code == 404
    gif = "data:image/gif;base64," + base64.b64encode(b"GIF89a not a picture").decode()
    assert client.post("/api/agent/icon_image", json={"domain": "unitree_go2", "image": gif}).status_code == 400
    assert client.post("/api/agent/icon_image", json={"domain": "unitree_go2", "image": _png(64, 64),
                                                      "crop": [0.8, 0, 0.5, 1]}).status_code == 400
    assert client.post("/api/agent/icon_image", json={"domain": "unitree_go2"}).status_code == 400
    assert client.get("/project_icon/unitree_r1").status_code == 404


def test_remove_brings_the_emoji_back():
    r = client.post("/api/agent/icon_image", json={"domain": "unitree_go2", "remove": True})
    assert r.status_code == 200 and r.json()["removed"]
    assert client.get("/project_icon/unitree_go2").status_code == 404
    assert '<div class="ic">\U0001F415</div>' in client.get("/").text
    assert "Remove picture" not in client.get("/agent/unitree_go2").text


if __name__ == "__main__":
    fails = 0
    for _n, _f in list(globals().items()):
        if _n.startswith("test_") and callable(_f):
            try:
                _f()
                print("  ok   " + _n)
            except Exception as e:      # noqa: BLE001
                fails += 1
                print("  FAIL %s: %r" % (_n, e))
    sys.exit(1 if fails else 0)
