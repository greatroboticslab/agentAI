"""Per-project icon (2026-12-10), and the robot session start while Mongo is down.

A project (domain doc) may carry `icon`: one emoji or a short emoji sequence. It is
shown on the project card at / and on the project page, and the owner or an admin
changes it with POST /api/agent/update {"domain", "icon"}; "" resets the default.
Plain ASCII is refused so the field cannot carry text or markup.

/api/robot/session/start answered 404 "unknown domain" for about a minute after a
reboot, while the dashboard was up before mongod; it now answers 503 with
Retry-After while the registry is unavailable, and 404 only for a missing project.

Run:  python -m pytest tests/test_project_icon.py     (or) python tests/test_project_icon.py
"""
import asyncio
import base64
import json
import os
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TMP = pathlib.Path(tempfile.mkdtemp(prefix="project_icon_"))
os.environ["REPO_ROOT"] = str(TMP)
(TMP / "dashpass").write_text("test-pass\n")
os.environ["DASHPASS_FILE"] = str(TMP / "dashpass")
os.environ["DASH_USER"] = "tester"
os.environ["ROBOFLOW_KEY_FILE"] = str(TMP / "no_roboflow_key")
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
from weed_optimizer_framework.tools import robot_ingest as RI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(D.app)
client.headers["Authorization"] = "Basic " + base64.b64encode(b"tester:test-pass").decode()
D._can_manage_agent = lambda actor, dom: bool(dom) and dom.get("_id") != "unitree_r1"


# ------------------------------------------------------------------ validation
def test_clean_icon_accepts_emoji_and_sequences():
    assert D._clean_project_icon("\U0001F415") == "\U0001F415"            # dog
    assert D._clean_project_icon("  \U0001F916 ") == "\U0001F916"         # robot, trimmed
    zwj = "\U0001F9D1‍\U0001F52C"                                    # scientist
    assert D._clean_project_icon(zwj) == zwj
    assert D._clean_project_icon("") == ""
    assert D._clean_project_icon(None) == ""


def test_clean_icon_refuses_text_markup_and_long_values():
    for bad in ["A", "dog", "<b>", "\U0001F415<", "\U0001F415 \U0001F916",
                "\U0001F415" * 20]:
        try:
            D._clean_project_icon(bad)
        except ValueError:
            continue
        raise AssertionError("accepted %r" % bad)


def test_icon_html_escapes_and_falls_back():
    assert D._project_icon_html({"icon": "\U0001F415"}) == "\U0001F415"
    assert D._project_icon_html({}) == D._DEFAULT_PROJECT_ICON
    assert D._project_icon_html({"icon": "<script>"}) == D._DEFAULT_PROJECT_ICON
    assert D._project_icon_html(None, "&#129516;") == "&#129516;"


# ------------------------------------------------------------------ API + pages
def test_owner_sets_icon_and_it_shows_on_card_and_page():
    r = client.post("/api/agent/update", json={"domain": "unitree_go2", "icon": "\U0001F415"})
    assert r.status_code == 200 and r.json().get("ok"), r.text
    assert DOMS.docs["unitree_go2"]["icon"] == "\U0001F415"
    home = client.get("/").text
    assert '<a class="agent" data-owner="owner@example.org" href="/agent/unitree_go2">' \
           '<div class="ic">\U0001F415</div>' in home
    page = client.get("/agent/unitree_go2").text
    assert "<h1>\U0001F415 Unitree Go2</h1>" in page
    assert "Change icon" in page and "changeIcon()" in page
    assert json.dumps("\U0001F415") in page          # current icon prefilled in the prompt
    api = client.get("/api/domains").json()
    got = {d["domain"]: d.get("icon") for d in api["domains"]}
    assert got["unitree_go2"] == "\U0001F415" and got["unitree_r1"] == ""


def test_invalid_icon_is_400_and_leaves_the_icon():
    r = client.post("/api/agent/update", json={"domain": "unitree_go2", "icon": "<img>"})
    assert r.status_code == 400, r.text
    assert DOMS.docs["unitree_go2"]["icon"] == "\U0001F415"


def test_empty_icon_resets_to_default():
    r = client.post("/api/agent/update", json={"domain": "unitree_go2", "icon": ""})
    assert r.status_code == 200, r.text
    home = client.get("/").text
    assert 'href="/agent/unitree_go2"><div class="ic">&#128193;</div>' in home
    assert "<h1>&#129516; Unitree Go2</h1>" in client.get("/agent/unitree_go2").text


def test_non_manager_cannot_change_icon():
    r = client.post("/api/agent/update", json={"domain": "unitree_r1", "icon": "\U0001F916"})
    assert r.status_code == 403, r.text
    assert "icon" not in DOMS.docs["unitree_r1"]


def test_weed_card_keeps_its_icon_unless_set():
    assert '<div class="ic">&#127806;</div>' in client.get("/").text
    DOMS.docs["weed"]["icon"] = "\U0001F33F"
    try:
        assert '<div class="ic">\U0001F33F</div>\n     <div class="nm">Weed Detection</div>' \
               in client.get("/").text
    finally:
        DOMS.docs["weed"].pop("icon", None)


# ------------------------------------------------------------------ robot start
class _Req:
    def __init__(self, body):
        self._b = body

    async def json(self):
        return self._b


def _start(body):
    return asyncio.run(RI.robot_session_start(_Req(body)))


def test_session_start_is_503_while_registry_down():
    saved = _db._get_db
    _db._get_db = lambda: None
    try:
        r = _start({"robot_id": "go2", "domain": "unitree_go2"})
    finally:
        _db._get_db = saved
    assert r.status_code == 503
    assert r.headers.get("retry-after") == "30"
    assert "retry" in json.loads(r.body)["error"]


def test_session_start_is_404_for_a_missing_project():
    r = _start({"robot_id": "go2", "domain": "no_such_project"})
    assert r.status_code == 404
    assert "create the project first" in json.loads(r.body)["error"]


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
