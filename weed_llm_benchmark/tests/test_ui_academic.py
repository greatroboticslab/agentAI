"""Light page colours (ui_academic.py), chosen by each user with the Dark / Light switch (ui_theme cookie).

The theme rewrites each HTML page on its way out: the colours a page sets itself (style blocks, style
attributes, scripts) are mapped onto a white palette by role and hue, decorative effects are removed, emoji
are dropped (check and cross marks kept), and the navigation bar and stylesheet are the theme's own. The
classic (dark) design is the default and must be unchanged; DASH_THEME=light makes light a server's default.

Run:  python -m pytest tests/test_ui_academic.py     (or) python tests/test_ui_academic.py
"""
import json
import os
import pathlib
import subprocess
import sys
import textwrap

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weed_optimizer_framework.tools import ui_academic as U  # noqa: E402


def _t(html, path="/"):
    return U.transform(html, path)


# ------------------------------------------------------------------ colour mapping
def test_dark_surface_becomes_white_and_light_text_becomes_ink():
    out = _t("<style>.card{background:#131c30;color:#cdd9ef;border:1px solid rgba(255,255,255,.1)}</style>")
    assert "background:#ffffff" in out
    assert "color:" + U.INK in out
    assert "border:1px solid " + U.RULE in out


def test_white_text_stays_white_only_on_a_coloured_fill():
    out = _t("<style>.go{background:#059669;color:#fff}.h{color:#fff}</style>")
    assert ".go{background:" + U.FAM["accent"]["fill"] + ";color:#ffffff}" in out
    assert ".h{color:" + U.INK + "}" in out
    assert "\x01" not in out


def test_translucent_tint_maps_to_its_family_tint():
    out = _t('<div style="background:rgba(220,38,38,.13);color:#fca5a5">x</div>')
    assert U.FAM["bad"]["tint"] in out and U.FAM["bad"]["text"] in out


def test_gradient_is_flattened_and_url_kept():
    out = _t("<style>.a{background:linear-gradient(120deg,#0c1426,#0e1c2e)}.b{background:url(/img/green.png) #0f172a}"
             ".c{background:radial-gradient(600px at 0 0,rgba(16,185,129,.2),transparent)}</style>")
    assert "gradient" not in out
    assert "url(/img/green.png)" in out
    assert ".c{background:transparent}" in out


def test_shadow_blur_radius_weight_case_and_spacing():
    out = _t("<style>.k{box-shadow:0 6px 18px #000;backdrop-filter:blur(12px);border-radius:16px;font-weight:800;"
             "text-transform:uppercase;letter-spacing:.08em}</style>")
    assert "box-shadow:none" in out and "backdrop-filter:none" in out
    assert "border-radius:4px" in out and "font-weight:600" in out
    assert "text-transform:none" in out and "letter-spacing:0" in out


def test_font_families_map_to_the_theme_stacks():
    out = _t('<style>body{font-family:Inter,-apple-system,sans-serif}.m{font-family:ui-monospace,Menlo,monospace}</style>'
             '<div style="font:600 13px/1.4 system-ui,-apple-system,sans-serif">x</div>')
    assert "font-family:var(--sans)" in out and "font-family:var(--mono)" in out
    assert "font:600 13px/1.4 var(--sans)" in out


def test_script_colours_are_mapped():
    out = _t("<script>el.style.backgroundColor='#0f172a';el.style.color=\"#94a3b8\";</script>")
    assert "backgroundColor='#ffffff'" in out and 'color="' + U.MUT + '"' in out


# ------------------------------------------------------------------ emoji
def test_emoji_removed_marks_kept():
    out = _t("<p>&#128075; Hello \U0001F680 done ✅ ok ✓ bad ✗ &#10003;</p>")
    assert "\U0001F680" not in out and "&#128075;" not in out and "✅" not in out
    assert "✓" in out and "✗" in out and "&#10003;" in out


def test_icon_only_buttons_get_a_word():
    out = _t('<button title="Ask by voice (speak)">&#127908;</button><button class="k" title="Manage your API keys">'
             '\U0001F511</button><button title="Something long enough">\U0001F9EA</button><button>\U0001F9EA</button>'
             '<button title="Label is fine">\u2713</button>')
    assert ">Ask by voice</button>" in out and ">Keys</button>" in out
    assert ">Something</button>" in out and "<button>Open</button>" in out
    assert ">\u2713</button>" in out      # check and cross marks stay as they are


def test_escaped_emoji_in_scripts():
    out = _t(r'<script>var s="🚀 go ✅ ✓";</script>')
    assert r"🚀" not in out and r"✅" not in out and r"✓" in out


# ------------------------------------------------------------------ page class and copy
def test_body_gets_the_page_class():
    assert 'class="ac pg-project x"' in _t('<body class="x">', "/agent/weed")
    assert 'class="ac pg-data"' in _t("<body>", "/slugs")
    assert 'class="ac pg-home"' in _t("<body>", "/")


def test_breadcrumb_links_lose_their_pill_style():
    out = _t('<a href="/slugs" style="display:inline-block;background:#eef2ff">&larr; Back</a>', "/gallery/x")
    assert '<a href="/slugs" data-ac="crumb">&larr; Back</a>' in out


def test_nav_keeps_the_classic_script_and_names_no_badge():
    nav = U.nav_html("<nav>old</nav><script>var a=1;return [11,16,32];</script>")
    assert 'id="_appnav"' in nav and "return [255,255,255];" in nav
    assert "_authbadge" not in nav      # the server adds the badge only when the page does not mention it


def test_head_has_fonts_and_no_placeholders():
    h = U.head_html()
    assert "/static/ui/fonts/SourceSerif4-Regular-latin.woff2" in h and "__" not in h.replace("__F__", "")


def test_font_files_and_licences_present():
    d = ROOT / "weed_optimizer_framework" / "tools" / "static_ui" / "fonts"
    for f in ("SourceSerif4-Regular-latin.woff2", "SourceSerif4-Italic-latin.woff2", "SourceSans3-Regular-latin.woff2",
              "SourceSans3-Italic-latin.woff2", "OFL-SourceSerif4.txt", "OFL-SourceSans3.txt"):
        assert (d / f).is_file(), f


# ------------------------------------------------------------------ the server: each user's choice
_PROBE = textwrap.dedent('''
    import base64, json, os, pathlib, sys, tempfile
    sys.path.insert(0, %r)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="ui_theme_"))
    os.environ["REPO_ROOT"] = str(tmp)
    (tmp / "dashpass").write_text("test-pass\\n")
    os.environ["DASHPASS_FILE"] = str(tmp / "dashpass")
    os.environ["DASH_USER"] = "tester"
    os.environ["ROBOFLOW_KEY_FILE"] = str(tmp / "none")
    os.environ["DASH_NO_WARMERS"] = "1"
    (tmp / "results" / "framework").mkdir(parents=True, exist_ok=True)
    (tmp / "results" / "framework" / "dataset_registry.json").write_text('{"datasets": {}}')
    from weed_optimizer_framework.tools import db
    db._get_db = lambda: None
    db.list_slugs = lambda *a, **k: []
    from weed_optimizer_framework.tools import dashboard_server as D
    from fastapi.testclient import TestClient
    auth = {"Authorization": "Basic " + base64.b64encode(b"tester:test-pass").decode()}
    out = {}
    for name, cookie in (("none", None), ("light", "light"), ("classic", "classic"), ("bogus", "x<y")):
        c = TestClient(D.app)
        if cookie:
            c.cookies.set("ui_theme", cookie)
        r = c.get("/", headers=auth)
        out[name] = [r.status_code, 'id="_ac"' in r.text, 'id="_ui"' in r.text, "pg-home" in r.text,
                     "light" if 'data-t="light"' in r.text else "classic" if 'data-t="classic"' in r.text else None]
    out["font"] = TestClient(D.app).get("/static/ui/fonts/SourceSans3-Regular-latin.woff2").status_code
    print("THEME " + json.dumps(out))
''') % str(ROOT)


def _probe(default=None):
    env = dict(os.environ)
    env.pop("DASH_THEME", None)
    if default:
        env["DASH_THEME"] = default
    p = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, timeout=240)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("THEME ")]
    assert line, p.stdout[-800:] + p.stderr[-1500:]
    return json.loads(line[0][6:])


CLASSIC = [200, False, True, False, "light"]   # status, light stylesheet, classic design system, page class,
LIGHT = [200, True, False, True, "classic"]    # and what the Dark / Light switch offers


def test_classic_is_the_default_and_each_user_can_switch():
    o = _probe()
    assert o["none"] == CLASSIC and o["classic"] == CLASSIC and o["bogus"] == CLASSIC
    assert o["light"] == LIGHT
    assert o["font"] == 200


def test_a_server_can_default_to_light():
    o = _probe("light")
    assert o["none"] == LIGHT and o["light"] == LIGHT and o["bogus"] == LIGHT
    assert o["classic"] == CLASSIC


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
