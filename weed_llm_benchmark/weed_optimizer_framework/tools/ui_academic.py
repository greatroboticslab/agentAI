"""Academic theme for the agentAI web interface (DASH_THEME=academic).

A light, print-like look in the manner of journal and university research sites: white pages, one blue
accent, Source Serif 4 for page titles and Source Sans 3 for everything else (both SIL OFL 1.1, served from
static_ui/fonts), thin rules instead of shadows, square corners, no emoji, no gradients and no glow.

The pages keep their markup and scripts. This module
  * supplies the stylesheet (head_html) and the navigation bar (nav_html),
  * rewrites the colours the pages set themselves -- in style blocks, style attributes and scripts -- onto the
    theme's palette, by role (background, text, border) and hue family (transform),
  * removes emoji and decorative effects, and
  * adds a page class to <body> so that the main pages get their own layout rules.
The classic theme is untouched; DASH_THEME selects one or the other when the server starts.
"""
import colorsys
import re

# ----------------------------------------------------------------------------------------------- palette
INK, INK2, MUT, FAINT = "#1c2226", "#3b454c", "#5b666e", "#8a949b"
PAPER, PANEL, PANEL2 = "#ffffff", "#f6f7f8", "#eceef0"
RULE, RULE2, RULE_STRONG = "#d5dadf", "#e6e9ec", "#9aa3aa"
FAM = {   # fill (white text on it), text (on white), tint (background), rule (border)
    "accent": {"fill": "#0b62a3", "text": "#0b5794", "tint": "#eaf2f9", "rule": "#b7cfe4"},
    "ok":     {"fill": "#2f7d46", "text": "#25643a", "tint": "#e9f4ec", "rule": "#b4d6bf"},
    "warn":   {"fill": "#9a5f00", "text": "#7a4c00", "tint": "#fcf3e1", "rule": "#ead09c"},
    "bad":    {"fill": "#b0302f", "text": "#9a2726", "tint": "#fbecea", "rule": "#e9bcb9"},
}
_NAMED = {"white": (255, 255, 255), "black": (0, 0, 0), "red": (255, 0, 0), "green": (0, 128, 0),
          "blue": (0, 0, 255), "orange": (255, 165, 0), "gray": (128, 128, 128), "grey": (128, 128, 128),
          "yellow": (255, 255, 0), "purple": (128, 0, 128), "teal": (0, 128, 128), "navy": (0, 0, 128),
          "silver": (192, 192, 192), "crimson": (220, 20, 60), "gold": (255, 215, 0),
          "darkgreen": (0, 100, 0), "darkred": (139, 0, 0), "lightgray": (211, 211, 211),
          "lightgrey": (211, 211, 211), "whitesmoke": (245, 245, 245), "tomato": (255, 99, 71)}
_TOKEN = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\([^)]*\)|\b(?:" + "|".join(_NAMED) + r")\b", re.I)


def _parse(tok):
    t = tok.strip().lower()
    if t.startswith("#"):
        h = t[1:]
        if len(h) in (3, 4):
            h = "".join(c * 2 for c in h)
        if len(h) not in (6, 8):
            return None
        try:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            a = int(h[6:8], 16) / 255 if len(h) == 8 else 1.0
        except ValueError:
            return None
        return r, g, b, a
    if t.startswith("rgb"):
        n = re.findall(r"[\d.]+%?", t)
        if len(n) < 3:
            return None
        def ch(v):
            return float(v[:-1]) * 2.55 if v.endswith("%") else float(v)
        try:
            r, g, b = (max(0, min(255, int(round(ch(v))))) for v in n[:3])
            a = float(n[3].rstrip("%")) / (100 if n[3].endswith("%") else 1) if len(n) > 3 else 1.0
        except ValueError:
            return None
        return r, g, b, a
    if t in _NAMED:
        return (*_NAMED[t], 1.0)
    return None


def _family(hue):
    """Hue family. Emerald and teal (the classic theme's brand colour) join the accent; true greens mean success."""
    if hue < 15 or hue >= 340:
        return "bad"
    if hue < 65:
        return "warn"
    if hue < 150:
        return "ok"
    return "accent"


_WHITE = "\x01W\x01"     # white text: resolved per declaration block (white on a fill, ink otherwise)


def _lum(rgb):
    def f(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = rgb
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def _map(rgba, role):
    """Theme colour for a colour the page set itself; role is bg, fg, border, fill or stroke."""
    r, g, b, a = rgba
    mx, mn = max(r, g, b), min(r, g, b)
    h, l, _s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
    neutral = (mx - mn) < (14 if (l > 0.85 and role in ("bg", "fill")) else 46)
    if a < 0.999:
        if a == 0:
            return "transparent"
        if neutral:
            if mx > 200:      # white overlay: a panel, rule or text colour of the dark theme
                return {"bg": "transparent" if a < 0.035 else PANEL, "border": RULE, "fg": INK2 if a >= 0.5 else MUT,
                        "fill": PANEL, "stroke": RULE}[role]
            return {"bg": "rgba(20,26,30,%.2f)" % min(a, 0.45), "border": RULE, "fg": INK2,
                    "fill": "rgba(20,26,30,%.2f)" % min(a, 0.45), "stroke": RULE}[role]
        fam = FAM[_family(h * 360)]
        return {"bg": fam["tint"], "border": fam["rule"], "fg": fam["text"], "fill": fam["tint"],
                "stroke": fam["rule"]}[role]
    if neutral:
        if role == "bg":
            return PAPER if (l >= 0.975 or l < 0.5) else (PANEL if l >= 0.88 else PANEL2)
        if role == "fg":
            if l >= 0.97:
                return _WHITE
            return INK if l < 0.25 else INK2 if l < 0.45 else MUT if l < 0.74 else INK
        if role == "border":
            return RULE
        if role == "fill":
            return PANEL if (l < 0.3 or l >= 0.88) else "#9aa3a9"
        return RULE if l > 0.6 else INK2          # stroke
    fam = FAM[_family(h * 360)]
    if role == "bg":       # pale tints stay tints; the dark theme's deep tinted surfaces become tints too
        return fam["tint"] if (l > 0.85 or l < 0.2) else fam["fill"]
    if role == "fg":
        return fam["text"]
    if role == "border":
        return fam["rule"] if l > 0.6 else fam["fill"]
    return fam["tint"] if l > 0.85 else fam["fill"]


def _map_token(tok, role):
    p = _parse(tok)
    return tok if p is None else _map(p, role)


# ------------------------------------------------------------------------------------- declaration rewriting
_ROLE = {"background": "bg", "background-color": "bg", "background-image": "bg", "color": "fg",
         "caret-color": "fg", "accent-color": "fg", "text-decoration-color": "fg", "fill": "fill",
         "stop-color": "fill", "stroke": "stroke"}
_DECL = re.compile(
    r"(?<![\w-])(background-color|background-image|background|caret-color|accent-color|text-decoration-color|color"
    r"|border(?:-(?:top|right|bottom|left))?(?:-color)?|outline(?:-color)?|column-rule(?:-color)?|stop-color|fill|stroke)"
    r"(\s*:\s*)([^;{}\"'<>\n\\]*)", re.I)
_JSPROP = re.compile(r"(?<![\w-])(backgroundColor|borderColor|fillStyle|strokeStyle|color)(\s*[:=]\s*)(['\"])"
                     r"(#[0-9a-fA-F]{3,8}|rgba?\([^)'\"]*\))\3")
_ATTR = re.compile(r"(?<![\w-])(fill|stroke|stop-color)=(['\"])(#[0-9a-fA-F]{3,8}|rgba?\([^)'\"]*\))\2")
_FX = re.compile(r"(?<![\w-])(box-shadow|text-shadow|-webkit-backdrop-filter|backdrop-filter)(\s*:\s*)([^;{}\"'<>\n\\]*)",
                 re.I)
_RAD = re.compile(r"(?<![\w-])(border(?:-(?:top|bottom)-(?:left|right))?-radius)(\s*:\s*)([^;{}\"'<>\n\\]*)", re.I)
_FONTFAM = re.compile(r"(?<![\w-])(font-family\s*:\s*)([^;{}<>\n\\]*?)(\s*!important)?(?=[;}\"'\n]|$)", re.I)
_FONTSH = re.compile(r"(?<![\w-])(font\s*:\s*[^;{}\"'<>\n]*?\d(?:px|pt|em|rem|%)(?:/[\d.]+(?:px|em|rem|%)?)?\s+)([^;{}\"'<>\n!\\]+)", re.I)
_CASE = re.compile(r"(?<![\w-])text-transform\s*:\s*uppercase", re.I)
_SPACING = re.compile(r"(?<![\w-])(letter-spacing\s*:\s*)(-?[\d.]+(?:em|px|rem))", re.I)


def _family_value(v):
    low = v.lower()
    if any(k in low for k in ("mono", "menlo", "consolas", "courier", "sfmono")):
        return "var(--mono)"
    if "serif" in low and "sans" not in low:
        return "var(--serif)"
    return "var(--sans)"


_WEIGHT = re.compile(r"(?<![\w-])(font-weight\s*:\s*)(7[05]0|8[05]0|900|bolder)", re.I)


def _role_of(prop):
    p = prop.lower()
    if p in _ROLE:
        return _ROLE[p]
    return "border"                 # border*, outline*, column-rule*


def _rewrite_value(prop, val):
    role = _role_of(prop)
    imp = ""
    v = val
    m = re.search(r"\s*!important\s*$", v)
    if m:
        imp, v = v[m.start():], v[:m.start()]
    if role == "bg" and "gradient(" in v.lower() and "url(" not in v.lower():
        toks = _TOKEN.findall(v)
        if "linear-gradient" not in v.lower() and "conic" not in v.lower():
            return "transparent" + imp if prop.lower() != "background-image" else "none" + imp
        if not toks:
            return v + imp
        new = _map_token(toks[-1], "bg")
        return (new if prop.lower() != "background-image" else "none") + imp
    parts = re.split(r"(url\([^)]*\))", v)
    return "".join(x if x.startswith("url(") else _TOKEN.sub(lambda t: _map_token(t.group(0), role), x)
                   for x in parts) + imp


def _radius(val):
    def px(m):
        n = float(m.group(1))
        return "3px" if n >= 99 else ("4px" if n >= 6 else m.group(0))
    def rem(m):
        return "4px" if float(m.group(1)) >= 0.4 else m.group(0)
    v = re.sub(r"(\d+(?:\.\d+)?)px", px, val)
    return re.sub(r"(\d+(?:\.\d+)?)r?em", rem, v)


# ---------------------------------------------------------------------------------------------- block pairing
_STYLE_ATTR = re.compile(r"(style=)(\\?[\"'])(.*?)(\2)", re.S)
_CSS_BODY = re.compile(r"\{([^{}]*)\}")


def _pair(block):
    """Within one declaration block keep text readable on its own background."""
    bgs = re.findall(r"(?<![\w-])background(?:-color)?\s*:\s*([^;]+)", block)
    if _WHITE in block:
        toks = _TOKEN.findall(bgs[-1]) if bgs else []
        bp = _parse(toks[-1]) if toks else None
        on_fill = bool(bp) and bp[3] >= 0.5 and _lum(bp[:3]) < 0.4
        block = block.replace(_WHITE, "#ffffff" if on_fill else INK)
    fgs = list(re.finditer(r"(?<![\w-])(color\s*:\s*)([^;!]+)", block))
    if not bgs or not fgs:
        return block
    toks = _TOKEN.findall(bgs[-1])
    bp = _parse(toks[-1]) if toks else None
    fm = fgs[-1]
    fp = _parse(fm.group(2))
    if not bp or not fp or bp[3] < 0.5:
        return block
    lb, lf = _lum(bp[:3]), _lum(fp[:3])
    if (max(lb, lf) + 0.05) / (min(lb, lf) + 0.05) >= 3.0:
        return block
    new = INK if lb > 0.4 else "#ffffff"
    return block[:fm.start(2)] + new + block[fm.end(2):]


# ------------------------------------------------------------------------------------------------- emoji
_KEEP = set("✓✔✗✘✕★☆")
_EMO = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿⌚⌛⏩-⏺←-⇿⤴⤵"
                  "〰〽㊗㊙]")
_ARROWS_KEEP = set("←↑→↓↔↩↪↻↺")


_ICON_ONLY = re.compile(r"(<(button|a)\b([^>]*)>)(\s*(?:&#\d+;|&#[xX][0-9a-fA-F]+;|[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\ufe0f])+\s*)(</\2>)")


_ICON_WORD = {0x1F3A4: "Voice", 0x1F399: "Voice", 0x1F511: "Keys", 0x1F5DD: "Keys", 0x2699: "Settings",
              0x1F5D1: "Delete", 0x270F: "Edit", 0x270E: "Edit", 0x1F504: "Refresh", 0x1F503: "Refresh",
              0x1F4CB: "Copy", 0x1F4E5: "Download", 0x2B07: "Download", 0x1F50D: "Search", 0x1F50E: "Search",
              0x25B6: "Run", 0x23F9: "Stop", 0x23F8: "Pause", 0x1F4CE: "Attach", 0x1F4F7: "Photo",
              0x1F3A5: "Video", 0x1F4F9: "Video", 0x1F4BE: "Save", 0x1F517: "Link", 0x1F4E4: "Upload",
              0x2B06: "Upload", 0x1F4CA: "Chart", 0x1F4C8: "Chart", 0x1F441: "View", 0x1F440: "View",
              0x2753: "Help", 0x2754: "Help", 0x2139: "Info", 0x1F4AC: "Ask", 0x1F916: "Agent", 0x1F9E0: "Models",
              0x1F3F7: "Label", 0x1F4C1: "Files", 0x1F4C2: "Files", 0x1F5BC: "Images", 0x1F4E6: "Data",
              0x1F3E0: "Home", 0x1F6D1: "Stop", 0x1F4DC: "Log", 0x23FA: "Record", 0x1F534: "Record", 0x1F4E2: "Share"}


def _first_cp(s):
    m = re.search(r"&#[xX]([0-9a-fA-F]+);|&#(\d+);|([^\s])", s)
    if not m:
        return None
    if m.group(1):
        return int(m.group(1), 16)
    if m.group(2):
        return int(m.group(2))
    return ord(m.group(3))


def _label_icon_buttons(text):
    """A button or link whose only content is an emoji gets a word instead: its title (or aria-label) when that
    is short, else the pictograph's usual meaning, else the title's first word or "Open"."""
    def sub(m):
        cp = _first_cp(m.group(4))
        if cp is not None and chr(cp) in _KEEP:
            return m.group(0)                      # a check or cross mark is its own label
        t = re.search(r"(?:title|aria-label)=([\"'])(.*?)\1", m.group(3))
        lab = t.group(2).split("(")[0].strip() if t else ""
        if not lab or len(lab) > 14:
            lab = _ICON_WORD.get(cp) or (lab.split()[0] if lab else "Open")
        return m.group(1) + lab + m.group(5)
    return _ICON_ONLY.sub(sub, text)


def _drop_emoji_chars(text):
    def keep(c):
        return c in _KEEP or c in _ARROWS_KEEP
    text = text.replace("\ufe0f", "").replace("\u200d", "")
    # a removed pictograph takes one following space with it
    return re.sub("(" + _EMO.pattern + ")( ?)", lambda m: m.group(0) if keep(m.group(1)) else "", text)


def _drop_emoji_entities(text):
    def ent(m):
        cp = int(m.group(1), 16) if m.group(0).startswith("&#x") or m.group(0).startswith("&#X") else int(m.group(1))
        c = chr(cp) if cp < 0x110000 else ""
        if c in _KEEP or c in _ARROWS_KEEP or not _EMO.match(c):
            return m.group(0)
        return ""
    text = re.sub(r"&#[xX]([0-9a-fA-F]+);\s?", lambda m: ent(m) if ent(m) else "", text)
    text = re.sub(r"&#(\d+);\s?", lambda m: ent(m) if ent(m) else "", text)
    # escaped in scripts: surrogate pairs (🚀) and BMP pictographs (✅)
    text = re.sub(r"\\u[dD]83[c-eC-E]\\u[dD][c-fC-F][0-9a-fA-F]{2}\s?", "", text)
    def bmp(m):
        c = chr(int(m.group(1), 16))
        return m.group(0) if (c in _KEEP or c in _ARROWS_KEEP or not _EMO.match(c)) else ""
    return re.sub(r"\\u(2[3-7][0-9a-fA-F]{2}|2[bB][0-9a-fA-F]{2})", bmp, text)


# ------------------------------------------------------------------------------------------------ page copy
_COPY = {   # (page class, old text, new text): plain, factual wording on the main pages
    "login": [
        ("<h1>AgentAI Dataset Platform</h1>", "<h1>agentAI</h1>"),
        ("Collect, analyse and label research data &mdash; with AI agents that\n     explain their work.",
         "Research data, robot recordings, labelling and model training for the projects of the laboratory."),
    ],
    "home": [
        ("A platform for any research field: create a <b>project</b>, upload datasets of any\n     kind (images, video, sensor, &hellip;), and add <b>agents</b> to collect, filter, label, or train\n     &mdash; any number, any mix, or none.",
         "Each research project of the laboratory &mdash; a dataset, a robot or a sensor rig &mdash; has its own data, "
         "agents and owner. Agents collect, screen, label and train on a project&rsquo;s data under rules that the "
         "researchers set."),
        ("<h1>Research Projects</h1>", "<h1>Research projects</h1>"),
        ("<b>New here? It works in three steps</b>", "<b>Getting started</b>"),
        ("&#9679; Active", "Active"),
        ("Read the 2-minute guide &rarr;", "Read the guide"),
        ("Drop in images, video or sensor files &mdash; then just ask in plain words. The AI writes the analysis code, runs it, and shows the charts.",
         "Upload images, video or sensor files, then ask a question about them; the analysis agent writes and runs the code and shows the result."),
        ("Lab server &middot; MongoDB &middot; cluster GPU compute", "Greater Robotics Lab &middot; laboratory server and GPU cluster"),
    ],
}


def _page_class(path):
    if path == "/":
        return "home"
    seg = [s for s in path.split("/") if s]
    if not seg:
        return "home"
    first = seg[0]
    if first == "agent":
        return "project"
    if first == "slugs":
        return "data"
    if first == "classes":
        return "class" if len(seg) > 1 else "classes"
    return re.sub(r"[^a-z0-9_-]", "", first.lower()) or "page"


# ------------------------------------------------------------------------------------------------- transform
_PROTECT = re.compile(r"<style id=\"_ac\">.*?</style>|data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+", re.S)


def transform(text, path="/"):
    """Rewrite one HTML page onto the academic theme."""
    keep = []

    def stash(m):
        keep.append(m.group(0))
        return "\x00%d\x00" % (len(keep) - 1)
    t = _PROTECT.sub(stash, text)
    pc = _page_class(path)
    t = _drop_emoji_entities(_drop_emoji_chars(_label_icon_buttons(t)))
    for old, new in _COPY.get(pc, []):
        t = t.replace(old, new)
    t = _DECL.sub(lambda m: m.group(1) + m.group(2) + _rewrite_value(m.group(1), m.group(3)), t)
    t = _JSPROP.sub(lambda m: m.group(1) + m.group(2) + m.group(3) + _map_token(
        m.group(4), {"backgroundColor": "bg", "borderColor": "border", "fillStyle": "fill",
                     "strokeStyle": "stroke", "color": "fg"}[m.group(1)]) + m.group(3), t)
    t = _ATTR.sub(lambda m: m.group(1) + "=" + m.group(2) + _map_token(
        m.group(3), "fill" if m.group(1) != "stroke" else "stroke") + m.group(2), t)
    t = _FX.sub(lambda m: m.group(1) + m.group(2) + "none" + (" !important" if "important" in m.group(3) else ""), t)
    t = _RAD.sub(lambda m: m.group(1) + m.group(2) + _radius(m.group(3)), t)
    t = _WEIGHT.sub(lambda m: m.group(1) + "600", t)
    t = _FONTFAM.sub(lambda m: m.group(1) + _family_value(m.group(2)) + (m.group(3) or ""), t)
    t = _FONTSH.sub(lambda m: m.group(1) + _family_value(m.group(2)), t)
    t = _CASE.sub("text-transform:none", t)
    t = re.sub(r"(<a\b[^>]*?)\sstyle=(\\?[\"'])[^\"']*\2([^>]*>\s*(?:&larr;|\u2190))", r'\1 data-ac="crumb"\3', t)
    t = _SPACING.sub(lambda m: m.group(1) + "0", t)
    t = _STYLE_ATTR.sub(lambda m: m.group(1) + m.group(2) + _pair(m.group(3)) + m.group(4), t)
    t = re.sub(r"(<style[^>]*>)(.*?)(</style>)",
               lambda m: m.group(1) + _CSS_BODY.sub(lambda b: "{" + _pair(b.group(1)) + "}", m.group(2)) + m.group(3),
               t, flags=re.S)
    def body(m):
        tag = m.group(0)
        if "class=" in tag:
            return re.sub(r'class=(["\'])', lambda c: 'class=' + c.group(1) + "ac pg-" + pc + " ", tag, count=1)
        return tag[:-1] + ' class="ac pg-%s">' % pc
    t = re.sub(r"<body[^>]*>", body, t, count=1)
    t = t.replace(_WHITE, INK)
    return re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], t)


_CACHE = {}


def transform_cached(text, path="/"):
    """transform() with a small cache: most pages are the same shell from one request to the next."""
    import hashlib
    k = (_page_class(path), hashlib.sha1(text.encode("utf-8", "replace")).hexdigest())
    out = _CACHE.get(k)
    if out is None:
        out = transform(text, path)
        if len(_CACHE) > 96:
            _CACHE.clear()
        _CACHE[k] = out
    return out


# ------------------------------------------------------------------------------------------------- nav bar
_NAV_TOP = '''<nav id="_appnav" aria-label="Main">
 <a class="_brand" href="/"><span class="_lab">Greater Robotics Lab</span><span class="_sys">agentAI</span></a>
 <div class="_row">
  <div class="_lk">
   <a href="/" data-p="/">Projects</a>
   <a href="/slugs" data-p="/slugs">Data</a>
   <a href="/recordings" data-p="/recordings">Recordings</a>
   <a href="/guide" data-p="/guide">Guide</a>
  </div>
  <div class="_more">
   <button type="button" onclick="_navMore(event)" aria-haspopup="true">More<span class="_car" aria-hidden="true"></span></button>
   <div class="_menu" id="_navmenu">
    <a href="/classes">Images by class</a>
    <a href="/labeling">Labelling</a>
    <a href="/rounds">Collection rounds</a>
    <a href="/models">Models</a>
    <a href="/users">Users and access</a>
    <a href="/roboflow">Roboflow</a>
    <a href="/console">Console</a>
    <a href="/manual">Documentation</a>
    <a class="_thm" href="#" data-t="classic">Dark pages</a>
   </div>
  </div>
 </div>
 <div class="_thsw" title="Page colours"><a href="#" data-t="classic">Dark</a><b>Light</b></div>
</nav>
<script>
(function(){function mv(){var b=document.getElementById('_auth'+'badge'),n=document.getElementById('_appnav');
 if(b&&n&&b.parentNode!==n){n.appendChild(b);}}
 if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',mv);else setTimeout(mv,0);})();
</script>
'''


def nav_html(classic_nav):
    """The academic navigation bar with the classic bar's script (section highlight, tidying of old page bars,
    contrast pass, recording indicator); the contrast pass assumes a white page."""
    i = classic_nav.find("<script>")
    script = classic_nav[i:] if i >= 0 else ""
    script = script.replace("return [11,16,32];", "return [255,255,255];")
    script = script.replace("l2>0.4?'#0b1220':'#dbe6f5'", "l2>0.4?'%s':'#ffffff'" % INK)
    return _NAV_TOP + script


# ----------------------------------------------------------------------------------------------- stylesheet
_FONTS = "/static/ui/fonts/"
CSS = r'''<style id="_ac">
@font-face{font-family:"Source Serif 4";font-style:normal;font-weight:400 700;font-display:swap;
 src:url(__F__SourceSerif4-Regular-latin.woff2) format("woff2")}
@font-face{font-family:"Source Serif 4";font-style:italic;font-weight:400 700;font-display:swap;
 src:url(__F__SourceSerif4-Italic-latin.woff2) format("woff2")}
@font-face{font-family:"Source Sans 3";font-style:normal;font-weight:400 700;font-display:swap;
 src:url(__F__SourceSans3-Regular-latin.woff2) format("woff2")}
@font-face{font-family:"Source Sans 3";font-style:italic;font-weight:400 700;font-display:swap;
 src:url(__F__SourceSans3-Italic-latin.woff2) format("woff2")}
:root{
 --ink:__INK__;--ink-2:__INK2__;--mut:__MUT__;--faint:__FAINT__;
 --paper:#ffffff;--panel:__PANEL__;--panel-2:__PANEL2__;--rule:__RULE__;--rule-2:__RULE2__;--rule-strong:__RULES__;
 --accent:__ACC__;--accent-ink:__ACCI__;--accent-tint:__ACCT__;--accent-rule:__ACCR__;
 --ok:__OK__;--warn:__WARN__;--bad:__BAD__;
 --serif:"Source Serif 4","Iowan Old Style",Charter,Georgia,"Noto Serif",serif;
 --sans:"Source Sans 3","Segoe UI","Helvetica Neue",Arial,"Noto Sans",sans-serif;
 --mono:ui-monospace,"SF Mono",Menlo,Consolas,"DejaVu Sans Mono",monospace;
 color-scheme:light;
}
html{-webkit-text-size-adjust:100%}
html,body{background:#ffffff !important;color:var(--ink) !important}
body{font-family:var(--sans) !important;font-size:15px;line-height:1.55;margin:0;
 -webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility;font-variant-numeric:tabular-nums}
body.ac button,body.ac input,body.ac select,body.ac textarea,body.ac table{font-family:inherit}
body.ac code,body.ac pre,body.ac kbd,body.ac samp,body.ac tt{font-family:var(--mono) !important}
body.ac h1,body.ac h2,body.ac .serif{font-family:var(--serif) !important;font-weight:600;letter-spacing:0;color:var(--ink) !important}
body.ac h1{font-size:28px;line-height:1.25;margin:0 0 .5em}
body.ac h1,body.ac h2,body.ac h3{overflow-wrap:anywhere}
body.ac{overflow-wrap:break-word}
body.ac h2{font-size:21px;line-height:1.3}
body.ac h3,body.ac h4{font-weight:600;letter-spacing:0;color:var(--ink) !important}
body.ac *,body.ac *::before,body.ac *::after{box-shadow:none !important;text-shadow:none !important;
 -webkit-backdrop-filter:none !important;backdrop-filter:none !important}
a{color:var(--accent-ink);text-decoration:none}
a:hover{text-decoration:underline}
::selection{background:#cfe0f0}
:focus-visible{outline:2px solid var(--accent) !important;outline-offset:1px}
img{background:transparent !important}
hr{border:0;border-top:1px solid var(--rule)}

/* ---------- navigation bar ---------- */
#_appnav{position:sticky;top:0;z-index:80;display:flex;align-items:stretch;gap:0 28px;flex-wrap:wrap;
 background:#ffffff !important;border-bottom:1px solid var(--rule-strong);padding:0 28px;min-height:56px;margin:0 !important}
#_appnav ._brand{display:inline-flex;align-items:center;gap:10px;text-decoration:none !important;color:var(--ink) !important}
#_appnav ._lab{font-family:var(--serif) !important;font-weight:600;font-size:18.5px;color:var(--ink)}
#_appnav ._sys{font-size:13.5px;color:var(--mut);padding-left:10px;border-left:1px solid var(--rule)}
#_appnav ._row{display:flex;align-items:stretch;gap:0 6px;flex:1 1 auto}
#_appnav ._lk{display:flex;gap:2px;align-items:stretch}
#_appnav ._lk a{display:flex;align-items:center;padding:0 12px;font-size:15px;font-weight:600;color:var(--ink-2) !important;
 text-decoration:none !important;border-bottom:3px solid transparent;margin-bottom:-1px;white-space:nowrap}
#_appnav ._lk a:hover{color:var(--ink) !important;border-bottom-color:var(--rule-strong)}
#_appnav ._lk a.on{color:var(--accent-ink) !important;border-bottom-color:var(--accent)}
#_appnav ._more{position:relative;display:flex;align-items:center}
#_appnav ._more>button{background:transparent !important;color:var(--ink-2) !important;border:0 !important;
 font:600 15px var(--sans);padding:6px 12px;cursor:pointer;white-space:nowrap}
#_appnav ._more>button:hover{color:var(--ink) !important;background:transparent !important}
#_appnav ._car{display:inline-block;width:0;height:0;margin-left:6px;vertical-align:2px;border:4px solid transparent;border-top:5px solid currentColor;border-bottom:0}
#_appnav ._menu{display:none;position:absolute;left:0;top:100%;min-width:220px;background:#ffffff;
 border:1px solid var(--rule-strong);border-radius:2px;padding:4px 0;z-index:90}
#_appnav ._menu.on{display:block}
#_appnav ._menu a{display:block;padding:8px 14px;font-size:14.5px;color:var(--ink) !important;text-decoration:none}
#_appnav ._menu a:hover{background:var(--panel)}
#_authbadge{position:fixed;top:14px;right:22px;font:14px var(--sans) !important}
#_appnav #_authbadge{position:static !important;display:flex !important;align-items:center;margin-left:auto !important;
 top:auto !important;right:auto !important;width:auto !important;background:transparent !important;padding:0 !important;white-space:nowrap}
#_authbadge span{background:transparent !important;color:var(--mut) !important;padding:0 !important;border-radius:0 !important;opacity:1 !important;box-shadow:none !important}
#_appnav ._thsw{order:1;align-self:center;display:flex;align-items:center;margin-left:18px;border:1px solid var(--rule);border-radius:3px;overflow:hidden}
#_appnav ._thsw b,#_appnav ._thsw a{font-size:13.5px;line-height:1;padding:6px 10px;font-weight:600}
#_appnav ._thsw b{background:var(--accent-tint);color:var(--accent-ink)}
#_appnav ._thsw a{color:var(--ink-2) !important;text-decoration:none}
#_appnav ._thsw a:hover{background:var(--panel);color:var(--ink) !important}
#_appnav ._menu a._thm{display:none !important}
#_authbadge a{color:var(--accent-ink) !important}
#_syncalarm,#_schedalarm{position:static !important;justify-content:flex-start !important;gap:.5rem !important;
 padding:7px 28px !important;font:400 14px/1.45 var(--sans) !important;background:#fbf4e2 !important;color:#5b4300 !important;
 border-bottom:1px solid #e9d6a5 !important}
#_syncalarm>span:first-child,#_schedalarm>span:first-child{font-weight:600}
#_recbar{background:#ffffff !important;color:var(--ink) !important;border:1px solid var(--rule-strong) !important;border-radius:3px !important}

/* ---------- page column: every page body lines up under the navigation bar ---------- */
body.ac{padding:0 !important;margin:0 !important;--col:1120px;--gut:28px}
body.ac:not(.pg-recorder)>:where(*:not(#_appnav):not(#_syncalarm):not(#_schedalarm):not(#_authbadge):not(#_recbar):not(script):not(style):not(link):not(.toast):not(.km-back):not(.glow):not(.fbar):not(dialog):not([role=dialog]):not([style*="position:fixed"]):not([style*="position: fixed"])){
 box-sizing:border-box;max-width:var(--col) !important;margin-left:auto !important;margin-right:auto !important;
 padding-left:var(--gut) !important;padding-right:var(--gut) !important;width:auto}
body.ac>.hero,body.ac>header:not(.top),body.ac>.top{background:#ffffff !important;border:0 !important}
body.ac:not(.pg-recorder)>table{width:calc(100% - 2 * var(--gut)) !important;max-width:none !important;
 margin-left:var(--gut) !important;margin-right:var(--gut) !important;padding:0 !important}
body.ac>.hero{padding-top:30px !important;padding-bottom:6px !important;text-align:left !important}
body.ac>.top{padding-top:22px !important;padding-bottom:4px !important;display:flex;flex-wrap:wrap;gap:6px 16px;align-items:baseline}
body.ac>.top h1{font-size:28px !important;margin:0 !important}
body.ac>header:not(.top){padding-top:24px !important;padding-bottom:8px !important}
body.ac>.wrap{margin-top:16px !important}
/* data tables and image grids use the full width */
body.ac.pg-data,body.ac.pg-gallery,body.ac.pg-classes,body.ac.pg-class,body.ac.pg-files,body.ac.pg-audit,
body.ac.pg-labeling,body.ac.pg-annotate,body.ac.pg-login{--col:100%}
body.ac.pg-guide,body.ac.pg-manual{--col:960px}
/* the pages' small upper-case section labels, now in sentence case, read as headings */
body.ac div[style*="text-transform:none"]{font-size:15px !important;font-weight:600 !important;color:var(--ink) !important}
a[data-ac=crumb]{display:inline !important;background:none !important;padding:0 !important;font-size:14px !important;
 font-weight:600 !important;color:var(--accent-ink) !important;border:0 !important}

/* ---------- the shapes every page uses ---------- */
.wrap,.container,main{color:var(--ink)}
.card,.kpi,.stat,.panel,.box,.tile,.subcard,.section,.sec,.block,.grid-card,.round-card,.cardish,.composer,.km,.prov,
.summary,.filter-bar,.help,.note,.entry,.item,.job,.event,.round,.metric,.result,.stage,.step-card{
 border-radius:4px !important}
.card,.kpi,.panel,.box,.tile,.subcard,.grid-card,.round-card,.km,.composer{background:#ffffff !important;border:1px solid var(--rule) !important;color:var(--ink) !important}
.card:hover,.agent:hover,.kpi:hover,.tile:hover,.class-card:hover{transform:none !important}
.summary,.filter-bar{background:var(--panel) !important;border:1px solid var(--rule-2) !important}
.ok-box{background:#e9f4ec !important;border:1px solid #b4d6bf !important;color:#1f4f2e !important}
.warn-box{background:#fcf3e1 !important;border:1px solid #ead09c !important;color:#5b4300 !important}
.info-box{background:var(--accent-tint) !important;border:1px solid var(--accent-rule) !important;color:#16324d !important}
.muted,.mut,.sub,.hint{color:var(--mut) !important}
.hero{background:#ffffff !important;color:var(--ink) !important;border-bottom:1px solid var(--rule-2) !important}
.hero h1,.hero .sub,.hero .tag,.hero p{color:var(--ink) !important}
.hero .sub,.hero .tag,.hero p{color:var(--ink-2) !important}
header:not(.top):not(.hero){background:#ffffff !important;color:var(--ink) !important;border-bottom:1px solid var(--rule) !important}
header:not(.top) h1,header:not(.top) h2{color:var(--ink) !important}
.top,.nav:not(#_appnav){background:var(--panel) !important;border-bottom:1px solid var(--rule) !important;position:static !important}
.top a,.nav:not(#_appnav) a{background:transparent !important;color:var(--accent-ink) !important;border-radius:3px !important}
.eyebrow{display:none !important}
code{background:var(--panel) !important;color:var(--ink-2) !important;border:1px solid var(--rule-2) !important;
 border-radius:3px !important;padding:0 .3em;font-size:.9em}
pre{background:var(--panel) !important;color:var(--ink) !important;border:1px solid var(--rule-2);border-radius:4px}
pre code{border:0 !important;padding:0}
.pill,.badge,.tag,.chip,.topic-tag,.new-badge{border-radius:3px !important;font-weight:600 !important;letter-spacing:0 !important}

/* buttons */
button,.btn,input[type=submit],input[type=button]{font-family:var(--sans) !important;font-weight:600;border-radius:3px !important;cursor:pointer}
button{background:#ffffff;color:var(--ink);border:1px solid #b9c1c7}
button:hover{background:var(--panel);border-color:var(--rule-strong)}
.btn{background:var(--accent) !important;color:#ffffff !important;border:1px solid var(--accent) !important}
.btn:hover{background:#09538a !important;filter:none !important}
.btn:disabled,button:disabled{background:var(--panel-2) !important;color:var(--faint) !important;border-color:var(--rule) !important;cursor:default}
.ftab,.filter-tab,.tab{background:transparent !important;color:var(--ink-2) !important;border:0 !important;border-bottom:2px solid transparent !important;
 border-radius:0 !important;padding:6px 4px !important;margin-right:14px;font-weight:600}
.ftab.on,.filter-tab.on,.filter-tab.active,.tab.on,.tab.active{color:var(--accent-ink) !important;border-bottom-color:var(--accent) !important}

/* forms */
input:not([type=checkbox]):not([type=radio]):not([type=range]):not([type=submit]):not([type=button]),select,textarea{
 background:#ffffff !important;color:var(--ink) !important;border:1px solid #b9c1c7 !important;border-radius:3px !important;font-family:var(--sans)}
input:focus,select:focus,textarea:focus{border-color:var(--accent) !important;outline:2px solid #cfe0f0 !important;outline-offset:0}
::placeholder{color:var(--faint) !important}
select option{background:#ffffff;color:var(--ink)}
label{color:var(--ink-2)}

/* tables */
table{border-collapse:collapse;background:transparent !important;color:var(--ink);font-variant-numeric:tabular-nums}
th{background:var(--panel) !important;color:var(--ink-2) !important;font-weight:600;text-align:left;
 border-bottom:1px solid var(--rule-strong) !important;letter-spacing:0;text-transform:none}
td{border-color:var(--rule-2) !important}
tr:hover td{background:transparent}

/* ---------- projects page ---------- */
.pg-home .top{display:none !important}
.pg-home .hero{padding-top:34px !important;padding-bottom:14px !important}
.pg-home .hero h1{font-size:32px !important;margin:0 0 10px !important;font-weight:600 !important}
.pg-home .hero .tag{max-width:760px;margin:0 !important;font-size:16.5px !important;line-height:1.6 !important;font-weight:400 !important;
 background:none !important;border:0 !important;padding:0 !important}
.pg-home .wrap{padding-bottom:56px !important;margin-top:0 !important}
.pg-home .start{background:var(--panel) !important;border:1px solid var(--rule-2) !important;border-radius:4px !important;padding:14px 18px !important;margin:6px 0 4px !important}
.pg-home .sh-head{color:var(--ink) !important;font-size:15px !important}
.pg-home .sh-x{color:var(--mut) !important;background:none !important;border:0 !important}
.pg-home .step .n{background:none !important;color:var(--ink) !important;border:1px solid var(--rule-strong) !important;border-radius:50% !important;font-weight:600 !important}
.pg-home .step b{color:var(--ink) !important}
.pg-home .step span{color:var(--ink-2) !important}
.pg-home .sh-cta .go{background:var(--accent) !important;color:#ffffff !important;border-radius:3px !important;padding:7px 14px !important}
.pg-home .sh-cta .go2{background:#ffffff !important;color:var(--ink) !important;border:1px solid #b9c1c7 !important;border-radius:3px !important;padding:7px 14px !important}
.pg-home .toolbar{margin:22px 0 0 !important;border-bottom:1px solid var(--rule)}
.pg-home .agents{display:block !important;border-top:0}
.pg-home .agent{display:grid !important;grid-template-columns:1fr auto;column-gap:28px;align-items:start;
 padding:18px 2px !important;margin:0 !important;background:none !important;border:0 !important;
 border-bottom:1px solid var(--rule) !important;border-radius:0 !important;color:var(--ink) !important;text-decoration:none !important}
.pg-home .agent[style*="display: none"],.pg-home .agent[style*="display:none"]{display:none !important}
.pg-home .agent .ic{display:none !important}
.pg-home .agent .nm{grid-column:1;font-family:var(--serif) !important;font-size:20px !important;font-weight:600 !important;
 color:var(--accent-ink) !important;margin:0 0 4px !important}
.pg-home .agent:hover .nm{text-decoration:underline}
.pg-home .agent .ds{grid-column:1;color:var(--ink-2) !important;font-size:15px !important;max-width:720px}
.pg-home .agent .badge{grid-column:2;grid-row:1;margin:5px 0 0 !important;background:none !important;
 color:var(--mut) !important;border:0 !important;font-size:14px !important;font-weight:400 !important;padding:0 !important}
.pg-home .agent.add{display:block !important;text-align:left !important;min-height:0 !important;padding:16px 2px !important;
 border-bottom:0 !important;cursor:pointer}
.pg-home .agent.add .plus{display:none !important}
.pg-home .agent.add .nm{font-family:var(--sans) !important;font-size:15px !important;color:var(--accent-ink) !important}
.pg-home .agent.add .nm::before{content:"+ "}
.pg-home .agent.add .ds{color:var(--mut) !important;font-size:14px !important}
.pg-home #createPanel{background:#ffffff !important;border:1px solid var(--rule) !important;border-radius:4px !important}
.pg-home .foot{text-align:left !important;border-top:1px solid var(--rule);padding-top:14px;color:var(--mut) !important}

/* ---------- bar charts drawn with HTML (dataset analysis and others): one muted colour, square ends, an axis line ---------- */
.bar .track{background:transparent !important;border-radius:0 !important;border-left:1px solid var(--rule-strong) !important}
.bar .fill{background:#4f7fab !important;border-radius:0 !important}
.bar .lab{color:var(--ink-2) !important}
.bar .n{color:var(--mut) !important;font-variant-numeric:tabular-nums}
/* ---------- project page ---------- */
.pg-project>.wrap>.card{border:0 !important;padding:6px 0 0 !important;background:none !important}
.pg-project .top a.bc{font-size:14px}
.pg-project .badge{background:#ffffff !important;border:1px solid var(--rule) !important;color:var(--ink-2) !important;font-size:12.5px !important;padding:2px 8px !important}
/* ---------- sign-in page ---------- */
.pg-login .glow,.pg-login .mark,.pg-login .feat{display:none !important}
.pg-login{display:block !important;min-height:100vh}
.pg-login>main.card{max-width:440px !important;margin:12vh auto 40px !important;padding:30px 32px !important;text-align:left !important;
 background:#ffffff !important;border:1px solid var(--rule) !important;border-top:3px solid var(--accent) !important;border-radius:2px !important}
.pg-login .lab{font-family:var(--serif) !important;font-size:15px !important;color:var(--mut) !important;margin:0 0 4px !important;font-weight:600 !important}
.pg-login h1{font-size:30px !important;margin:0 0 10px !important}
.pg-login .sub{color:var(--ink-2) !important;font-size:15px !important;margin:0 0 18px !important}

/* ---------- phones ---------- */
@media (max-width:768px){
 body.ac{--gut:16px}
 #_appnav{padding:0 16px;gap:0 12px;min-height:0}
 #_appnav ._brand{padding:10px 0 2px;flex:1 1 auto}
 #_appnav ._lab{font-size:17px}
 #_appnav ._sys{font-size:13px}
 #_appnav #_authbadge{order:2;margin-left:auto !important;padding-top:8px !important;font-size:13px !important}
 #_appnav ._row{order:3;flex:1 1 100%;flex-wrap:nowrap;margin:0 -4px}
 #_appnav ._lk a{padding:9px 7px 10px;font-size:15px}
 #_appnav ._more>button{padding:6px 7px;font-size:15px}
 #_appnav ._menu{left:auto;right:0}
 #_appnav ._thsw{display:none !important}
 #_appnav ._menu a._thm{display:block !important;border-top:1px solid var(--rule) !important;margin-top:4px}
 #_syncalarm,#_schedalarm{padding:6px 16px !important;font-size:13.5px !important}
 #_syncalarm>span:nth-child(2),#_schedalarm>span:nth-child(2){display:none}
 body.ac h1{font-size:24px}
 body.ac table{display:block;overflow-x:auto;max-width:100%;-webkit-overflow-scrolling:touch}
 .pg-gallery .grid{grid-template-columns:repeat(2,minmax(0,1fr)) !important;gap:10px !important}
 body.ac>.top h1{font-size:24px !important}
 .pg-home .hero h1{font-size:26px !important}
 .pg-home .hero .tag{font-size:15.5px !important}
 .pg-home .agent{grid-template-columns:1fr;row-gap:4px}
 .pg-home .agent .badge{grid-column:1;grid-row:auto;justify-self:start}
 .pg-login>main.card{margin:6vh 16px 30px !important;padding:24px 20px !important}
}
</style>'''


def head_html():
    css = CSS.replace("__F__", _FONTS)
    for k, v in {"__INK2__": INK2, "__INK__": INK, "__MUT__": MUT, "__FAINT__": FAINT, "__PANEL2__": PANEL2,
                 "__PANEL__": PANEL, "__RULE2__": RULE2, "__RULES__": RULE_STRONG, "__RULE__": RULE,
                 "__ACCI__": FAM["accent"]["text"], "__ACCT__": FAM["accent"]["tint"], "__ACCR__": FAM["accent"]["rule"],
                 "__ACC__": FAM["accent"]["fill"], "__OK__": FAM["ok"]["text"], "__WARN__": FAM["warn"]["text"],
                 "__BAD__": FAM["bad"]["text"]}.items():
        css = css.replace(k, v)
    return ('<link rel="preload" href="%sSourceSans3-Regular-latin.woff2" as="font" type="font/woff2" crossorigin>'
            '<link rel="preload" href="%sSourceSerif4-Regular-latin.woff2" as="font" type="font/woff2" crossorigin>'
            % (_FONTS, _FONTS)) + css
