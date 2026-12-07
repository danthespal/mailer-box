"""Build a box page from a mailer-box dieline PDF.

The PDF must use the same layout and colours as the existing dielines:
navy = cut, red = fold (big), green = bleed, grey corner marks = sheet.

    python tools/dieline_to_page.py DIELINE.pdf TEMPLATE.html OUT.html "145 × 89 × 50"

Copies TEMPLATE.html (an existing box page) to OUT.html with the geometry
object `G`, the title, heading and sheet size replaced. Coordinates are mm,
origin at the top left of the PDF page. Needs PyMuPDF (`pip install pymupdf`).
"""
import json
import math
import re
import sys

import pymupdf

MM = 25.4 / 72
EPS = 0.01  # mm: points closer than this are the same node
CURVE_STEPS = 8


def colour_kind(c):
    if not c:
        return None
    r, g, b = c
    if r > 0.8 and g < 0.3 and b < 0.3:
        return 'fold'
    if b > 0.3 and r < 0.2 and g < 0.25:
        return 'cut'
    if g > 0.6 and r < 0.5 and b < 0.4:
        return 'bleed'
    if abs(r - g) < 0.02 and abs(g - b) < 0.02 and 0.3 < r < 0.7:
        return 'mark'
    return None


def flatten(items):
    """PyMuPDF path items -> list of sub-paths, each a list of (x, y) in mm."""
    subs, last = [], None
    for it in items:
        if it[0] == 're':
            r = it[1]
            subs.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)])
            last = None
            continue
        a = it[1]
        if last is None or abs(a.x - last.x) > 1e-3 or abs(a.y - last.y) > 1e-3:
            subs.append([(a.x, a.y)])
        if it[0] == 'l':
            subs[-1].append((it[2].x, it[2].y))
        elif it[0] == 'c':
            p0, p1, p2, p3 = it[1:5]
            for i in range(1, CURVE_STEPS + 1):
                t = i / CURVE_STEPS
                u = 1 - t
                subs[-1].append((u**3 * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t**3 * p3.x,
                                 u**3 * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t**3 * p3.y))
        else:
            raise ValueError(f'unsupported path item {it[0]}')
        last = it[-1]
    return [[(x * MM, y * MM) for x, y in s] for s in subs]


def read_pdf(path):
    page = pymupdf.open(path)[0]
    out = {'cut': [], 'fold': [], 'bleed': [], 'mark': []}
    for d in page.get_drawings():
        if d['type'] != 's':
            continue
        k = colour_kind(d['color'])
        if k:
            out[k] += flatten(d['items'])
    return page.rect.width * MM, page.rect.height * MM, out


# ---------- planar graph: cut + fold lines split into faces

def seg_hit(a, b, c, d):
    """Intersection parameters of segments ab and cd (proper crossings and touches)."""
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    den = rx * sy - ry * sx
    if abs(den) < 1e-12:
        return None
    t = ((c[0] - a[0]) * sy - (c[1] - a[1]) * sx) / den
    u = ((c[0] - a[0]) * ry - (c[1] - a[1]) * rx) / den
    la, lc = math.hypot(rx, ry), math.hypot(sx, sy)
    if -EPS / la <= t <= 1 + EPS / la and -EPS / lc <= u <= 1 + EPS / lc:
        return (a[0] + t * rx, a[1] + t * ry)
    return None


def on_seg(p, a, b):
    rx, ry = b[0] - a[0], b[1] - a[1]
    L2 = rx * rx + ry * ry
    t = ((p[0] - a[0]) * rx + (p[1] - a[1]) * ry) / L2
    if t <= 0 or t >= 1:
        return None
    q = (a[0] + t * rx, a[1] + t * ry)
    return t if math.hypot(p[0] - q[0], p[1] - q[1]) < EPS else None


def close_gaps(folds, cuts, reach=1.0):
    """Extend fold ends that stop just short of another line (dielines often leave a hair gap)."""
    cut_segs = [(a, b) for pl in cuts for a, b in zip(pl, pl[1:])]
    out = []
    for i, f in enumerate(folds):
        segs = cut_segs + [(a, b) for pl in folds[:i] + folds[i + 1:] for a, b in zip(pl, pl[1:])]
        f = list(f)
        for end, prev in ((0, 1), (-1, -2)):
            p, q = f[end], f[prev]
            # a fold end is closed only where it meets a cut; a corner with another fold can still leak
            if any(math.dist(p, a) < EPS or math.dist(p, b) < EPS or on_seg(p, a, b) is not None for a, b in cut_segs):
                continue
            L = math.dist(p, q)
            far = (p[0] + (p[0] - q[0]) / L * reach, p[1] + (p[1] - q[1]) / L * reach)
            hits = [h for a, b in segs if (h := seg_hit(p, far, a, b)) and math.dist(h, p) > EPS]
            if hits:
                f[end] = min(hits, key=lambda h: math.dist(h, p))
        out.append(f)
    return out


def faces_of(polylines):
    segs = [(a, b) for pl in polylines for a, b in zip(pl, pl[1:]) if math.dist(a, b) > EPS]
    cuts = [[0.0, 1.0] for _ in segs]
    for i, (a, b) in enumerate(segs):
        for j in range(i + 1, len(segs)):
            c, d = segs[j]
            if max(a[0], b[0]) < min(c[0], d[0]) - EPS or max(c[0], d[0]) < min(a[0], b[0]) - EPS:
                continue
            if max(a[1], b[1]) < min(c[1], d[1]) - EPS or max(c[1], d[1]) < min(a[1], b[1]) - EPS:
                continue
            p = seg_hit(a, b, c, d)
            pts = [p] if p else [c, d, a, b]  # parallel: shared or overlapping points
            for q in pts:
                t = on_seg(q, a, b)
                if t is not None:
                    cuts[i].append(t)
                u = on_seg(q, c, d)
                if u is not None:
                    cuts[j].append(u)
    nodes, edges = [], set()

    def node(p):
        for k, q in enumerate(nodes):
            if abs(p[0] - q[0]) < EPS and abs(p[1] - q[1]) < EPS:
                return k
        nodes.append(p)
        return len(nodes) - 1

    for (a, b), ts in zip(segs, cuts):
        ts = sorted(set(round(t, 9) for t in ts))
        ids = [node((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))) for t in ts]
        for u, v in zip(ids, ids[1:]):
            if u != v:
                edges.add((min(u, v), max(u, v)))
    adj = {}
    for u, v in edges:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    # drop dangling ends (cut ticks that run past a line)
    stack = [k for k, n in adj.items() if len(n) == 1]
    while stack:
        k = stack.pop()
        for n in adj.pop(k, ()):
            adj[n].discard(k)
            if len(adj[n]) == 1:
                stack.append(n)
    ang = lambda u, v: math.atan2(nodes[v][1] - nodes[u][1], nodes[v][0] - nodes[u][0])
    order = {u: sorted(ns, key=lambda v: ang(u, v)) for u, ns in adj.items()}
    seen, faces = set(), []
    for u in order:
        for v in order[u]:
            if (u, v) in seen:
                continue
            loop, a, b = [], u, v
            while (a, b) not in seen:
                seen.add((a, b))
                loop.append(a)
                ns = order[b]
                c = ns[(ns.index(a) - 1) % len(ns)]
                a, b = b, c
            faces.append([nodes[k] for k in loop])
    area = lambda q: sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(q, q[1:] + q[:1])) / 2
    outer = max(faces, key=lambda q: abs(area(q)))
    sign = -math.copysign(1, area(outer))
    return [simplify(q) for q in faces if area(q) * sign > 0]


def simplify(q):
    out = []
    n = len(q)
    for i, p in enumerate(q):
        a, b = q[i - 1], q[(i + 1) % n]
        cross = (p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])
        if abs(cross) / max(math.dist(a, b), 1e-9) > 1e-4:
            out.append(p)
    return out


def clip_below(q, y0):
    """Part of polygon q with y >= y0 (Sutherland-Hodgman against one horizontal line)."""
    out = []
    for a, b in zip(q, q[1:] + q[:1]):
        if a[1] >= y0:
            out.append(a)
        if (a[1] >= y0) != (b[1] >= y0):
            t = (y0 - a[1]) / (b[1] - a[1])
            out.append((a[0] + t * (b[0] - a[0]), y0))
    return out


def open_ring(q):
    return q[:-1] if math.dist(q[0], q[-1]) < EPS else q


def centroid(q):
    return (sum(p[0] for p in q) / len(q), sum(p[1] for p in q) / len(q))


def bbox(q):
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return min(xs), min(ys), max(xs), max(ys)


def area(q):
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(q, q[1:] + q[:1]))) / 2


# ---------- which face is which

def shared_folds(f1, f2, folds):
    """Fold segments lying on the boundary of both faces."""
    def on_edge(p, q):
        return any(math.dist(p, a) < EPS or on_seg(p, a, b) is not None or math.dist(p, b) < EPS
                   for a, b in zip(q, q[1:] + q[:1]))
    out = []
    for a, b in folds:
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if on_edge(mid, f1) and on_edge(mid, f2):
            out.append((a, b))
    return out


def identify(faces, folds):
    fs = [(a, b) for pl in folds for a, b in zip(pl, pl[1:])]
    links = {}
    for i in range(len(faces)):
        for j in range(i + 1, len(faces)):
            s = shared_folds(faces[i], faces[j], fs)
            if s:
                links[i, j] = links[j, i] = s
    nb = lambda i: [j for j in range(len(faces)) if (i, j) in links]
    # the base has the most hinged neighbours: back, front, both sides and the tongue
    base = max(range(len(faces)), key=lambda i: len(nb(i)))
    x0, y0, x1, y1 = bbox(faces[base])

    def side(i, j):
        """Direction of face j from face i, judged by the shared fold."""
        (a, b), *_ = links[i, j]
        if abs(a[1] - b[1]) < EPS:
            return 'up' if centroid(faces[j])[1] < a[1] else 'down'
        return 'left' if centroid(faces[j])[0] < a[0] else 'right'

    ids = {'base': base}
    for j in nb(base):
        s, (fx0, fy0, fx1, fy1) = side(base, j), bbox(faces[j])
        if s == 'up':
            ids['back'] = j
        elif s == 'left':
            ids['soL'] = j
        elif s == 'right':
            ids['soR'] = j
        elif fx1 - fx0 > (x1 - x0) * .8:
            ids['front'] = j
        else:
            ids['tA'] = j  # tongue root, hinged inside the base

    def child(parent, s, name, exclude=()):
        cands = [j for j in nb(ids[parent]) if side(ids[parent], j) == s and j not in ids.values() and j not in exclude]
        if len(cands) != 1:
            raise ValueError(f'{name}: expected one face {s} of {parent}, found {len(cands)}')
        ids[name] = cands[0]

    child('soL', 'left', 'siL')
    child('soR', 'right', 'siR')
    child('front', 'left', 'feL')
    child('front', 'right', 'feR')
    child('back', 'left', 'beL')
    child('back', 'right', 'beR')
    child('back', 'up', 'lid')
    child('lid', 'left', 'dL')
    child('lid', 'right', 'dR')
    child('lid', 'up', 'tuck')
    child('tuck', 'left', 'teL')
    child('tuck', 'right', 'teR')
    child('tuck', 'up', 'lock')
    child('tA', 'down', 'tB')
    return ids, links


def hinge(links, i, j):
    """The fold line between faces i and j, as its two extreme points."""
    pts = [p for s in links[i, j] for p in s]
    horiz = abs(pts[0][1] - pts[1][1]) < EPS
    key = (lambda p: p[0]) if horiz else (lambda p: p[1])
    return [min(pts, key=key), max(pts, key=key)]


def build(pdf):
    W, H, L = read_pdf(pdf)
    closed = [s for s in L['cut'] if math.dist(s[0], s[-1]) < EPS]
    outline = max(closed, key=lambda s: area(s[:-1]))
    small = [s for s in L['cut'] if s is not outline]
    L['fold'] = close_gaps(L['fold'], L['cut'])
    faces = faces_of(L['cut'] + L['fold'])
    ids, links = identify(faces, L['fold'])
    F = {k: faces[i] for k, i in ids.items()}
    used = set(ids.values())
    slivers = [q for i, q in enumerate(faces) if i not in used]
    parents = {'tA': 'base', 'front': 'base', 'back': 'base', 'soL': 'base', 'soR': 'base',
               'feL': 'front', 'feR': 'front', 'beL': 'back', 'beR': 'back', 'siL': 'soL', 'siR': 'soR',
               'lid': 'back', 'dL': 'lid', 'dR': 'lid', 'tuck': 'lid', 'teL': 'tuck', 'teR': 'tuck'}
    hinges = {k: hinge(links, ids[k], ids[p]) for k, p in parents.items()}
    lockH = hinge(links, ids['lock'], ids['tuck'])
    tBH = hinge(links, ids['tB'], ids['tA'])

    xL, xR = hinges['soL'][0][0], hinges['soR'][0][0]
    yB, yF = hinges['back'][0][1], hinges['front'][0][1]
    lidY0, lidY1 = hinges['tuck'][0][1], hinges['lid'][0][1]
    lockY = lockH[0][1]
    # The tuck ends at the lock hinge: the 1 mm lip inside the gap is left open for the tongue,
    # as in the other box pages, whose tongue animation is tuned to clear that edge.
    F['tuck'] = clip_below(F['tuck'], lockY)
    t0, t1 = bbox(F['tA'])[0], bbox(F['tA'])[2]
    Bl = bbox(F['tB'])[3] - tBH[0][1]
    lx0, ly0, lx1, _ = bbox(F['lock'])
    Ld = lockY - ly0

    def gap_in(face_a, face_b, y):
        """Width of the opening in the fold line between two faces: the span between its fold pieces."""
        xs = sorted(x for s in links[ids[face_a], ids[face_b]] for x in (s[0][0], s[1][0]))
        inner = [(xs[k], xs[k + 1]) for k in range(1, len(xs) - 1, 2)]
        return max(inner, key=lambda g: g[1] - g[0])

    slit = gap_in('front', 'base', yF)
    gap = gap_in('lock', 'tuck', lockY)
    hole = [q for q in slivers if bbox(q)[1] < lidY0][0]
    hx0, hy0, hx1, hy1 = bbox(hole)
    slots = [s for s in small if len(s) == 4 and (abs(s[0][0] - xL) < EPS or abs(s[0][0] - xR) < EPS)]
    r2 = lambda v: round(v + 0, 2)
    m = {'hb': r2(yB - lidY1), 'ov': r2((lidY1 - lidY0) - (yF - yB)),
         'lt': r2(lidY0 - lockY), 'Bl': r2(Bl), 'tw': round(t1 - t0, 1), 'slit': round(slit[1] - slit[0], 1),
         'gap': round(gap[1] - gap[0], 1), 'lockW': round(lx1 - lx0, 1), 'Ld': round(Ld, 1),
         'slots': len(slots),
         'slotLen': round(max(abs(s[0][1] - s[-1][1]) for s in slots), 1) if slots else 0,
         'discW': round(hx1 - hx0, 1), 'discH': round(hy1 - hy0, 1)}
    marks = [p for s in L['mark'] for p in s]
    mx0, my0, mx1, my1 = bbox(marks)
    rp = lambda q: [[r2(x), r2(y)] for x, y in q]
    return {
        'W': round(W, 1), 'H': round(H, 1),
        'faces': {k: rp(q) for k, q in F.items()},
        'hinges': {k: rp(h) for k, h in hinges.items()},
        'slivers': [rp(q) for q in slivers],
        'cut': rp(open_ring(outline)), 'bleed': rp(open_ring(max(L['bleed'], key=len))),
        'small': [rp(s) for s in small], 'folds': [rp(s) for s in L['fold']],
        'prm': {'xL': r2(xL), 'xR': r2(xR), 'yB': r2(yB), 'yF': r2(yF), 'lockY': r2(lockY),
                't0': r2(t0), 't1': r2(t1), 'Bl': r2(Bl)},
        'Ld': round(Ld, 1), 'lockX': [r2(lx0), r2(lx1)], 'm': m,
        'board': [round(mx0 - 5, 1), round(my0 - 5, 1), round(mx1 + 5, 1), round(my1 + 5, 1)],
    }


def main(pdf, template, out, dims):
    G = build(pdf)
    lines = open(template, encoding='utf-8', newline='').read().split('\n')  # keep CRLF as is
    k = next(i for i, l in enumerate(lines) if l.startswith('const G='))
    rest = lines[k][len('const G='):]
    _, end = json.JSONDecoder().raw_decode(rest)
    fname = out.replace('\\', '/').split('/')[-1]
    meta = rest[end:]
    meta = re.sub(r'META=\{[^}]*\}', 'META=' + json.dumps({'dims': dims, 'file': fname}, ensure_ascii=False), meta)
    lines[k] = 'const G=' + json.dumps(G, separators=(',', ':')) + meta
    html = '\n'.join(lines)
    old = re.search(r'<h1>Cutie (.*?) mm</h1>', html).group(1)
    html = html.replace(f'Cutie {old} mm', f'Cutie {dims} mm')
    html = re.sub(r'toată pagina PDF \(\d+ × \d+ mm\)', f'toată pagina PDF ({round(G["W"])} × {round(G["H"])} mm)', html)
    open(out, 'w', encoding='utf-8', newline='').write(html)
    print(json.dumps(G['m'], ensure_ascii=False))


if __name__ == '__main__':
    main(*sys.argv[1:5])
