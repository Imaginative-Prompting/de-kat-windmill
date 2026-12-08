#!/usr/bin/env python3
"""The city round De Kat, from open data, into the app's two small files and two ground maps.

  build_city.py --raw <folder of downloads> --dims <blender/dimensions.json> --out <app/public/city>

Reads (fetch_city.py downloads them):
  rest.json, buildings-*.json   OpenStreetMap (Overpass), ODbL: footprints, water, land use, mills, bridges, roads
  bag-*.json                    3DBAG (tudelft3d and 3DGI, CC BY 4.0): each building's ground, roof and ridge heights, by id
  ahn{1m,2m}-{dsm,dtm}-*.tif    AHN (PDOK, CC0): laser heights; trees are what stands over the ground and isn't a building
Writes: city.json (header, mills, landmarks, bridges), city.bin (buildings and trees), ground-near.png, ground-far.png.
Everything is in the model's frame: metres east and north of site.origin_rd (RD New), the model's own axes.
"""
import argparse, glob, gzip, json, math, os, struct
from collections import defaultdict

import cv2
import numpy as np
from scipy import ndimage

NEAR_R = 1500.0          # every building, with roofs
FAR_R = 6000.0           # larger buildings only
FAR_MIN_AREA = 45.0
SITE_R = 70.0            # the model's own ground and water rule inside this (the river side of the dyke)
GROUND = {"near": {"half": 1024.0, "px": 2048}, "far": {"half": 8192.0, "px": 1536}}
OWN_BAG = {"0479100000002702", "0479100000050438"}  # De Kat with its shed, and the drying shed: the model's own


# ---------------------------------------------------------------------------------------------------------------- geo

def rd_from_wgs84(lat, lon):
    """RD New (EPSG:28992) from WGS84, the Schreutelkamp / Strang van Hees polynomial (< 0.5 m here)."""
    f = 0.36 * (lat - 52.15517440)
    l = 0.36 * (lon - 5.38720621)
    R = ((0, 1, 190094.945), (1, 1, -11832.228), (2, 1, -114.221), (0, 3, -32.391), (1, 0, -0.705),
         (3, 1, -2.340), (1, 3, -0.608), (0, 2, -0.008), (2, 3, 0.148))
    S = ((1, 0, 309056.544), (0, 2, 3638.893), (2, 0, 73.077), (1, 2, -157.984), (3, 0, 59.788),
         (0, 1, 0.433), (2, 2, -6.439), (1, 1, -0.032), (0, 4, 0.092), (1, 4, -0.054))
    x = 155000.0 + sum(c * f ** p * l ** q for p, q, c in R)
    y = 463000.0 + sum(c * f ** p * l ** q for p, q, c in S)
    return x, y


class Frame:
    def __init__(self, origin):
        self.ox, self.oy = origin

    def pts(self, geometry):
        """[(east, north)] metres from a list of {lat, lon}."""
        lat = np.array([g["lat"] for g in geometry], np.float64)
        lon = np.array([g["lon"] for g in geometry], np.float64)
        x, y = rd_from_wgs84(lat, lon)
        return np.stack([x - self.ox, y - self.oy], 1)


def rings_of(el, frame):
    """(outers, inners) of a way or a multipolygon relation, as closed point arrays."""
    if "xy" in el:  # already in the model's frame (a 3D BAG outline)
        return el["xy"], []
    if el["type"] == "way":
        g = el.get("geometry")
        if not g or len(g) < 3:
            return [], []
        return [frame.pts(g)], []
    outs, inns = [], []
    for role, store in (("outer", outs), ("inner", inns)):
        segs = [[(p["lat"], p["lon"]) for p in m["geometry"]] for m in el.get("members", [])
                if m.get("type") == "way" and m.get("geometry") and (m.get("role") or "outer") == role]
        while segs:
            ring = segs.pop()
            grew = True
            while ring[0] != ring[-1] and grew:
                grew = False
                for i, s in enumerate(segs):
                    if s[0] == ring[-1]:
                        ring += s[1:]
                    elif s[-1] == ring[-1]:
                        ring += s[::-1][1:]
                    elif s[-1] == ring[0]:
                        ring = s[:-1] + ring
                    elif s[0] == ring[0]:
                        ring = s[::-1][:-1] + ring
                    else:
                        continue
                    segs.pop(i)
                    grew = True
                    break
            if len(ring) >= 3:
                store.append(frame.pts([{"lat": a, "lon": b} for a, b in ring]))
    return outs, inns


def area_of(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def clean(p):
    """Drop the closing repeat and near-duplicate points; counter-clockwise (east, north)."""
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    keep = [p[0]]
    for q in p[1:]:
        if np.hypot(*(q - keep[-1])) > 0.25:
            keep.append(q)
    p = np.array(keep)
    if len(p) >= 3 and area_of(p) < 0:
        p = p[::-1]
    return p


# --------------------------------------------------------------------------------------------------------- the inputs

def load_elements(paths):
    seen, out = set(), []
    for path in paths:
        with open(path) as fh:
            doc = json.load(fh)
        if "remark" in doc and "error" in str(doc["remark"]).lower():
            raise SystemExit(f"{path}: Overpass answered a partial result: {doc['remark']}")
        for e in doc["elements"]:
            k = (e["type"], e["id"])
            if k not in seen:
                seen.add(k)
                out.append(e)
    return out


def load_bag_outlines(paths, frame):
    """3D BAG's footprints as stand-ins for OSM buildings (the Dutch OSM buildings are imports of the same register)."""
    out = []
    for path in paths:
        with open(path) as fh:
            for f in json.load(fh)["features"]:
                g = f.get("geometry")
                if not g:
                    continue
                polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
                ref = f["properties"]["identificatie"].rsplit(".", 1)[-1]
                xy = [np.array(p[0], np.float64)[:, :2] - [frame.ox, frame.oy] for p in polys if len(p[0]) >= 3]
                if xy:
                    out.append({"type": "bag", "id": int(ref), "tags": {"building": "yes", "ref:bag": ref}, "xy": xy})
    return out


def load_bag(paths):
    bag = {}
    for path in paths:
        with open(path) as fh:
            for f in json.load(fh)["features"]:
                p = f["properties"]
                bag[p["identificatie"].rsplit(".", 1)[-1]] = p
    return bag


def mosaic(raw, stem, layer, tiles, tile_px):
    """An AHN mosaic, row 0 = north. tiles = tiles per side; file ix (east), iy (north)."""
    out = np.full((tiles * tile_px, tiles * tile_px), np.nan, np.float32)
    for ix in range(tiles):
        for iy in range(tiles):
            path = os.path.join(raw, f"{stem}-{layer}-{ix}-{iy}.tif")
            a = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # float32 with a floating-point predictor: libtiff reads it
            if a is None or a.dtype != np.float32:
                raise SystemExit(f"{path}: not a float elevation tile")
            if a.shape != (tile_px, tile_px):
                a = cv2.resize(a, (tile_px, tile_px), interpolation=cv2.INTER_NEAREST)
            a[(a > 1000) | (a < -100)] = np.nan
            row = (tiles - 1 - iy) * tile_px
            out[row:row + tile_px, ix * tile_px:(ix + 1) * tile_px] = a
    return out


def fill_nearest(a):
    bad = np.isnan(a)
    if not bad.any():
        return a
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


# ---------------------------------------------------------------------------------------------------------- buildings

def hash01(i, salt=0):
    v = (int(i) * 2654435761 + salt * 374761393) & 0xFFFFFFFF
    v ^= v >> 15
    v = (v * 2246822519) & 0xFFFFFFFF
    v ^= v >> 13
    return (v & 0xFFFFFF) / float(1 << 24)


# Palette index → what the app draws (city.ts WALLS keeps the colours): walls and roof.
ST_BRICK_RED, ST_BRICK_BROWN, ST_BRICK_DARK, ST_RENDER, ST_ZAAN_GREEN, ST_ZAAN_BLACK = 0, 1, 2, 3, 4, 5
ST_SHED_GREY, ST_SHED_WHITE, ST_SHED_BLUE, ST_FLATS, ST_CHURCH, ST_GLASS = 6, 7, 8, 9, 10, 11
ROOF_RED = 0x40      # else dark
ROOF_FLAT = 0x80


def style_of(tags, osm_id, area, r, e, n, height, gabled, by_mill):
    b = tags.get("building", "yes")
    u = hash01(osm_id, 1)
    red = ROOF_RED if hash01(osm_id, 2) < 0.45 else 0
    if b in ("church", "chapel", "cathedral") or tags.get("amenity") == "place_of_worship":
        return ST_CHURCH
    if b == "greenhouse":
        return ST_GLASS
    wood = tags.get("material") == "wood" or "zaans" in str(tags.get("colour", "")).lower()
    # The barns at a mill's foot: tarred boarding under orange pantiles, as in every photograph of them.
    if by_mill and area < 1400:
        return ST_ZAAN_BLACK | ROOF_RED
    # The Zaanse Schans: the wooden museum village on De Kat's own bank.
    schans = -60 < e < 520 and -260 < n < 420 and area < 600 and r < 560
    if wood or schans:
        st = ST_ZAAN_GREEN if u < 0.5 else ST_ZAAN_BLACK if u < 0.86 else ST_BRICK_DARK
        return st | (ROOF_RED if hash01(osm_id, 3) < 0.7 else 0)
    # The old villages along the river (Zaandijk's dyke): painted wood among the brick (an estimate).
    if r < 800 and area < 320 and hash01(osm_id, 6) < 0.34:
        st = ST_ZAAN_GREEN if u < 0.7 else ST_ZAAN_BLACK if u < 0.82 else ST_RENDER
        return st | (ROOF_RED if hash01(osm_id, 3) < 0.6 else 0)
    if b in ("industrial", "warehouse", "commercial", "retail", "hangar", "supermarket") or (area > 900 and not gabled):
        return (ST_SHED_GREY if u < 0.5 else ST_SHED_WHITE if u < 0.78 else ST_SHED_BLUE if u < 0.86 else ST_BRICK_BROWN)
    if height > 13 and not gabled:
        return ST_FLATS if u < 0.65 else ST_BRICK_BROWN
    st = ST_BRICK_RED if u < 0.38 else ST_BRICK_BROWN if u < 0.68 else ST_BRICK_DARK if u < 0.82 else ST_RENDER if u < 0.9 else ST_ZAAN_GREEN
    return st | red


def heights_of(tags, bag_row, area, osm_id):
    """(eave, rise): metres above the building's ground; rise 0 = a flat roof."""
    b = tags.get("building", "yes")
    if bag_row:
        g = bag_row.get("b3_h_maaiveld")
        p50, p70, lo, nok = (bag_row.get(k) for k in ("b3_h_50p", "b3_h_70p", "b3_h_min", "b3_h_nok"))
        kind = bag_row.get("b3_dak_type")
        if g is not None and p50 is not None:
            mid = p50 - g
            # A gable's heights run evenly from eave to ridge, so its 70th percentile stands well over its median (about
            # 0.39 of the way to the ridge). Level with it under a far higher "ridge" is a lift shaft or a silo on a flat
            # roof (the block behind the Julianabrug in IMG_2058), not a roof to pitch.
            spike = nok is not None and p70 is not None and nok - p50 > 3.0 and p70 - p50 < 0.08 * (nok - p50)
            if kind == "slanted" and area < 700 and not spike:
                ridge = (nok - g) if nok is not None else (p70 - g) + 1.2
                eave = max(2.0, min(2 * mid - ridge, ridge - 0.6), (lo - g) if lo is not None else 2.0)
                eave = min(eave, ridge - 0.4)
                if ridge > 2.4:
                    return max(2.0, eave), max(0.4, ridge - max(2.0, eave))
            return max(2.2, (p70 if p70 is not None else p50) - g), 0.0
    if "height" in tags:
        try:
            return max(2.2, float(str(tags["height"]).split()[0].replace(",", "."))), 0.0
        except ValueError:
            pass
    if "building:levels" in tags:
        try:
            return max(2.4, 2.9 * float(str(tags["building:levels"]).split(";")[0])), 0.0
        except ValueError:
            pass
    if b in ("shed", "garage", "garages", "hut", "roof") or area < 30:
        return 2.5, 0.0
    if b in ("industrial", "warehouse"):
        return 7.5, 0.0
    return 3.5 + 2.0 * hash01(osm_id, 4), 2.2


def build_buildings(elements, frame, bag):
    raw = []
    for e in elements:
        tags = e.get("tags", {})
        if "building" not in tags or tags.get("man_made") == "windmill" or tags.get("building") == "windmill":
            continue
        ref = tags.get("ref:bag", "")
        if ref in OWN_BAG:
            continue
        outs, _ = rings_of(e, frame)
        for p in outs:
            p = clean(p)
            if len(p) < 3:
                continue
            area = abs(area_of(p))
            c = p.mean(0)
            r = float(np.hypot(*c))
            if r > FAR_R or area < 9 or r < 22:
                continue
            if r > NEAR_R and area < FAR_MIN_AREA:
                continue
            eave, rise = heights_of(tags, bag.get(ref), area, e["id"])
            (rx, ry), (w, h), ang = cv2.minAreaRect((p - c).astype(np.float32))
            if w < 0.5 or h < 0.5:
                continue
            if w >= h:
                length, width, theta = w, h, math.radians(ang)
            else:
                length, width, theta = h, w, math.radians(ang + 90)
            raw.append({"id": e["id"], "tags": tags, "p": p, "area": area, "r": r, "c": c,
                        "rc": c + np.array([rx, ry]), "len": float(length), "wid": float(width),
                        "theta": theta % math.pi, "rect": area / max(w * h, 1e-3), "eave": eave, "rise": rise,
                        "matched": ref in bag})
    # A terraced house's ridge runs along its row, across its long side: it has neighbours beside its long walls.
    cell = defaultdict(list)
    for i, b in enumerate(raw):
        cell[(int(b["rc"][0] // 20), int(b["rc"][1] // 20))].append(i)
    for b in raw:
        b["terrace"] = False
        if not (b["rise"] > 0 and b["area"] < 220 and b["len"] > b["wid"] * 1.12):
            continue
        across = np.array([-math.sin(b["theta"]), math.cos(b["theta"])])
        along = np.array([math.cos(b["theta"]), math.sin(b["theta"])])
        kx, ky = int(b["rc"][0] // 20), int(b["rc"][1] // 20)
        sides = 0
        for sign in (1, -1):
            hit = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in cell.get((kx + dx, ky + dy), ()):
                        o = raw[j]
                        if o is b:
                            continue
                        d = o["rc"] - b["rc"]
                        a, l = float(d @ across) * sign, abs(float(d @ along))
                        if b["wid"] * 0.7 < a < b["wid"] * 1.45 and l < b["len"] * 0.25:
                            hit = True
            sides += hit
        b["terrace"] = sides >= 1
    return raw


def q(v, step, lo, hi):
    return int(max(lo, min(hi, round(v / step))))


def pack_buildings(raw, mills):
    rects, polys, church_towers = [], [], []
    for b in raw:
        gabled = b["rise"] > 0
        e, n = b["c"]
        by_mill = b["r"] < 900 and any(m["span"] >= 11 and math.hypot(e - m["e"], n - m["n"]) < 38 for m in mills)
        st = style_of(b["tags"], b["id"], b["area"], b["r"], float(e), float(n), b["eave"] + b["rise"], gabled, by_mill)
        if not gabled:
            st |= ROOF_FLAT
        near = b["r"] <= NEAR_R
        simple = b["rect"] >= (0.74 if near else 0.55) or b["area"] < (140 if near else 700)
        if (st & 0x3F) == ST_CHURCH:
            top = b["eave"] + b["rise"]
            if top > 12:
                church_towers.append({"e": round(float(e), 1), "n": round(float(n), 1), "kind": "church",
                                      "h": round(min(60.0, top * 1.7), 1), "r": 3.2})
        if simple and b["len"] <= 63.5:
            length, width, theta = b["len"], b["wid"], b["theta"]
            if b["terrace"]:
                length, width, theta = width, length, (theta + math.pi / 2) % math.pi
            cx, cy = b["rc"]
            rects.append((q(cx, 0.25, -32767, 32767), q(cy, 0.25, -32767, 32767), int(theta / math.pi * 256) & 255,
                          q(length / 2, 0.25, 4, 255), q(width / 2, 0.25, 4, 255),
                          q(b["eave"], 0.2, 8, 255), q(b["rise"], 0.2, 0, 255), st))
        else:
            eps = 0.7 if near else 3.0
            p = cv2.approxPolyDP(b["p"].astype(np.float32), eps, True).reshape(-1, 2)
            if len(p) < 3:
                continue
            if area_of(p) < 0:
                p = p[::-1]
            # A pitched roof on an irregular plan is drawn flat at its middle height.
            top = b["eave"] + 0.5 * b["rise"]
            polys.append((st | ROOF_FLAT, q(top, 0.2, 8, 255),
                          [(q(x, 0.25, -32767, 32767), q(y, 0.25, -32767, 32767)) for x, y in p[:250]]))
    return rects, polys, church_towers


# ------------------------------------------------------------------------------------------------------------- ground

WIDTH = {"motorway": 24, "trunk": 16, "primary": 11, "secondary": 9, "tertiary": 8, "unclassified": 6,
         "residential": 6.5, "pedestrian": 5, "motorway_link": 8}
WATERWAY = {"river": 40, "canal": 9, "stream": 3, "ditch": 2.6, "drain": 1.8}


def classes(rest, frame):
    water, built, wood, roads, waterlines, rails = [], [], [], [], [], []
    for e in rest:
        t = e.get("tags", {})
        if e["type"] == "node":
            continue
        closed = e["type"] == "relation" or (e.get("geometry") and len(e["geometry"]) > 3 and
                                             e["geometry"][0] == e["geometry"][-1])
        nat, land, leis = t.get("natural"), t.get("landuse"), t.get("leisure")
        if closed and (nat == "water" or t.get("waterway") == "riverbank" or land in ("basin", "reservoir") or leis == "marina"):
            water.append(rings_of(e, frame))
        elif closed and land in ("residential", "industrial", "commercial", "retail", "construction", "railway", "farmyard"):
            built.append(rings_of(e, frame))
        elif closed and (land == "forest" or nat in ("wood", "scrub")):
            wood.append(rings_of(e, frame))
        hw = t.get("highway")
        if hw in WIDTH and e["type"] == "way" and t.get("tunnel") != "yes":
            roads.append((frame.pts(e["geometry"]), WIDTH[hw]))
        ww = t.get("waterway")
        if ww in WATERWAY and e["type"] == "way" and t.get("tunnel") not in ("yes", "culvert") and ww != "river":
            waterlines.append((frame.pts(e["geometry"]), WATERWAY[ww]))
        if t.get("railway") == "rail" and e["type"] == "way":
            rails.append((frame.pts(e["geometry"]), 4.5))
    return water, built, wood, roads, waterlines, rails


class Raster:
    def __init__(self, half, px):
        self.half, self.px = half, px
        self.m = 2 * half / px

    def xy(self, p):
        """(east, north) → pixel (col, row), row 0 = north, in 1/16 px for cv2's shift=4."""
        col = (p[:, 0] + self.half) / self.m
        row = (self.half - p[:, 1]) / self.m
        return np.round(np.stack([col, row], 1) * 16 - 8).astype(np.int32)

    def blank(self):
        return np.zeros((self.px, self.px), np.uint8)

    def fill(self, mask, shapes, value=255):
        for outs, inns in shapes:
            if not outs:
                continue
            cs = [self.xy(r) for r in outs] + [self.xy(r) for r in inns]
            if len(cs) == 1:
                cv2.fillPoly(mask, cs, value, cv2.LINE_8, 4)
            else:
                tmp = self.blank()
                cv2.fillPoly(tmp, cs, 255, cv2.LINE_8, 4)
                mask[tmp > 0] = value

    def lines(self, mask, lines, value=255):
        for p, w in lines:
            if len(p) > 1:
                cv2.polylines(mask, [self.xy(p)], False, value, max(1, int(round(w / self.m))), cv2.LINE_8, 4)


def ground_map(spec, water, built, wood, roads, waterlines, rails, dims, builds=(), trees=()):
    """RGB: R water (coverage), G paved (0.5 built-up, 1 road), B wood and shade. Drawn at twice the size, averaged down.
    `builds` and `trees` (near map) leave their shade on the ground at their feet: the sky they hide from it."""
    half, px = spec["half"], spec["px"]
    ras = Raster(half, px * 2)
    W, G, B = ras.blank(), ras.blank(), ras.blank()
    ras.fill(G, built, 128)
    ras.lines(G, roads, 255)
    ras.lines(G, rails, 190)
    ras.fill(B, wood, 255)
    if builds or trees:
        shade = ras.blank()
        for b in builds:
            if b["r"] < half * 1.4:
                cv2.fillPoly(shade, [ras.xy(b["p"])], 255, cv2.LINE_8, 4)
        shade = cv2.GaussianBlur(shade.astype(np.float32), (0, 0), 2.2 / ras.m)
        shade = np.clip(shade * 1.5, 0, 190).astype(np.uint8)
        crowns = ras.blank()
        for e, n, h in trees:
            if abs(e) < half and abs(n) < half:
                c = ras.xy(np.array([[e, n]]))[0]
                cv2.circle(crowns, c, int(min(6.0, h * 0.35) / ras.m * 16), 110, -1, cv2.LINE_8, 4)
        crowns = cv2.GaussianBlur(crowns, (0, 0), 1.5 / ras.m)
        B = np.maximum(B, np.maximum(shade, crowns))
    ras.fill(W, water, 255)
    ras.lines(W, waterlines, 255)
    # Bridges cross over water, so water stays under them (the deck is geometry). Roads on land only.
    G[W > 0] = 0
    B[W > 0] = 0
    # The model's own river: inside the site, west of the dyke, the model's water rule holds (its land covers its part).
    dyke = dims["site.dyke_x"]["value"]
    yy, xx = np.mgrid[0:ras.px, 0:ras.px]
    east = (xx + 0.5) * ras.m - half
    north = half - (yy + 0.5) * ras.m
    own = (np.hypot(east, north) < SITE_R) & (east < dyke - 1.0)
    W[own] = 255
    G[own] = 0
    B[own] = 0
    out = [cv2.resize(c, (px, px), interpolation=cv2.INTER_AREA) for c in (W, G, B)]
    # Five levels a channel (0, 64, 128, 192, 255): the edges stay soft under filtering and the files halve.
    out = [np.minimum(255, (c.astype(np.uint16) + 32) // 64 * 64).astype(np.uint8) for c in out]
    return np.stack(out, 2), out[0]


# -------------------------------------------------------------------------------------------------------------- trees

def trees_from(dsm, dtm, half, m, rmin, rmax, size, min_h, exclude, keep_share, salt):
    """Tree tops: local maxima of what stands over the ground and isn't a building, water or the model's own site."""
    h = dsm - fill_nearest(dtm)
    h[np.isnan(h)] = 0
    h[(h > 30) | (h < min_h)] = 0
    h[exclude > 0] = 0
    mask = ndimage.binary_opening(h > 0, structure=np.ones((2, 2)))
    h *= mask
    peak = (h > 0) & (h == ndimage.maximum_filter(h, size=size))
    rows, cols = np.nonzero(peak)
    east = (cols + 0.5) * m - half[0]
    north = half[1] - (rows + 0.5) * m
    r = np.hypot(east, north)
    sel = (r >= rmin) & (r < rmax)
    east, north, hh = east[sel], north[sel], h[rows[sel], cols[sel]]
    keep = np.array([hash01(i, salt) for i in range(len(east))]) < keep_share
    return list(zip(east[keep], north[keep], hh[keep]))


def exclusion(shape, m, west, north_edge, builds, water_shapes, waterlines, mills):
    """Pixels no tree may come from."""
    img = np.zeros(shape, np.uint8)

    def xy(p):
        col = (p[:, 0] - west) / m
        row = (north_edge - p[:, 1]) / m
        return np.round(np.stack([col, row], 1) * 16 - 8).astype(np.int32)

    for b in builds:
        cv2.fillPoly(img, [xy(b["p"])], 255, cv2.LINE_8, 4)
    img = cv2.dilate(img, np.ones((5, 5) if m <= 1 else (3, 3), np.uint8))
    for outs, inns in water_shapes:
        if outs:
            tmp = np.zeros(shape, np.uint8)
            cv2.fillPoly(tmp, [xy(r) for r in outs] + [xy(r) for r in inns], 255, cv2.LINE_8, 4)
            img[tmp > 0] = 255
    for mill in mills:
        c = xy(np.array([[mill["e"], mill["n"]]]))[0]
        cv2.circle(img, c, int(22 / m * 16), 255, -1, cv2.LINE_8, 4)
    c = xy(np.array([[0.0, 0.0]]))[0]
    cv2.circle(img, c, int(75 / m * 16), 255, -1, cv2.LINE_8, 4)
    return img


# -------------------------------------------------------------------------------------------- mills, landmarks, bridges

# Kind, sail span (m), stage height (m, 0 = no stage), body paint, sail paint. Types from OSM and Dutch Wikipedia, looks
# from their lead photographs (7 Dec 2026) for the Poelenburg, De Zoeker, Het Jonge Schaap, De Bonte Hen, De Ooijevaar,
# De Os, De Windhond, De Hadel (and Het Klaverblad's, named in its OSM tags); spans, stage heights and every other mill's
# look are estimates by type. A name not listed is a small polder mill.
MILLS = {
    "De Gekroonde Poelenburg": ("paltrok", 20.0, 0.0, "green", "pale"),
    "De Zoeker": ("smock", 22.0, 6.0, "thatch-dark", "ochre"),
    "Het Jonge Schaap": ("smock", 20.0, 6.0, "thatch-dark", "dark"),
    "De Bonte Hen": ("smock", 21.0, 6.0, "thatch-dark", "dark"),
    "De Ooijevaar": ("smock", 21.0, 6.0, "thatch", "green"),
    "De Os": ("stump", 22.0, 4.5, "thatch", "dark"),
    "De Windhond": ("toy", 7.0, 4.6, "green", "dark"),
    "De Hadel": ("wip", 9.0, 0.0, "green", "red"),
    "Het Klaverblad": ("wip", 12.0, 0.0, "green", "dark"),
    "De Huisman": ("smock", 11.0, 4.5, "thatch-dark", "dark"),
    "De Bleeke Dood": ("smock", 18.0, 5.0, "green", "dark"),
    "Het Pink": ("smock", 21.0, 6.0, "thatch", "dark"),
    "De Schoolmeester": ("smock", 22.0, 7.0, "thatch-dark", "dark"),
    "De Jonge Dirk": ("smock", 18.0, 5.0, "thatch", "dark"),
    "Het Prinsenhof": ("smock", 22.0, 7.0, "thatch", "dark"),
    "De Koker": ("smock", 21.0, 7.0, "thatch-dark", "dark"),
    "De Held Jozua": ("paltrok", 20.0, 0.0, "green", "pale"),
}


def point_of(e, frame):
    if e["type"] == "node":
        return frame.pts([e])[0], 0.0
    outs, _ = rings_of(e, frame)
    if not outs:
        return None, 0.0
    p = clean(outs[0])
    return p.mean(0), math.sqrt(abs(area_of(p)) / math.pi) if len(p) >= 3 else 0.0


def build_mills(rest, frame):
    mills = []
    for e in rest:
        t = e.get("tags", {})
        if t.get("man_made") != "windmill" and t.get("historic") != "windmill":
            continue
        name = t.get("name", "")
        if name == "De Kat":
            continue
        p, _ = point_of(e, frame)
        if p is None or np.hypot(*p) > FAR_R + 1500 or np.hypot(*p) < 25:
            continue
        kind, span, stage, body, sail = MILLS.get(name, ("wip", 7.0, 0.0, "green", "red"))
        mills.append({"name": name or None, "e": round(float(p[0]), 1), "n": round(float(p[1]), 1), "kind": kind,
                      "span": span, "stage": stage, "body": body, "sail": sail})
    mills.sort(key=lambda m: math.hypot(m["e"], m["n"]))
    return mills


LANDMARK = {"chimney": 32.0, "silo": 16.0, "storage_tank": 11.0, "water_tower": 35.0, "tower": 24.0, "mast": 38.0}


def build_landmarks(rest, frame):
    out = []
    for e in rest:
        t = e.get("tags", {})
        kind = t.get("man_made")
        if t.get("power") == "tower":
            kind = "pylon"
        if kind not in LANDMARK and kind != "pylon":
            continue
        p, rad = point_of(e, frame)
        if p is None:
            continue
        r = float(np.hypot(*p))
        if r > FAR_R + 1500 or r < 80:
            continue
        try:
            h = float(str(t.get("height", "")).split()[0].replace(",", "."))
        except (ValueError, IndexError):
            h = LANDMARK.get(kind, 30.0)
        if kind in ("silo", "storage_tank") and r > 2500 and rad < 4:
            continue
        default_r = {"chimney": 1.6, "silo": 3.0, "storage_tank": 7.0, "water_tower": 5.0, "tower": 2.5, "mast": 0.5, "pylon": 3.0}
        out.append({"e": round(float(p[0]), 1), "n": round(float(p[1]), 1), "kind": kind, "h": round(min(h, 120.0), 1),
                    "r": round(float(rad if rad > 0.8 else default_r[kind]), 1)})
    return out


def build_bridges(rest, frame):
    """Road and rail bridges, near enough to read."""
    out = []
    for e in rest:
        t = e.get("tags", {})
        if e["type"] != "way" or t.get("bridge") in (None, "no") or not (t.get("highway") or t.get("railway")):
            continue
        p = frame.pts(e["geometry"])
        r = float(np.hypot(*p.mean(0)))
        if r > 3500:
            continue
        length = float(np.hypot(*np.diff(p, axis=0).T).sum())
        if length < 12:
            continue
        hw = t.get("highway", "rail")
        width = WIDTH.get(hw, 3.2 if hw in ("cycleway", "footway", "path") else 6.0)
        out.append({"name": t.get("name"), "w": width, "len": round(length, 1),
                    "pts": [[round(float(a), 1), round(float(b), 1)] for a, b in p]})
    out.sort(key=lambda b: -b["len"])
    return out[:220]


# ---------------------------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--dims", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.dims) as fh:
        dims = json.load(fh)["dims"]
    frame = Frame(dims["site.origin_rd"]["value"])
    rest = load_elements([os.path.join(a.raw, "rest.json")])
    tiles = sorted(glob.glob(os.path.join(a.raw, "buildings-*.json")))
    bag = load_bag(sorted(glob.glob(os.path.join(a.raw, "bag-[0-9]*.json"))))
    if len(tiles) == 12:
        builds, source = load_elements(tiles), "OpenStreetMap"
    else:
        builds, source = load_bag_outlines(sorted(glob.glob(os.path.join(a.raw, "baggeom-*.json"))), frame), "3D BAG"
        print(f"NOTE: {len(tiles)} of 12 OSM building tiles; building outlines come from 3D BAG for this build")
    print(f"read: {len(rest)} features, {len(builds)} building outlines ({source}), {len(bag)} 3D BAG height records")

    # The projection, checked against the survey: OSM's De Kat should sit on the model's origin.
    own = [e for e in builds + rest if e.get("tags", {}).get("name") == "De Kat" and e["type"] == "way"]
    if own:
        p, _ = point_of(own[0], frame)
        print(f"check: OSM's De Kat footprint centre is {np.hypot(*p):.1f} m from the model's origin ({p[0]:+.1f} E, {p[1]:+.1f} N)")

    mills = build_mills(rest, frame)
    raw = build_buildings(builds, frame, bag)
    rects, polys, church = pack_buildings(raw, mills)
    matched = sum(b["matched"] for b in raw)
    near_n = sum(b["r"] <= NEAR_R for b in raw)
    print(f"buildings: {len(raw)} kept ({near_n} within {NEAR_R:.0f} m), {matched} with 3D BAG heights; "
          f"{len(rects)} rectangles, {len(polys)} outlines, {sum(b['terrace'] for b in raw)} terraced")

    landmarks = build_landmarks(rest, frame) + church
    water, built, wood, roads, waterlines, rails = classes(rest, frame)

    # Trees. The near square (1 m) is 3.2 km centred on RD (116312, 498741); the wide one (2 m) is 12 km.
    trees = []
    ox, oy = dims["site.origin_rd"]["value"]
    for stem, tiles, tile_px, x0, y0, m, rmin, rmax, size, min_h, share in (
            ("ahn1m", 2, 1600, 114712.0, 497141.0, 1.0, 0.0, 1100.0, 6, 3.5, 1.0),
            ("ahn2m", 4, 1500, 110312.0, 492741.0, 2.0, 1100.0, 4200.0, 5, 4.5, 0.55)):
        dsm = mosaic(a.raw, stem, "dsm", tiles, tile_px)
        dtm = mosaic(a.raw, stem, "dtm", tiles, tile_px)
        west, north_edge = x0 - ox, y0 - oy + tiles * tile_px * m
        ex = exclusion(dsm.shape, m, west, north_edge, raw, water, waterlines, mills)
        got = trees_from(dsm, dtm, (-west, north_edge), m, rmin, rmax, size, min_h, ex, share, 7)
        print(f"trees ({stem}): {len(got)}")
        trees += got

    os.makedirs(a.out, exist_ok=True)
    for key, spec in GROUND.items():
        near = key == "near"
        rgb, _ = ground_map(spec, water, built, wood, roads, waterlines, rails, dims, raw if near else (), trees if near else ())
        cv2.imwrite(os.path.join(a.out, f"ground-{key}.png"), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 9])
    bridges = build_bridges(rest, frame)

    # city.bin: rectangles (11 bytes), outlines, trees (6 bytes)
    buf = bytearray()
    sections = {}
    rects.sort(key=lambda r: r[0] * r[0] + r[1] * r[1])
    sections["rects"] = {"offset": len(buf), "count": len(rects)}
    # Columns, not records: the same field's values sit together, so the file compresses far better.
    arr = np.array(rects, np.int32)
    buf += arr[:, 0].astype("<i2").tobytes() + arr[:, 1].astype("<i2").tobytes()
    for col in range(2, 8):
        buf += arr[:, col].astype(np.uint8).tobytes()
    while len(buf) % 4:
        buf += b"\0"
    sections["polys"] = {"offset": len(buf), "count": len(polys)}
    for st, h, pts in polys:
        buf += struct.pack("<HBB", len(pts), st, h)
        for x, y in pts:
            buf += struct.pack("<hh", x, y)
    while len(buf) % 4:
        buf += b"\0"
    sections["trees"] = {"offset": len(buf), "count": len(trees)}
    t = np.array(trees, np.float64)
    order = np.argsort(np.hypot(t[:, 0], t[:, 1]))
    t = t[order]
    buf += np.round(t[:, 0] / 0.25).astype("<i2").tobytes() + np.round(t[:, 1] / 0.25).astype("<i2").tobytes()
    buf += np.clip(np.round(t[:, 2] / 0.2), 0, 255).astype(np.uint8).tobytes()

    with open(os.path.join(a.out, "city.bin"), "wb") as fh:
        fh.write(buf)
    head = {
        "version": 1,
        "origin_rd": dims["site.origin_rd"]["value"],
        "credit": ["© OpenStreetMap contributors (ODbL)", "© 3DBAG by tudelft3d and 3DGI (CC BY 4.0, simplified here)", "AHN (PDOK, CC0)"],
        "ground": {k: {"url": f"city/ground-{k}.png", "half": v["half"]} for k, v in GROUND.items()},
        "bin": {"url": "city/city.bin", "bytes": len(buf), "sections": sections},
        "mills": mills,
        "landmarks": landmarks,
        "bridges": bridges,
    }
    with open(os.path.join(a.out, "city.json"), "w") as fh:
        json.dump(head, fh, ensure_ascii=False, separators=(",", ":"))

    total = 0
    for f in ("city.json", "city.bin", "ground-near.png", "ground-far.png"):
        data = open(os.path.join(a.out, f), "rb").read()
        gz = len(gzip.compress(data, 9))
        sent = min(gz, len(data))
        total += sent
        print(f"{f}: {len(data) / 1e3:.0f} kB, gzipped {gz / 1e3:.0f} kB")
    print(f"total as sent: {total / 1e6:.2f} MB")
    print(f"mills: {len(mills)}; landmarks: {len(landmarks)}; bridges: {len(bridges)}")


if __name__ == "__main__":
    main()
