#!/usr/bin/env python3
"""Downloads the open data build_city.py reads, into one folder (kept out of git: 27-windmill/local/osm/).

  fetch_city.py <folder>

A file that is already there is kept, so a second run only fetches what is missing. Each request is retried with a
growing wait, at most 7 times. The square is 12 km centred on the mill.
"""
import json, os, subprocess, sys, time

AGENT = "map-extract/1.0"  # a generic client name: nothing about who asks
OVERPASS = "https://overpass-api.de/api/interpreter"
BAG = ("https://data.3dbag.nl/api/BAG3D/wfs?service=WFS&version=2.0.0&request=GetFeature&typeNames=BAG3D:lod12"
       "&srsName=EPSG:28992&bbox=110312,492741,122312,504741,EPSG:28992&outputFormat=application/json&count=20000&sortBy=fid")
AHN = "https://service.pdok.nl/rws/ahn/wcs/v1_0?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&FORMAT=image/tiff"
LATS = (52.420, 52.456, 52.492, 52.528)
LONS = (4.728, 4.7725, 4.817, 4.8615, 4.906)
FEATURES = """[out:json][timeout:300][maxsize:900000000][bbox:52.420,4.728,52.528,4.906];
(
  way["natural"~"^(water|wood|scrub|wetland|tree_row|grassland|sand)$"];
  relation["natural"~"^(water|wood|scrub|wetland|grassland)$"];
  way["waterway"];
  relation["waterway"="riverbank"];
  way["landuse"];
  relation["landuse"];
  way["leisure"~"^(park|pitch|marina|garden)$"];
  nwr["man_made"~"^(windmill|chimney|tower|water_tower|silo|storage_tank|bridge|crane|works|pier|mast)$"];
  nwr["historic"="windmill"];
  way["bridge"]["highway"];
  way["bridge"]["railway"];
  way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|pedestrian)$"];
  way["railway"="rail"];
  node["power"="tower"];
);
out geom qt;"""


def get(out, name, url, query=None, min_bytes=1000):
    path = os.path.join(out, name)
    if os.path.exists(path) and os.path.getsize(path) >= min_bytes:
        return path
    wait = 20
    for attempt in range(1, 8):
        cmd = ["curl", "-sS", "--max-time", "600", "-A", AGENT, "-o", path + ".part", "-w", "%{http_code}"]
        if query:
            cmd += ["--data-urlencode", f"data={query}"]
        r = subprocess.run(cmd + [url], capture_output=True, text=True)
        size = os.path.getsize(path + ".part") if os.path.exists(path + ".part") else 0
        print(f"{name} try {attempt} http={r.stdout} bytes={size}", flush=True)
        if r.stdout == "200" and size >= min_bytes:
            os.replace(path + ".part", path)
            return path
        time.sleep(wait)
        wait = min(wait * 2, 240)
    sys.exit(f"{name}: no answer in 7 tries")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    get(out, "rest.json", OVERPASS, FEATURES)
    for i in range(3):
        for j in range(4):
            q = (f"[out:json][timeout:180][bbox:{LATS[i]},{LONS[j]},{LATS[i + 1]},{LONS[j + 1]}];"
                 '(way["building"];relation["building"];);out geom qt;')
            get(out, f"buildings-{i}-{j}.json", OVERPASS, q, 2000)
    for name, props in (("bag", "identificatie,b3_h_maaiveld,b3_h_nok,b3_h_50p,b3_h_70p,b3_h_min,b3_dak_type"),
                        ("baggeom", "identificatie,b3_pand_deel_id,geom")):
        for page in range(8):
            path = get(out, f"{name}-{page}.json", f"{BAG}&propertyName={props}&startIndex={page * 20000}")
            with open(path) as fh:
                if len(json.load(fh)["features"]) < 20000:
                    break
    for layer in ("dsm", "dtm"):
        for stem, n, side, x0, y0, scale in (("ahn2m", 4, 3000, 110312, 492741, 0.25), ("ahn1m", 2, 1600, 114712, 497141, 0.5)):
            for ix in range(n):
                for iy in range(n):
                    x, y = x0 + ix * side, y0 + iy * side
                    get(out, f"{stem}-{layer}-{ix}-{iy}.tif",
                        f"{AHN}&COVERAGEID={layer}_05m&SUBSET=x({x},{x + side})&SUBSET=y({y},{y + side})&SCALEFACTOR={scale}",
                        min_bytes=100_000)
    print("all there")


if __name__ == "__main__":
    main()
