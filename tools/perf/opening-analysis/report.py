"""Summarize measured bytes, dependency waves, phase clocks and one-factor appearance tests."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"app/tools/opening-proof"))
from appearance import lab, measures

base,out=map(Path,sys.argv[1:])
read=lambda f:json.loads(f.read_text())
data=read(out/"bytes.json")
rows={r["id"]:r for r in read(out/"edge/public-openings.json")["rows"]}
bundle=read(out/"tour-camera.json") if (out/"tour-camera.json").exists() else None
lines=["# Opening diagnosis on the frozen 1024² build","",
"3 Mbit/s, 60 ms RTT. Each route starts in a separate cold WebKit context. Times are seconds, sizes are decimal encoded bytes. The 3 December live JS header was Brotli, and the GLB header was gzip. This edge simulation assumes Brotli quality 5 on JS and CSS, identity on no-transform HTML and default gzip on Worker binary responses. See the post-deploy check for actual edge sizes.","",
"| Route | Previous gzip-only | Edge model | HTML/CSS | JS | Live + baked GLBs | Atlas | Probes | Material | HDR | Metadata | Gzip adjustment | Other | Total |",
"|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
detail=[]
results={}
for id,r in rows.items():
    original=data["routes"][id]
    c=original["components"]["6"]
    req=read(out/f"edge/{id}-breakdown.json")["requests"]
    packet=next(p for p in req if p["path"].endswith(".bin") and "/openings/" in p["path"])
    js=sum(p["bytesAtReveal"] for p in req if p["path"].endswith(".js"))
    text=sum(p["bytesAtReveal"] for p in req if p["path"]=="/" or p["path"].endswith(".css"))
    parts=[text,js,c["live"]+c["bake"],c["lightmap"],c["probeAtlas"],c["material"],c["hdr"],c["metadata"],c["gzipTogetherAdjustment"]]
    parts.append(sum(p["bytesAtReveal"] for p in req if p is not packet and p["path"]!="/" and not p["path"].endswith((".js",".css"))))
    assert sum(parts)==r["bytes"] and packet["wireBytes"]==original["packetGzip6"], (id,parts,r)
    lines.append("| "+" | ".join([id,f"{original['timing']['ms']/1000:.3f}",f"{r['ms']/1000:.3f}"]+[f"{x:,}" for x in parts+[r["bytes"]]])+" |")
    detail+=["",f"### {id}","", "| Request | Encoding | At reveal | Start ms | First chunk ms | Last chunk ms | Handshake |","|---|---|---:|---:|---:|---:|---|"]
    for p in sorted(req,key=lambda p:p["startMs"]):
        if p["startMs"]>r["ms"]:continue
        detail.append("| "+" | ".join([Path(p["path"]).name or "/",p["encoding"],f"{p['bytesAtReveal']:,}",str(round(p["startMs"])),str(round(p["firstByteMs"])) if p["firstByteMs"] is not None else "pending",
            str(round(p["endMs"])) if p["endMs"] is not None else "in flight","fresh" if p["freshConnection"] else "reused"])+" |")
    doc=next(p for p in req if p["path"]=="/")
    asset=next(p for p in req if p["path"].startswith("/assets/main-") and p["path"].endswith(".js"))
    camera=next(p for p in req if "/tour-camera-" in p["path"])
    rtts=lambda path:sum(1+int(p["freshConnection"]) for p in path)
    detail+=["",f"HTML → inline packet uses two serial requests ({rtts([doc,packet])} modeled RTTs including fresh sockets). HTML → bootstrap → parallel scene/core/camera uses three waves ({rtts([doc,asset,camera])} RTTs along the camera path). Both branches share bandwidth. All initial shaders and modules must be ready before drawing. The larger canonical main starts after the complete scene has drawn and may transfer during the overlay fade."]
    observed=read(out/f"phases/{id}-breakdown.json")
    fenced=read(out/f"fenced/{id}-breakdown.json")
    m=observed["marks"]; u=observed["uploads"]; f=fenced["uploads"]
    if not u or not f: raise ValueError("Expected opening upload calls: "+id)
    pending=observed["atPacket"]["bytes"]/375000
    upload=sum(e["submit"]-e["start"] for e in u)/1000
    fencedSubmit=sum(e["submit"]-e["start"] for e in f)/1000
    fenceWait=sum(e["end"]-e["submit"] for e in f)/1000
    phases={k:v/1000 for k,v in {
      "toPacket":m["packet"],"header":m["header"]-m["packet"],"viewAndNativeSlice":m["environment"]-m["header"],
      "hdrPmrem":m["probes"]-m["environment"],"probeSetup":m["glb"]-m["probes"],
      "glbParseMeshopt":m["geometry-ready"]-m["glb"],"rigMaterialsNativeMips":m["draw"]-m["geometry-ready"],
      "drawAndSubmit":m["submitted"]-m["draw"],"toPresented":observed["presented"]-m["submitted"]}.items()}
    results[id]={"phases":phases,"wireSecondsToPacket":pending,"roundTripsPacket":rtts([doc,packet]),"roundTripsJs":rtts([doc,asset,camera]),
        "instrumentedSeconds":observed["presented"]/1000,"uploadSubmitSeconds":upload,"uploads":len(u),"isolatedSubmit":fencedSubmit,
        "isolatedUploadWait":fenceWait,"isolatedCalls":len(f),"brPacketSec":(packet["wireBytes"]-original["packetBr11"])/375000,
        "offAxisOneMipSec":original["offAxisOneMipBytes"]/375000,"requiredSec":max(0,r["ms"]/1000-5)}
lines+=["","GLBs and native maps share one packet. Components show independently gzipped members. The signed gzip adjustment reconciles those sizes with the actual single response. Canonical requests in flight count only through the first presented frame.","","## Transfer, decode and submission","","Each phase row is an independent run of the frozen source with eight performance marks added. The packet files are identical. The table partitions wall time; CPU upload calls below are nested within these phases. Wire time ends at packet processing and covers all concurrent bodies. The residual to packet includes RTT, scheduling and any module execution or browser decompression extending past transfer.","",
"| Route | Wire time | Other to packet | Header + WebGL setup | HDR/PMREM + probes | GLB parse + meshopt | Rig/material/mips | First render | Overlay/present | Diagnostic total | Upload API in phases | Isolated upload incl. wait |",
"|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for id,d in results.items():
    p=d["phases"];v=[d["wireSecondsToPacket"],p["toPacket"]-d["wireSecondsToPacket"],p["header"]+p["viewAndNativeSlice"],p["hdrPmrem"]+p["probeSetup"],
         p["glbParseMeshopt"],p["rigMaterialsNativeMips"],p["drawAndSubmit"],p["toPresented"],d["instrumentedSeconds"],d["uploadSubmitSeconds"],d["isolatedSubmit"]+d["isolatedUploadWait"]]
    lines.append("| "+id+" | "+" | ".join(f"{n:.3f}" for n in v)+" |")
lines+=["","GPU submission uses measured WebGL buffer, texture and mip calls in the normal diagnostic run. In the separate synchronized run each call drains earlier work before its stopwatch and waits for GPU completion afterwards. The isolated number includes driver round trips and is an upper-bound proxy for serialized upload cost on this WebKit host. Its time cannot be added to normal reveal time. No hardware-only iPhone GPU time was measured.","",
"## Candidate savings","","At this link 375,000 encoded bytes take one second. Lossless packet Brotli and removing one mip on maps with no forward ray samples were measured offline; the latter still supplies every map/all directions and requires the appearance gate before use. The savings overlap if combined. Canonical JS fetched during the overlay is included in the ledger but shortening that fetch cannot shorten scene decode that already completed.","",
"| Route | Seconds over 5 | Lossless offline packet br11 vs Worker gzip | One coarser mip on zero-forward material maps | Post-draw to fully presented (upper bound) |",
"|---|---:|---:|---:|---:|"]
for id,d in results.items():
    lines.append(f"| {id} | {d['requiredSec']:.3f} | {d['brPacketSec']:.3f} | {d['offAxisOneMipSec']:.3f} | {d['phases']['toPresented']:.3f} |")
if bundle:
    lines+=["","## Camera chunk","",f"The frozen {bundle['originalName']} is {bundle['shipped']['raw']:,} raw, {bundle['shipped']['gzip']:,} gzip-9 or {bundle['shipped']['br5']:,} Brotli-5 bytes. Source-map build matches original code ignoring import hashes: {bundle['sameCodeIgnoringImportHashes']}. The isolated renderer import includes all exports needed by openPacket. See tour-camera.json for its independently measured compressed bytes.","",
    "| Original source | Generated bytes | Bytes on lines also in the isolated opening |","|---|---:|---:|"]
    for name,v in bundle["sources"][:20]:lines.append(f"| {name} | {v['raw']:,} | {v['alsoInOpening']:,} |")
lines+=["","## Appearance controls","","Each test turns off one shader input or group for both the frozen first and final frames. Scores use the same coordinates or mask as the original failure. A smaller gap identifies the contribution of the affected render path; lighting and textures can interact.","",
"| Route/region | Condition | Mean absolute ΔL* | ΔE00 p95 |","|---|---|---:|---:|"]
for row in read(out/"crop-locations.json"):
    id=row["track"]; name=row.get("region","worst block")
    d=out/"controls"/id
    if "block" in row:
        x,y,x1,y1=row["block"];sel=np.s_[y:y1,x:x1]
    else:
        mask=next((base/"colour-1024").glob("*/"+id+"/masks/*-mask-"+name+".png"))
        sel=np.asarray(Image.open(mask).convert("L"))>200
    for file in [d/"first-native.png",*sorted(d.glob("first-without-*.png"))]:
        a=lab(file)[sel]; b=lab(d/file.name.replace("first-","final-",1))[sel]
        m=measures(abs(a[...,0]-b[...,0]),deltaE_ciede2000(a,b))
        condition=file.stem.removeprefix("first-")
        lines.append(f"| {id} / {name} | {condition} | {m['meanAbsL']:.2f} | {m['de2000p95']:.2f} |")
lines+=["","## Request dependencies per failing route",*detail]
(out/"route-breakdown.md").write_text("\n".join(lines)+"\n")
(out/"phase-summary.json").write_text(json.dumps(results,indent=2)+"\n")
