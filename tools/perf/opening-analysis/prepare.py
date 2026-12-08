"""Reconstruct the frozen Vite sources, then apply only the performance markers."""
from pathlib import Path
import os
import subprocess
import sys
base, out, scratch = (Path(x).resolve() for x in sys.argv[1:4])
revision, markers = sys.argv[4:]
lane = Path.cwd()
src = scratch/"source"
src.mkdir()
paths = ["app/src", "app/tools", "app/index.html", "app/lab.html", "app/package.json", "app/tsconfig.json",
         "app/vite.config.ts", "spec", "blender/dimensions.json", "blender/bake/areas.json"]
def run(*args, **opts):
    subprocess.run(args, check=True, **opts)
tar = scratch/"source.tar"
run("git","archive","--format=tar","--output",tar,revision,*paths)
run("/usr/bin/tar","-xf",tar,"-C",src)
run("/bin/cp","-cR",lane/"app/node_modules",src/"app/node_modules")
os.environ["WINDMILL_SHIP_ROOT"] = str(base/"ship")
run("node",lane/"tools/perf/opening-analysis/bundle.mjs",src/"app",base/"public-1024",out)
patch = subprocess.check_output(["git","diff",markers+"^",markers,"--","app/src/opening/scene.mjs"])
if b'performance.mark("opening:glb")' not in patch:
    raise ValueError("Expected the isolated timing marker patch")
run("/usr/bin/patch","-p1","--batch",input=patch,cwd=src)
instrumented = out/"instrumented"
run("node","node_modules/vite/bin/vite.js","build","--outDir",instrumented,cwd=src/"app")
run("node",lane/"app/tools/install-openings.mjs",instrumented,base/"packets-1024")
