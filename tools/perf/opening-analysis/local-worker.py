"""Check the candidate through the real loopback Worker with Wrangler's local asset binding."""
import json, os, shutil, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import urlopen
dist, scratch = map(lambda s: Path(s).resolve(),sys.argv[1:])
lane=Path.cwd()
work=scratch/"worker";work.mkdir()
subprocess.run(["/bin/cp","-cR",dist,work/"dist"],check=True)
for file in ["_headers","robots.txt"]:
    shutil.copyfile(lane/"site"/file,work/"dist"/file)
shutil.copyfile(lane/"site/worker.js",work/"worker.js")
config=json.loads((lane/"site/wrangler.jsonc").read_text())
for field in ["account_id","routes"]:config.pop(field,None)
(work/"wrangler.json").write_text(json.dumps(config))
with socket.socket() as sock:
    sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
executable=shutil.which("wrangler")
if executable:
    cli=[executable]
else:
    candidates=list((Path.home()/".npm/_npx").glob("*/node_modules/wrangler/bin/wrangler.js"))
    if not candidates:raise FileNotFoundError("Wrangler was not present locally")
    cli=["node",str(max(candidates,key=lambda p:p.stat().st_mtime))]
env={**os.environ,"WRANGLER_SEND_METRICS":"false","CI":"1"}
url=f"http://127.0.0.1:{port}"
with (scratch/"wrangler.log").open("w") as log:
    proc=subprocess.Popen([*cli,"dev","--local","--ip","127.0.0.1","--port",str(port),"--inspector-port","0","--config",str(work/"wrangler.json")],cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for n in range(120):
            if proc.poll() is not None:raise RuntimeError("Wrangler exited before readiness")
            try:
                with urlopen(url+"/robots.txt",timeout=1) as r:
                    if r.status==200:break
            except OSError:pass
            time.sleep(.25)
        else:raise RuntimeError("Wrangler did not become ready")
        subprocess.run(["node",lane/"site/check.mjs",url,work/"dist"],check=True)
    finally:
        import signal
        try:os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()
