"""Reproduce a configured clip from the movie through independent world-space verification."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from decode import ROOT, TRACK, decode, write_json

HERE = Path(__file__).resolve().parent
STEPS = ("decode", "sift", "bridges", "map", "loop", "repair", "export")


def command(script, *args):
    subprocess.run([sys.executable, str(HERE/script), *map(str,args)], check=True)


def dense_flow(clip, cfg, first, last):
    folder = TRACK/clip/"dense-flow"
    if all((folder/f"{i}-{j}.npy").is_file() for f in range(first,last) for i,j in [(f,f+1),(f+1,f)]):
        return
    gpu = ROOT.parent/"pipelines/lyric-video/tools/gpu.py"
    subprocess.run(["python3",str(gpu),"run","--mac","--kind","stills","--est","2",
                    "--who","the tracking work","--label",f"windmill {clip} camera motion {first}-{last}","--",
                    sys.executable,str(HERE/"learned_flow.py"),clip,str(first),str(last),
                    str(Path(cfg["raft_weights"]).expanduser())],check=True)


def repair_turns(clip,cfg):
    from whip import repair
    mapped=cfg.get("map_stage","closure-global")
    previous=cfg.get("localized_stage","loop-support")
    command("relocalize.py",clip,cfg.get("bundle_stage",mapped),previous,"--min-support",
            cfg.get("min_support",22),"--database",cfg.get("map_database","closure.db"))
    if "whip" in cfg:
        first,last=cfg["raft_range"]
        dense_flow(clip,cfg,first,last)
        whip=json.loads((HERE/cfg["whip"]).read_text())
        repair(clip,previous,"loop-flow",whip)
        repair(clip,"loop-flow","loop-floor",dict(whip,targets=[963]))
        previous="loop-floor"
    for interval in cfg["turns"]:
        first,last=interval["first"],interval["last"]
        dense_flow(clip,cfg,first,last)
        stage=f"{cfg.get('turn_prefix','loop-turn')}-{first}"
        repair(clip,previous,stage,dict(interval,flow_size=[768,432],source_planes_960=[]))
        previous=stage
    return previous


def run(clip, start, end, destination):
    from solve import run as solve
    cfg=json.loads((HERE/f"{clip}.json").read_text())
    root=TRACK/clip
    root.mkdir(parents=True,exist_ok=True)
    steps=STEPS[STEPS.index(start):STEPS.index(end)+1]
    if not steps:
        raise ValueError("Last stage precedes first stage")
    if "decode" in steps:
        subprocess.run(["df","-h",str(TRACK)],check=True)
        decode(clip)
        subprocess.run(["df","-h",str(root)],check=True)
    manifest=json.loads((root/"frames.json").read_text())
    if len(manifest["frames"])!=cfg["expected_frames"]:
        raise ValueError("Movie exposure count differs from the clip configuration")
    if "sift" in steps:
        solve(clip,"extract",cfg["threads"],feature_width=cfg["feature_width"],max_features=cfg["max_features"])
        for mode in cfg["sequential_passes"]:
            solve(clip,"match",cfg["threads"],**mode)
    if "bridges" in steps:
        from bridges import augment
        from flow import add_flow
        from learned_tickets import tickets
        from revisit_sift import match
        pairs=json.loads((HERE/cfg["bridge_schedule"]).read_text())
        write_json(root/"bridge-pairs.json",pairs)
        for batch in cfg["learned_batches"]:
            tickets(clip,batch["pairs_per_ticket"],"mps",batch["start"],batch["stop"],batch["match_keypoints"])
        augment(clip,pair_limit=cfg.get("first_bridge_count"))
        add_flow(clip,"hybrid.db",cfg.get("flow_database","motion.db"),cfg["flow_spans"])
        if "revisits" in cfg:
            survey=json.loads((HERE/cfg["revisits"]).read_text())
            match(clip,"motion.db","revisited.db",survey["episodes"])
            augment(clip,"revisited.db","closure.db")
    if "map" in steps:
        solve(clip,"global",cfg["threads"],database=cfg.get("map_database","closure.db"),
              model_dir=cfg.get("map_stage","closure-global"))
    if "loop" in steps and "revisits" in cfg:
        command("inspect_alignment.py",clip,"closure-global")
        command("close_loop.py",clip,"closure-global",HERE/cfg["revisits"],"--cuts",*cfg["cuts"])
        command("adjust_loop.py",clip,"closure-global",cfg["bundle_stage"],"--threads",cfg["threads"])
    if "repair" in steps:
        final=repair_turns(clip,cfg)
        if "segments" in cfg:
            from segments import split
            command("inspect_alignment.py",clip,final)
            split(clip,final,cfg["export_stage"],[segment["first"] for segment in cfg["segments"][1:]])
    if "export" in steps:
        from export import export
        from verify import verify
        stage=cfg.get("export_stage",f"loop-turn-{cfg['turns'][-1]['first']}")
        candidate=destination or Path(tempfile.mkdtemp(dir=root,prefix="world-release-"))
        result=export(clip,stage,cfg["yaw_bin_deg"],cfg["pitch_bin_deg"],cfg["cell_m"],destination=candidate,
                      unreliable_ranges=cfg.get("unreliable_ranges",[]),segments=cfg.get("segments"),
                      alignment_notes=cfg.get("alignment_notes",[]),inspection_frames=cfg.get("inspection_frames",[]))
        if destination:
            checked=verify(clip,destination=candidate)
        else:
            from publish import publish
            checked=publish(clip,candidate)
        print(result["registered"],"registered",result["world_poses"],"aligned",checked,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip",choices=[c.stem for c in HERE.glob("[0-9][0-9][0-9][0-9].json")])
    p.add_argument("--from",dest="start",choices=STEPS,default=STEPS[0])
    p.add_argument("--through",choices=STEPS,default=STEPS[-1])
    p.add_argument("--destination",type=Path,help="Isolated export directory for a candidate")
    a=p.parse_args()
    if os.getpriority(os.PRIO_PROCESS,0)<10:
        os.setpriority(os.PRIO_PROCESS,0,10)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="3")
    run(a.clip,a.start,a.through,a.destination)
