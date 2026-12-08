"""Director-run, local-only R12 proofs. Each invocation detaches one receipt-bearing Forge chain."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'review/r12-mat'
FORGE = ROOT/'../../../pipelines/lyric-video/tools/gpu.py'
ROUND = '9485e5519e68ac912ad74383d2127c586b540e5a4cc4b511c474964809f8e2fe'
FLAT = 'ef6de825eff9af7ff66f8ae27f7da4e21c4b01a1a2235ce386e4aac6ded61d4f'
ROLL_DIR = ROOT/'local/roll-9485e551'
WET_DIR = ROOT/'local/wet-stage-v3'
WET_V4 = ROOT/'local/wet-stage-v4'
CASES = {'roll':'rolled-9485e551', 'wet':'wet-v3-checks', 'wet-gate':'perf-wet-v3-checks',
         'wet-v4':'wet-v4-checks', 'wet-v4-gate':'perf-wet-v4-checks'}
MODEL_PUBLIC = ROOT.parent/'model/app/public'
APP = ROOT/'app'
SCRIPT = Path(__file__).resolve()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data,indent=2)+'\n')


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def run(*args, cwd=ROOT, **kw):
    return subprocess.run(args,cwd=cwd,check=True,**kw)


def clone(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    run('cp','-cR' if source.is_dir() else '-c',source,target)


def source_tree(folder, sha1):
    snap=folder/'src'
    snap.mkdir(exist_ok=True,parents=True)
    # Git supplies the immutable sources, excluding every generated model or texture.
    paths=['app/src','app/tools','app/vite.config.ts','app/index.html','app/lab.html','app/package.json',
           'app/tsconfig.json','spec','assets/materials/catalog.json','blender/dimensions.json','blender/bake/areas.json']
    with subprocess.Popen(['git','archive',sha1,*paths],stdout=subprocess.PIPE,cwd=ROOT) as arch:
        run('tar','xf','-','-C',snap,stdin=arch.stdout)
        arch.stdout.close()
        if arch.wait():raise RuntimeError('Source archive failed')
    deps=snap/'app/node_modules'
    if not deps.exists():deps.symlink_to((APP/'node_modules').resolve(),target_is_directory=True)
    return snap


def register(public, family):
    # Vite ships URLs from this index, including shared normal maps and preview variants.
    js = """
      import {readFileSync,writeFileSync} from 'node:fs';
      import {join} from 'node:path';
      import {registerPlinth} from './app/tools/register-plinth.mjs';
      import {registerWetStage} from './app/tools/register-wet-stage.mjs';
      const [pub,family]=process.argv.slice(1);
      const libPath=join(pub,'textures/library.json'),shipPath=join(pub,'textures/ship.json');
      const lib=JSON.parse(readFileSync(libPath)), ship=JSON.parse(readFileSync(shipPath));
      const old=new Set();
      if(family==='wet') for(const [f,v] of [['exterior-projected','stage-deck'],['ext-stage-deck','chevron-wet']]){
        for(const m of Object.values(lib.materials[f].variants[v].maps))for(const path of Object.values(m))old.add(path);
      }
      const extra=family==='wet'?registerWetStage(pub,lib):registerPlinth(pub,lib);
      if(extra.length!==5) throw Error(family+' expected 5 distinct KTX2s: '+extra);
      const used=new Set(Object.values(lib.materials).flatMap(m=>Object.values(m.variants).flatMap(v=>Object.values(v.maps).flatMap(Object.values))));
      ship.files=[...new Set([...ship.files.filter(f=>!old.has(f)||used.has(f)),...extra])].sort();
      writeFileSync(libPath,JSON.stringify(lib)+'\\n'); writeFileSync(shipPath,JSON.stringify(ship)+'\\n');
    """
    run('node','--input-type=module','-e',js,public,family)


def vite(app, dest):
    run(app/'node_modules/.bin/tsc','--noEmit',cwd=app)
    run(app/'node_modules/.bin/vite','build','--configLoader','runner','--outDir',dest,cwd=app)


def roll_build(out):
    app=source_tree(ROLL_DIR,'d59cb3f')/'app'
    public=app/'public'
    public.mkdir(exist_ok=True)
    # Preserve the complete canonical material catalog for the loader owner.
    for folder in MODEL_PUBLIC.glob('textures*'):
        if folder.is_dir():clone(folder,public)
    for f in ['mill-grey.glb','mill-grey.glb.pack.json','index.json','mill-grey.tracks.json','mill-grey.gate.json','mill-grey.visible.json']:
        clone(MODEL_PUBLIC/'models'/f,public/'models'/f)
    model=public/'models/mill-grey.glb'
    stamp=read(model.with_suffix('.glb.pack.json'))
    assert sha(model)==stamp['packed']==read(public/'models/mill-grey.tracks.json')['sha256']==ROUND
    assert stamp['source']=='5b06a8c021c37031a5173afe98c3cf0fb43d93c3d68096d13796ad21975d51ff'
    flat=ROOT/'local/ring-b-cap-teal'
    assert sha(flat/'models/mill-grey.glb')==FLAT
    for f in ['env','basis']:clone(flat/f,public)
    manifest=OUT/'roof-v6/loader-thatch-maps.json'
    roof=read(manifest)['phone']
    atlas=roof[0]['path']
    clone(flat/atlas,public/atlas)
    assert all(sha(public/file['path'])==file['sha256'] for file in roof)
    for f,m in read(OUT/'cap-teal-checks/files.json').items():
        if f.startswith('app/public/'):assert sha(public/f.removeprefix('app/public/'))==m['sha256'],f
    for f,m in read(OUT/'plinth-v1-checks/files.json')['files'].items():
        clone(ROOT/f,public/f.removeprefix('app/public/'))
        assert sha(public/f.removeprefix('app/public/'))==m['sha256'],f
    libfile=public/'textures/library.json'
    lib=read(libfile)
    assert lib['materials']['ext-mill-paint']['variants']['cap-blue']['color']=='#0d3854'
    lib['reedPhoto']=atlas
    lib['sizes'][atlas]=(public/atlas).stat().st_size
    lib['widths'][atlas]=512
    write(libfile,lib)
    shipfile=public/'textures/ship.json'
    # Common live sky for geometry review. The rounded pack has no matched bake in this proof.
    files=[f for f in read(shipfile)['files'] if f.startswith(('textures/','textures-'))]
    write(shipfile,{'files':sorted(set([*files,atlas]))})
    register(public,'plinth')
    for f,n in read(libfile)['sizes'].items():assert (public/f).stat().st_size==n,f
    write(public/'bake/index.json',{'schema':'windmill-bake-index-v1','areas':{}})
    write(public/'models/bake/index.json',{'areas':[]})
    write(out/'material-release.json',{'material_root':str(public),'model':ROUND,'source':stamp['source'],
          'library':sha(libfile),'material_ship':sha(shipfile),'reed':sha(public/atlas),'runtime':'d59cb3f'})
    # Bake discovery indexes travel only in the live-sky proof dist.
    canonical_ship=shipfile.read_bytes()
    files=read(shipfile)['files']
    write(shipfile,{'files':[*files,'bake/index.json','models/bake/index.json']})
    try:vite(app,ROLL_DIR/'rounded')
    finally:shipfile.write_bytes(canonical_ship)
    clone(ROLL_DIR/'rounded',ROLL_DIR/'flat')
    for n in ['mill-grey.glb','mill-grey.tracks.json','mill-grey.gate.json','mill-grey.visible.json']:
        clone(flat/'models'/n,ROLL_DIR/'flat/models'/n)
    run('node','app/tools/check-eave-roll.mjs',model,ROLL_DIR/'flat/models/mill-grey.glb',out/'mapping.json')


def wet_build(out):
    app=source_tree(WET_DIR,'4b24a1b')/'app'
    patch=out/'engine.patch'
    assert sha(patch)=='cadeb056da9ccda9518037e608a0f328ade8eef0826b33adc2d5b3e7445c2e61'
    run('patch','--batch','-p1','-i',patch,cwd=app.parent)
    public=app/'public'
    clone(Path('/tmp/r12-wm-dist-48a6'),public)
    pins={'models/mill-grey.glb':FLAT,
          'models/bake/whole-mill.static.glb':'7ad015993d3bdcb961e94b708aa688678a85cdb1c624c87b1f7dca58851ba8e8',
          'bake/whole-mill/lightmap_1k.ktx2':'7603db702dbf8a192819134666e8feba4e5985cdac848f49960e369ded575e5a',
          'bake/whole-mill/manifest.json':'b7cff8930c2c68d63fb6b35204532bb2136d49f618c1acb45e5f0cd871209374'}
    rel='bake/whole-mill/manifest.json'
    (public/rel).write_bytes(subprocess.check_output(['git','show','084c6b1:app/public/'+rel],cwd=ROOT))
    for f,h in pins.items():assert sha(public/f)==h,f
    # Inject the same opt-in rain hook used by the lane. Both dist directories
    # use the identical resulting bundle; only the material recipe differs.
    shader=app/'src/render/library.ts'
    s=shader.read_text()
    pairs=[('export interface LibVariant {','import {applyRainCoat, type RainCoat} from "./rain-coat.ts";\nexport interface LibVariant extends Partial<RainCoat> {'),
           ('    if (uv) this.defines','    if (v.clearcoat) this.defines = {...this.defines, USE_CLEARCOAT: ""};\n    if (uv) this.defines'),
           ('reflectedLight.indirectSpecular *= orm.r; }`);','reflectedLight.indirectSpecular *= orm.r; }`);\n      if (v.clearcoat) applyRainCoat(sh, v);')]
    for old,new in pairs:
        assert s.count(old)==1,old
        s=s.replace(old,new)
    shader.write_text(s)
    def v3_source(path):
        return subprocess.check_output(['git','show',f'e49514c:{path}'],cwd=ROOT)
    (app/'src/render/rain-coat.ts').write_bytes(v3_source('app/src/render/rain-coat.ts'))
    vite(app,WET_DIR/'dry')
    generator=WET_DIR/'build_wet_stage_v3.py'
    generator.write_bytes(v3_source('tools/materials/build_wet_stage.py'))
    run(sys.executable,generator,'--public-dir',public,env={**os.environ,'PYTHONPATH':str(ROOT/'tools/materials')})
    register(public,'wet')
    vite(app,WET_DIR/'wet')
    assert {p.name:sha(p) for p in (WET_DIR/'dry/assets').glob('*.js')}=={p.name:sha(p) for p in (WET_DIR/'wet/assets').glob('*.js')}
    write(out/'fit.json',{'assets':pins,'engine_patch':sha(patch),'variant':read(public/'textures/wet-stage/index.json')})


def wet_v4_build(out):
    previous=OUT/CASES['wet']
    if (previous/'DONE').read_text().strip() != '0':
        raise ValueError('Missing completed v3 control')
    fit=read(previous/'fit.json')
    # Preserve the engine, static model, lighting and original v3 comparison.
    # The only new renderer source is the 80 constant grain-coordinate offsets.
    snap=WET_V4/'src'
    clone(WET_DIR/'src',snap)
    app=snap/'app'
    public=app/'public'
    for name,h in fit['assets'].items():
        assert sha(public/name)==sha(WET_DIR/'wet'/name)==h,name
    clone(APP/'src/render/rain-coat.ts',app/'src/render/rain-coat.ts')
    run('node','app/tools/check-wet-planks.mjs',public/'models/mill-grey.glb',
        public/'models/bake/whole-mill.static.glb',out/'planks.json')
    run(sys.executable,'tools/materials/build_wet_stage.py','--public-dir',public,'--evidence-dir',out)
    variant=read(public/'textures/wet-stage/index.json')
    for k in ['color','clearcoat','clearcoatRoughness','clearcoatIor','roughness','orm_height_mm']:
        assert variant[k]==fit['variant'][k], k
    assert variant['profiles']['timber']['mean_linear_rgb']==fit['variant']['profiles']['timber']['mean_linear_rgb']
    register(public,'wet')
    vite(app,WET_V4/'wet')
    for name,h in fit['assets'].items():assert sha(WET_V4/'wet'/name)==h,name
    for role,entry in read(out/'bake-material.json')['phone_maps'].items():
        file=Path(entry['path']).relative_to(public)
        assert sha(WET_V4/'wet'/file)==entry['sha256'],role
    write(out/'fit.json',dict(assets=fit['assets'],variant=variant,control=str(previous/'wet'),
          registered_library=sha(WET_V4/'wet/textures/library.json')))


def proof(case, out):
    wet=case.startswith('wet')
    folder={'roll':ROLL_DIR, 'wet':WET_DIR, 'wet-v4':WET_V4}[case]
    a,b=('dry','wet') if wet else ('flat','rounded')
    before=OUT/CASES['wet']/'wet' if case=='wet-v4' else out/a
    cameras='2042-f93,2051-f195,2052-t25' if wet else '2052-t25,st-2046-thatch,st-2051-cap,2051-f195,2042-f93'
    for name in ((b,) if case=='wet-v4' else (a,b)):
        args=['--albedo-means'] if wet else ['--rolled-eave']
        if wet and name==b:args+=['--coat-control','--wet-grain','--sweep','libraryDebug=2,5']
        run('node','app/tools/proof.mjs',folder/name,out/name,'--phone-portrait','--only',cameras,
            '--query','sound=off' if wet else 'sound=off&bake=off',*args)
        rows=read(out/name/'proof.json')
        assert {r['id'] for r in rows}==set(cameras.split(',')) and len(rows)==len(cameras.split(','))
        for r in rows:
            assert r['glbSha256']==(FLAT if wet or name==a else ROUND),r['id']
            assert not r['errors'],r['errors']
            if wet:
                assert r['lit']=='whole-mill',r['id']
                if name==b:
                    loaded=[x for x in r['wetReceivers'] if x['grain'] and x['coat'] and all(x['maps'])]
                    assert loaded,r['id']
                    if case=='wet-v4':
                        assert all(x['baseSize']==[1024,512] for x in loaded),(r['id'],loaded)
            elif name==a:assert r['rolledReceivers']==0,r['id']
            elif r['id'] in ['2052-t25','st-2046-thatch','st-2051-cap']:
                assert r['rolledReceivers']>0,r['id']
    run(sys.executable,'tools/materials/portrait_pair.py',before,out/b,'--locked-light')
    if wet:run(sys.executable,'tools/materials/wet_stage_metrics.py',before,out/b)


def ticket(case, phase, out):
    if phase=='gate':
        folder={'wet-gate':WET_DIR/'wet','wet-v4-gate':WET_V4/'wet','roll':ROLL_DIR/'rounded'}[case]
        args=['--class','stills','--timing']
        cmd=['node','tools/perf/check.mjs',folder,'--browsers','webkit','--out',out/'perf']
    else:
        args=['--class','cpu' if phase=='build' else 'stills']
        cmd=[sys.executable,SCRIPT,case,phase]
    code=subprocess.call([sys.executable,FORGE,'run','--who','materials-2',*args,
                          '--label',f'windmill {case} R12 {phase}','--',*cmd],cwd=ROOT)
    (out/(phase+'.exit')).write_text(f'{code}\n')
    if code:raise subprocess.CalledProcessError(code,cmd)


def main():
    if len(sys.argv)<2 or sys.argv[1] not in CASES:
        sys.exit('Usage: python3 tools/materials/r12_surface_proof.py '+'|'.join(CASES))
    case=sys.argv[1]
    out=OUT/CASES[case]
    phase=sys.argv[2] if len(sys.argv)>2 else 'launch'
    if phase=='launch':
        out.mkdir(exist_ok=True,parents=True)
        # Exclusive creation prevents two directors racing this same receipt.
        with (out/'run.log').open('xb') as log:
            p=subprocess.Popen([sys.executable,SCRIPT,case,'chain'],cwd=ROOT,start_new_session=True,
                               stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        (out/'runner.pid').write_text(str(p.pid)+'\n')
        print(out/'DONE',flush=True)
    elif phase=='build':
        {'roll':roll_build,'wet':wet_build,'wet-v4':wet_v4_build}[case](out)
    elif phase=='proof':
        proof(case,out)
    elif phase=='chain':
        rc=1
        try:
            if not case.endswith('-gate'):
                for step in ['build','proof']:ticket(case,step,out)
            if case=='roll' or case.endswith('-gate'):ticket(case,'gate',out)
            rc=0
        except subprocess.CalledProcessError as e:
            rc=e.returncode or 1
            raise
        finally:
            (out/'DONE.tmp').write_text(f'{rc}\n')
            os.replace(out/'DONE.tmp',out/'DONE')
    else:raise ValueError(phase)


if __name__=='__main__':main()
