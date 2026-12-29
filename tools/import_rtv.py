"""Trusted local RTV-576 generator checkpoints only. Default operation is a compatibility check."""
import argparse,json,sys,subprocess,sqlite3,uuid,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.rtv/packages'),str(ROOT/'RTV-main'),str(ROOT/'showroom')]
import torch
from model.pix2pixHD.networks import RNNGenerator,get_norm_layer
from import_looks import prepare

def normalize(raw,rename):
    for k in ('state_dict','generator','netG','model'):
        if isinstance(raw,dict) and isinstance(raw.get(k),dict):
            raw=raw[k]
    if not isinstance(raw,dict):raise ValueError('Expected a generator state dictionary')
    result={}
    for name,tensor in raw.items():
        if not isinstance(tensor,torch.Tensor):raise ValueError('Select a generator-only checkpoint.')
        key=name
        for prefix in ('module.','_orig_mod.','generator.','netG.'):
            key=key.removeprefix(prefix)
        key=rename.get(name,rename.get(key,key))
        if key in result:raise ValueError('Duplicate target variable '+key)
        result[key]=tensor
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path)
    p.add_argument('--rename',type=Path,help='JSON mapping from source names to local variable names')
    p.add_argument('--publish',action='store_true')
    p.add_argument('--name')
    p.add_argument('--photo',type=Path)
    p.add_argument('--sleeve',choices=['long','short'])
    args=p.parse_args()
    if args.publish and not (args.name and args.photo and args.sleeve):p.error('Publishing requires --name --photo --sleeve')
    rename=json.loads(args.rename.read_text(encoding='utf-8-sig')) if args.rename else {}
    with torch.device('meta'):
        model=RNNGenerator(6,4,64,4,9,get_norm_layer('instance'))
    state=normalize(torch.load(args.weights,map_location='cpu' if args.publish else 'meta',weights_only=True),rename)
    expected=model.state_dict()
    if set(state)!=set(expected) or any(state[k].shape!=v.shape for k,v in expected.items()):
        raise ValueError('Incompatible RTV 576 generator. Missing %s, extra %s, different shapes %s'%(
            sorted(set(expected)-set(state))[:6],sorted(set(state)-set(expected))[:6],
            [k for k in expected.keys()&state.keys() if state[k].shape!=expected[k].shape][:6]))
    model.load_state_dict(state,strict=True,assign=True)
    print('Matched',len(state),'generator tensors. Confirm VM + SSDP inputs, channel order and recurrent state semantics.',flush=True)
    if not args.publish:return
    with args.photo.open('rb') as f:cover=prepare(f,args.name,'tops','flat-lay')[3]
    key='g_'+uuid.uuid4().hex[:16]
    folder=ROOT/'training-data/studio'/key
    dest=folder/'model'
    dest.mkdir(parents=True)
    weights=dest/'latest_net_G.pth'
    torch.save(state,weights)
    del model,state
    subprocess.run([sys.executable,'-u','RTV-main/benchmark_trt_recurrent.py','--checkpoint',str(weights),
                    '--level','3','--count','32','--skip-video'],cwd=ROOT,check=True)
    report=json.loads(weights.with_suffix('.result.json').read_text())
    plan=report['plan']
    if plan not in ('latest_net_G.l3.plan','latest_net_G.l5.plan') or not (dest/plan).is_file():raise RuntimeError('No validated engine')
    (folder/'published.json').write_text(json.dumps(dict(plan=plan,sleeve=args.sleeve)))
    data=Path(os.getenv('SHOWROOM_DATA',ROOT/'showroom/data'))
    path=data/(key+'.jpg')
    path.write_bytes(cover)
    with sqlite3.connect(data/'collection.sqlite') as db:
        db.execute('INSERT INTO garments VALUES (?,?,?)',(key,args.name,'/photos/'+path.name))
    print('Published',key,'Inspect',weights.with_suffix('.validation.jpg'))
if __name__=='__main__':main()

