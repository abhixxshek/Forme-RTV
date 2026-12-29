"""Check official pretrained generator structure against the local recurrent architecture."""
import sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.rtv/packages'),str(root/'RTV-main')]
import torch
from model.pix2pixHD.networks import RNNGenerator,get_norm_layer
with torch.device('meta'):
    net=RNNGenerator(6,4,64,4,9,get_norm_layer('instance'))
for file in (root/'training-data/pretrained').glob('*/latest_net_G.pth'):
    params=torch.load(file,map_location='meta',weights_only=True)
    net.load_state_dict(params,strict=True)
    result=dict(model=file.parent.name,parameter_count=sum(x.numel() for x in params.values()),strict_match=True)
    file.with_suffix('.json').write_text(json.dumps(result,indent=2))
    print(result)
