"""Compact garment-conditioned recurrent RGBA network for VM and SSDP maps."""
import torch
from torch import nn
from torch.nn import functional as F

STATE=(1,48,48,36)
def block(inc,out,stride=1):
    return nn.Sequential(nn.Conv2d(inc,out,3,stride,1,bias=False),
                         nn.BatchNorm2d(out),nn.SiLU())

class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.reference=nn.Sequential(block(3,16,2),block(16,24,2),block(24,24))
        self.low=block(6,16,2)
        self.mid=block(16,32,2)
        self.deep=nn.Sequential(block(32,48,2),block(48,48))
        self.merge=block(48+24+24,64)
        self.context=nn.Sequential(block(64,80,2),block(80,80),block(80,64))
        self.cell=nn.Conv2d(64+48,96,3,1,1)
        self.up1=nn.Sequential(block(48+64+32,48),block(48,32))
        self.up2=block(32+16,32)
        self.out=nn.Sequential(nn.Conv2d(32,16,3,1,1),nn.PixelShuffle(2))

    def encode(self,product):
        features=self.reference(product)
        return torch.cat((features,features.mean((2,3),keepdim=True).expand_as(features)),1)

    def forward(self,x,cond,state):
        a=self.low(x)
        b=self.mid(a)
        f=self.merge(torch.cat((self.deep(b),cond),1))
        f=f+F.interpolate(self.context(f),scale_factor=2)
        candidate,gate=self.cell(torch.cat((f,state),1)).chunk(2,1)
        # A learned gate can discard stale texture at newly exposed surfaces.
        keep=torch.sigmoid(gate)
        h=torch.tanh(candidate)*(1-keep)+state*keep
        z=self.up1(torch.cat((F.interpolate(torch.cat((h,f),1),scale_factor=2),b),1))
        raw=self.out(self.up2(torch.cat((F.interpolate(z,scale_factor=2),a),1)))
        return torch.cat((raw[:,:3].tanh(),raw[:,3:]),1),h

class FrozenLook(nn.Module):
    """Reference encoding is performed once per look, outside the frame loop."""
    def __init__(self,student,photo):
        super().__init__()
        self.net=student.eval()
        self.register_buffer('cond',student.encode(photo).detach())

    def forward(self,x,h):
        raw,h=self.net(x,self.cond,h)
        return torch.cat((raw[:,:3],raw[:,3:].sigmoid()*2-1),1),h

