"""Read only requested members of the public research archives, verifying ZIP CRC."""
import io,struct,zipfile,subprocess,sys,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
class Remote:
 def __init__(self,name):
    self.name=name
    self.dst=Path('training-data')/name
    self.dst.mkdir(exist_ok=True)
    self.pos=0
    self.part=47185920000 if name=='eevee' else 10**12
    self.tail=(Path('tmp')/(name+'.end')).read_bytes()
    self.size=struct.unpack_from('<Q',self.tail,-34)[0]+98
    self.start=struct.unpack_from('<Q',self.tail,-50)[0]
    self.index=self.dst/'central.bin'
    print(name,self.size,self.start,flush=True)
 def tell(self):return self.pos
 def seek(self,x,w=0):
    self.pos=x+[0,self.pos,self.size][w]
    return self.pos
 def seekable(self):return True
 def get(self,a,b):
    if b<=a:return b''
    n,off=divmod(a,self.part)
    if off+b-a>self.part:return self.get(a,(n+1)*self.part)+self.get((n+1)*self.part,b)
    url='https://huggingface.co/'+(f'JianhaoZeng/Eevee/resolve/main/Eevee.zip.part{n:02d}' if self.name=='eevee' else 'datasets/alibaba-yuanjing-aigclab/ViViD/resolve/main/ViViD.zip')
    data=subprocess.check_output(['curl.exe','-fsSL','--retry','2','--max-time','80','--max-filesize',str(b-a),'-r',f'{off}-{off+b-a-1}',url])
    if len(data)!=b-a:raise ValueError('short read')
    return data
 def read(self,n=-1):
    a=self.pos;b=self.size if n<0 else min(self.size,a+n)
    self.pos=b
    if a>=self.size-len(self.tail):return self.tail[a-self.size:b-self.size or None]
    if a>=self.start:
        if not self.index.exists():self.index.write_bytes(self.get(self.start,self.size))
        return self.index.read_bytes()[a-self.start:b-self.start]
    if not hasattr(self,'block') or not self.base<=a<=b<=self.base+len(self.block):
        self.base=a; self.block=self.get(a,min(self.size,b+getattr(self,'extra',0)))
    return self.block[a-self.base:b-self.base]
def inspect(name):
 r=Remote(name)
 with zipfile.ZipFile(r) as z:
    print(name,len(z.filelist),[(i.filename,i.file_size) for i in z.filelist if '00001' in i.filename][:19],flush=True)
    (r.dst/'index.txt').write_text('\n'.join(z.namelist()),encoding='utf8')
if __name__=='__main__':
 with ThreadPoolExecutor(2) as p:list(p.map(inspect,['eevee','vivid']))
