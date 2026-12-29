from pathlib import Path
import os, io, tempfile, zipfile
from unittest.mock import patch
temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'tmp',ignore_cleanup_errors=True)
os.environ['SHOWROOM_DATA']=temp.name
import app
client=app.app.test_client()
def post(**kwargs):
    return client.post('/owner',data=dict(token=app.OWNER,**kwargs))
def items():
    return client.get('/api/'+app.PAIR+'/collection').json['items']
def pack(csv):
    f=io.BytesIO()
    with zipfile.ZipFile(f,'w') as archive:
        archive.writestr('looks.csv',csv)
        archive.write(app.SAMPLES/'jin_00_white_bg.jpg','photos/top.jpg')
    f.seek(0)
    return f,'demo.zip'
assert client.get('/owner').status_code==200
def photos():
    return [i for i in items() if i.get('category')]
n=len(photos())
assert post(dataset=pack('cloth_path,product_name,garment_type,style\nphotos/top.jpg,New top,upper_body,product')).status_code==303
assert items()[0]['name']=='New top' and items()[0]['source']=='flat-lay'
assert post(dataset=pack('file,name\nphotos/top.jpg,Top\nmissing.jpg,Missing')).status_code==200
assert len(photos())==n+1
assert post(image_url='https://127.0.0.1/private').status_code==200
assert len(photos())==n+1
with patch('import_looks.download',return_value=io.BytesIO((app.SAMPLES/'jin_01_white_bg.jpg').read_bytes())):
    assert post(image_url='https://example.com/photo.jpg',name='Pink').status_code==303
assert len(photos())==n+2
if (app.PUBLIC_DIR.parent/'best.pt').is_file():
    code='live_'+items()[0]['id']
    assert any(i['id']==code for i in items())
    assert client.post('/api/'+app.PAIR+'/select/'+code).status_code==204
assert items()[0]['name']=='Pink'
print('PASS mapped ZIP, atomic failure, private address rejection, link form')

