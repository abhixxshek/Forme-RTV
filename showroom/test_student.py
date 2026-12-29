"""Exercise experimental QR pairing, product selection, and slot isolation."""
import tempfile,os,sqlite3
from pathlib import Path
tmp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'tmp',ignore_cleanup_errors=True)
os.environ.update(SHOWROOM_DATA=tmp.name,SHOWROOM_STUDENT='1')
import app
def check():
    client=app.app.test_client()
    mobile=dict(base_url='https://localhost',environ_overrides={'REMOTE_ADDR':'192.168.1.22'})
    base='/api/'+app.PAIR
    with sqlite3.connect(app.DB) as db:
        original=db.execute('SELECT garment FROM display WHERE slot=1').fetchone()
        assert client.get('/student/rose',**mobile).status_code==403
        assert client.get('/mobile/'+app.PAIR,**mobile).status_code==200
        assert client.get('/qr.svg').status_code==200
        for code in [i['id'] for i in app.student_items()]+['rose_rnn','student_rose']:
            r=client.post(base+'/select/'+code,**mobile)
            assert r.status_code==204
            data=client.get(base+'/collection').json
            assert data['selected']==code
            item=next(i for i in data['items'] if i['id']==code)
            assert not item.get('category')
            r=client.get(item['photo'],**mobile)
            assert r.status_code==200
            r.close()
            print('Verified',code)
        assert original==db.execute('SELECT garment FROM display WHERE slot=1').fetchone()
        assert client.post(base+'/end').status_code==204
        assert client.get('/student/rose',**mobile).status_code==403
    print('PASS QR, both student looks, RTV switch, isolation and session expiry')
if __name__=='__main__':check()
