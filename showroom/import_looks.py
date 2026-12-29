"""Import garment references only. Never execute or unpack an external model."""
import csv,http.client,io,socket,sqlite3,ssl,uuid,zipfile,zlib
from ipaddress import ip_address
from pathlib import PurePosixPath
from urllib.parse import urlsplit,urljoin,quote
from PIL import Image, ImageOps, ImageChops

LIMIT=12*1024**2
TYPES={'tops':'tops','top':'tops','shirt':'tops','jacket':'tops','upper_body':'tops','upper':'tops',
       'bottoms':'bottoms','bottom':'bottoms','pants':'bottoms','skirt':'bottoms','lower_body':'bottoms','lower':'bottoms',
       'dress':'one-pieces','dresses':'one-pieces','one_piece':'one-pieces','one_pieces':'one-pieces','jumpsuit':'one-pieces'}
STYLES={'flat_lay':'flat-lay','flatlay':'flat-lay','product':'flat-lay','garment':'flat-lay','model':'model','worn':'model','on_model':'model'}
def norm(s):
    return s.strip().lower().replace('-','_').replace(' ','_')

def download(link):
    for _ in range(4):
        p=urlsplit(link)
        if p.scheme!='https' or not p.hostname or p.username is not None or p.port not in (443,None) or '%' in p.hostname or '\\' in p.netloc:
            raise ValueError('Use a public HTTPS image link without sign-in.')
        host=p.hostname.encode('idna').decode()
        # Resolve once per hop. Pin the address while keeping hostname verification and SNI.
        addresses=socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)
        for *_,sa in addresses:
            ip=ip_address(sa[0])
            if not ip.is_global or ip.is_multicast or ip.is_reserved or getattr(ip,'ipv4_mapped',None) or getattr(ip,'sixtofour',None) or getattr(ip,'teredo',None):
                raise ValueError('Use a public image host.')
        def connect(_dst,timeout,source_address):
            for info in sorted(addresses,key=lambda a:a[0]!=socket.AF_INET)[:4]:
                try:
                    sock=socket.create_connection((info[4][0],443),3)
                    sock.settimeout(timeout)
                    return sock
                except OSError:
                    continue
            raise TimeoutError('Image host unreachable')
        conn=http.client.HTTPSConnection(host,timeout=9,context=ssl.create_default_context())
        conn._create_connection=connect
        try:
            path=quote(p.path or '/',safe="/%:@!$&'()*+,;=-._~")
            if p.query:path+='?'+quote(p.query,safe="/%:@!$&'()*+,;=-._~?")
            conn.request('GET',path,headers={'Accept':'image/jpeg,image/png,image/webp'})
            res=conn.getresponse()
            if res.status in (301,302,303,307,308) and res.getheader('Location'):
                link=urljoin(link,res.getheader('Location'))
                continue
            if res.status!=200 or res.headers.get_content_type()=='text/html':
                raise ValueError('Use Copy image address, or save and upload the picture.')
            buf=res.read(LIMIT+1)
            if len(buf)>LIMIT:raise ValueError('Image exceeds 12 MB.')
            return io.BytesIO(buf)
        finally:conn.close()
    raise ValueError('Too many redirects. Save and upload the image.')

def prepare(stream,name,category,style):
    if not name.strip() or len(name.strip())>80:raise ValueError('Use a garment name of 1 to 80 characters.')
    if norm(category) not in TYPES or norm(style) not in STYLES:raise ValueError('Unknown garment type or photo style for '+name[:80])
    with Image.open(stream) as im:
        if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>25000000:
            raise ValueError('Use JPEG, PNG or WebP up to 25 megapixels.')
        photo=ImageOps.exif_transpose(im).convert('RGBA')
        photo.thumbnail((1600,1600))
        canvas=Image.new('RGB',photo.size,'white')
        canvas.paste(photo,mask=photo.getchannel('A'))
        if STYLES[norm(style)]=='flat-lay':
            # Trim only large blank outer margins on near-white backgrounds.
            area=ImageChops.invert(canvas).convert('L').point(lambda v:255 if v>10 else 0).getbbox()
            if area and area[2]-area[0]<.80*canvas.width and area[3]-area[1]<.80*canvas.height:
                pad=int(.07*max(area[2]-area[0],area[3]-area[1]))
                if pad>0:
                    canvas=ImageOps.expand(canvas.crop(area),border=pad,fill='white')
        buf=io.BytesIO()
        canvas.save(buf,'JPEG',quality=96,subsampling=0)
    return name.strip(),TYPES[norm(category)],STYLES[norm(style)],buf.getvalue()

def batch(stream,category,style):
    with zipfile.ZipFile(stream) as z:
        files=[f for f in z.infolist() if not f.is_dir() and not f.filename.startswith('__MACOSX/')]
        if len(files)>200 or sum(f.file_size for f in files)>48*1024**2 or any(f.flag_bits&1 or f.compress_type not in (0,8) for f in files):
            raise ValueError('Use a smaller, unencrypted ZIP with standard compression.')
        lookup={f.filename:f for f in files}
        if len(lookup)!=len(files):raise ValueError('Remove duplicate filenames.')
        indices=[f for f in files if f.filename.lower().endswith('.csv')]
        if indices:
            if len(indices)!=1 or indices[0].file_size>100000:raise ValueError('Include one small CSV.')
            manifest=indices[0]
            rows=csv.DictReader(io.StringIO(z.read(manifest).decode('utf-8-sig')))
            for row in rows:
                row={norm(k):v.strip() for k,v in row.items() if k and v}
                def get(*keys,default=''):
                    return next((row[k] for k in keys if k in row),default)
                path=get('image','photo','file','filename','image_path','garment_image','cloth','cloth_path','garment_path')
                if path not in lookup:path=str(PurePosixPath(manifest.filename).parent/path)
                if path not in lookup:raise ValueError(f'CSV row {rows.line_num} needs a matching image file.')
                yield lookup[path],get('name','title','product_name','garment_name',default=PurePosixPath(path).stem),get('category','type','garment_type',default=category),get('source','style','photo_style',default=style),z
        else:
            for f in files:
                if f.filename.lower().endswith(('.jpg','.jpeg','.png','.webp')):
                    yield f,PurePosixPath(f.filename).stem,category,style,z

def collect(form,files):
    archive=files.get('dataset')
    upload=files.get('photo')
    link=form.get('image_url','').strip()
    name=form.get('name','').strip()
    cat=form.get('category','tops')
    source=form.get('source','flat-lay')
    if sum(map(bool,(archive,upload,link)))!=1:raise ValueError('Choose one image, one link or one dataset ZIP.')
    if archive:
        items=[]
        size=0
        for f,title,c,s,z in batch(archive.stream,cat,source):
            size+=f.file_size
            if len(items)>=20 or f.file_size>LIMIT or size>48*1024**2:raise ValueError('Limit each batch to 20 photos and 48 MB uncompressed.')
            items.append(prepare(io.BytesIO(z.read(f)),title,c,s))
        if not items:raise ValueError('No garment images in the ZIP.')
        return items
    if link:
        try:stream=download(link)
        except (OSError,http.client.HTTPException,UnicodeError) as exc:raise ValueError('Cannot fetch this image. Save it locally and upload it.') from exc
    else:stream=upload.stream
    return [prepare(stream,name or (PurePosixPath(upload.filename).stem[:80] if upload else 'Imported garment'),cat,source)]

def publish(items,dbpath,folder):
    created=[]
    try:
        with sqlite3.connect(dbpath) as db:
            for title,category,source,data in items:
                key=uuid.uuid4().hex
                path=folder/(key+'.jpg')
                with path.open('xb') as f:
                    created.append(path)
                    f.write(data)
                db.execute('INSERT INTO garments VALUES (?,?,?)',(key,title,'/photos/'+path.name))
                db.execute('INSERT INTO photo_options VALUES (?,?,?)',(key,category,source))
                db.execute('INSERT OR IGNORE INTO display VALUES (1,?)',(key,))
    except Exception:
        for path in created:path.unlink(missing_ok=True)
        raise
    return len(created)

INVALID=(ValueError,OSError,Image.DecompressionBombError,zipfile.BadZipFile,csv.Error,zlib.error,NotImplementedError)

