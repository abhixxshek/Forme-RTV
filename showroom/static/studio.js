'use strict';
const $=id=>document.getElementById(id);
const canvas=$('canvas'), ctx=canvas.getContext('2d');
const mask=document.createElement('canvas'), ink=mask.getContext('2d');
const tint=document.createElement('canvas'), color=tint.getContext('2d');
let current=null, frame=0, photo=null, dirty=false, adding=true, previous=null, last=null, pending=false;
let selected=location.hash.slice(1), loaded='', revision=0;
async function post(url,body){
  const response=await fetch(url,{method:'POST',headers:{'X-Studio':document.body.dataset.token},body});
  if(!response.ok) throw Error((await response.json().catch(()=>({}))).error||'Request failed. Check the worker log.');
  return response.json();
}
function report(error){$('error').textContent=error.message;}
async function work(fn){
  if(pending)return;
  pending=true;
  $('error').textContent='';
  try{await fn();}catch(e){report(e);}finally{pending=false;}
}
function paint(){
  if(!photo)return;
  ctx.drawImage(photo,0,0);
  const pixels=ink.getImageData(0,0,mask.width,mask.height);
  for(let i=0;i<pixels.data.length;i+=4){
    pixels.data[i+3]=pixels.data[i]>127?116:0;
    pixels.data[i]=24; pixels.data[i+1]=246; pixels.data[i+2]=157;
  }
  color.putImageData(pixels,0,0);
  ctx.drawImage(tint,0,0);
}
async function save(){
  if(!dirty)return;
  const blob=await new Promise(resolve=>mask.toBlob(resolve,'image/png'));
  await post('/frame/'+selected+'/'+frame+'/mask',blob);
  dirty=false;
  $('notice').textContent='Saved frame '+(frame+1);
}
async function loadFrame(index){
  await save();
  const key=selected, serial=++revision;
  const load=async kind=>{
    const image=new Image();
    image.src='/frame/'+key+'/'+index+'/'+kind+'?v='+Date.now();
    await image.decode();
    return image;
  };
  const [source,alpha]=await Promise.all([load('photo'),load('mask')]);
  if(serial!==revision||selected!==key)return;
  photo=source; previous=null; frame=index;
  for(const c of [canvas,mask,tint]){c.width=source.width;c.height=source.height;}
  ink.drawImage(alpha,0,0);
  $('seek').max=current.count-1; $('seek').value=frame;
  $('number').textContent='Frame '+(frame+1)+' / '+current.count;
  paint();
}
function stroke(e){
  const rect=canvas.getBoundingClientRect();
  const point=[(e.clientX-rect.left)*canvas.width/rect.width,(e.clientY-rect.top)*canvas.height/rect.height];
  ink.strokeStyle=adding?'white':'black';
  ink.lineWidth=Number($('brush').value);ink.lineCap='round';
  ink.beginPath();ink.moveTo(...(last||point));ink.lineTo(...point);ink.stroke();
  last=point;dirty=true;paint();
}
canvas.onpointerdown=e=>{
  if(pending||!photo)return;
  previous=ink.getImageData(0,0,mask.width,mask.height);
  canvas.setPointerCapture(e.pointerId);last=null;stroke(e);
};
canvas.onpointermove=e=>{if(last&&canvas.hasPointerCapture(e.pointerId))stroke(e);};
canvas.onlostpointercapture=()=>last=null;
$('undo').onclick=()=>{if(previous&&!pending){ink.putImageData(previous,0,0);previous=null;dirty=true;paint();}};
for(const key of ['paint','erase'])$(key).onclick=()=>{
  adding=key==='paint';
  $('paint').classList.toggle('chosen',adding);$('erase').classList.toggle('chosen',!adding);
};
$('save').onclick=()=>work(save);
$('prev').onclick=()=>work(()=>loadFrame(Math.max(0,frame-1)));
$('next').onclick=()=>work(()=>loadFrame(Math.min(current.count-1,frame+1)));
$('seek').onchange=()=>work(()=>loadFrame(Number($('seek').value)));
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue='';}};
async function select(key){
  await save();selected=key;revision++;loaded='';photo=null;frame=0;
  history.replaceState(null,'','#'+key);$('notice').textContent='';
  await refresh();
}
$('new').onclick=()=>work(()=>select(''));
$('upload').onsubmit=e=>{
  e.preventDefault();
  work(async()=>{
    const button=$('upload').querySelector('button');
    button.disabled=true;button.textContent='Uploading…';
    try{
      const job=await post('/upload',new FormData($('upload')));
      $('upload').reset();await select(job.id);
    } finally {button.disabled=false;button.textContent='Upload & segment';}
  });
};
function command(action){
  work(async()=>{
    const body=new FormData();
    if(action==='train'){
      if(!$('epochs').reportValidity()||!photo)return;
      await save();body.set('epochs',$('epochs').value);body.set('cover',frame);
      body.set('initial',$('initial').value);
    }
    await post('/job/'+selected+'/'+action,body);
    await refresh();
  });
}
$('train').onclick=()=>command('train');
async function refresh(){
  const response=await fetch('/jobs',{cache:'no-store'});
  if(!response.ok)throw Error('Studio connection unavailable');
  const data=await response.json();
  const list=$('projects');list.replaceChildren();
  if(!data.items.length)list.textContent='Your recordings will appear here.';
  for(const item of data.items){
    const button=document.createElement('button'),small=document.createElement('small');
    button.textContent=item.name;small.textContent=item.stage;button.append(small);
    if(selected===item.id)button.className='chosen';
    button.onclick=()=>work(()=>select(item.id));list.append(button);
  }
  current=data.items.find(x=>x.id===selected);
  $('project').hidden=!current;$('upload').hidden=!!current;
  const stage=current?.stage;
  const index=({Segmenting:1,Review:1,Packing:2,Preparing:2,Training:2,Trained:3,Optimizing:3,Ready:4,Published:4})[stage]||0;
  $('steps').replaceChildren(...['Recording','Masks','Training','TensorRT','Showroom'].map((s,i)=>{
    const span=document.createElement('span');span.textContent=s;if(i<=index)span.className='done';return span;
  }));
  if(!current)return;
  const refs=$('references');
  if(refs.dataset.job!==current.id){
    refs.dataset.job=current.id;
    refs.replaceChildren(...(current.references||[]).map(view=>{
      const a=document.createElement('a'), img=new Image();
      a.href=img.src='/reference/'+current.id+'/'+view;
      a.target='_blank'; a.rel='noopener'; img.width=80; img.height=80;
      img.style.objectFit='contain'; img.alt=view;
      a.append(img,document.createElement('br'),view);
      return a;
    }));
  }
  $('title').textContent=current.name;$('stage').textContent=stage;$('log').textContent=current.log;
  const progress=$('progress');
  progress.hidden=data.active!==selected;progress.removeAttribute('value');
  let detail=current.count?current.count+' frames · '+current.sleeve+' sleeves':'Generating clothing masks locally…';
  const line=current.log.trim().split('\n').pop();
  const match=line.match(/^(Segmenting|Packing|frame) (\d+)(?: (\d+))?/);
  if(match&&data.active===selected){
    progress.max=Number(match[3]||current.count);progress.value=Number(match[2]);
    detail=stage+' · '+match[2]+' / '+progress.max+' frames';
  }
  if(stage==='Training'){
    progress.max=current.total;progress.value=current.step||0;
    detail='Update '+progress.value+' / '+progress.max+' · '+current.epochs+' epochs';
    if(current.minutes)detail+=' · About '+current.minutes+' min of training left';
  }
  if(current.fps)detail+=' · '+current.fps.toFixed(2)+' generator FPS with precomputed pose';
  $('detail').textContent=current.error||detail;
  $('review').hidden=stage!=='Review';
  if(stage==='Review'&&loaded!==selected){await loadFrame(0);loaded=selected;}
  $('result').hidden=!current.preview;
  if(current.preview){
    $('result').querySelector('h2').textContent=current.preview==='validation'?'Held-out TensorRT preview':'Training preview';
    const url='/preview/'+selected+'/'+current.preview;
    if($('preview').getAttribute('src')!==url)$('preview').src=url;
  }
  const task=$('task');task.replaceChildren();
  const next={Trained:['optimize','Build & verify TensorRT'],Ready:['publish','Publish to QR showroom'],Failed:['retry','Retry stage'],Interrupted:['retry','Resume']}[stage];
  if(next){
    const button=document.createElement('button');button.className='primary';button.textContent=next[1];
    button.onclick=()=>command(next[0]);task.append(button);
  }
  if(stage==='Published')task.textContent='Available in the local QR catalog. Select this garment on your phone.';
}
async function poll(){
  if(!pending&&!last){
    pending=true;
    try{await refresh();}catch(e){report(e);}finally{pending=false;}
  }
  setTimeout(poll,2500);
}
poll();
