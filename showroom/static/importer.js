(() => {
  const form=document.querySelector('#importer'), photo=form.elements.photo;
  const preview=document.querySelector('#picked');
  function choose(kind){
    for(const button of form.querySelectorAll('[data-kind]'))
      button.setAttribute('aria-pressed',String(button.dataset.kind===kind));
    for(const panel of form.querySelectorAll('[data-panel]')){
      panel.hidden=panel.dataset.panel!==kind;
      const field=panel.querySelector('input');
      field.disabled=panel.hidden;
      field.required=!panel.hidden;
    }
    document.querySelector('#look-name').hidden=kind==='dataset';
  }
  for(const b of form.querySelectorAll('[data-kind]')) b.onclick=()=>choose(b.dataset.kind);
  choose('photo');
  photo.onchange=()=>{
    if(preview.src)URL.revokeObjectURL(preview.src);
    preview.hidden=!photo.files.length;
    if(!preview.hidden)preview.src=URL.createObjectURL(photo.files[0]);
  };
  document.addEventListener('paste',e=>{
    const file=Array.from(e.clipboardData.files).find(f=>/^image\/(jpeg|png|webp)$/.test(f.type));
    if(!file)return;
    e.preventDefault();
    const transfer=new DataTransfer();
    transfer.items.add(file);
    choose('photo');
    photo.files=transfer.files;
    photo.onchange();
  });
  form.onsubmit=()=>{
    const b=document.querySelector('#publish');
    b.disabled=true;
    b.textContent='Importing…';
  };
  window.addEventListener('pageshow',()=>{document.querySelector('#publish').disabled=false;document.querySelector('#publish').textContent='Publish to QR collection';});
})();
