const {mode,pair} = document.body.dataset;
const base = "/api/" + pair;
const statusLine = document.querySelector("#status");
let previous = "";
let filter = "all";
function filterLooks() {
  document.querySelectorAll("#grid .card").forEach(card => {
    card.hidden = filter !== "all" && filter !== card.dataset.look;
  });
  document.querySelectorAll("#look-filter button").forEach(button => {
    button.setAttribute("aria-pressed",String(button.dataset.filter === filter));
  });
}
if (mode === "mobile" && document.body.dataset.local === "1") {
  const nav = document.createElement("nav");
  nav.id = "look-filter";
  nav.setAttribute("aria-label","Fitting mode");
  for (const [value,title] of [["all","All looks"],["live","Live"],["photo","HD photo"]]) {
    const button = document.createElement("button");
    button.dataset.filter = value;
    button.textContent = title;
    button.onclick = () => { filter = value; filterLooks(); };
    nav.append(button);
  }
  document.querySelector("#grid").before(nav,statusLine);
}
function photo(item) {
  return item.photo.startsWith("/sample/") && item.id !== "rose_rnn" ? "/static/products/" + item.id + ".webp" : item.photo;
}
function render(state) {
  const selected = state.items.find(item => item.id === state.selected);
  if (mode === "display") {
    selectedCode = selected?.id;
    if (document.querySelector("#paired")) {
      document.querySelector("#join").hidden = state.paired;
      document.querySelector("#paired").hidden = !state.paired;
    }
    const img = document.querySelector("#hero");
    img.hidden = !selected;
    document.querySelector("#title").textContent = selected?.name || "Collection";
    document.querySelector("#caption").textContent = selected ? "Garment preview" : "Add a garment to begin.";
    const changed = selected && img.getAttribute("src") !== photo(selected);
    if (changed) {
      img.src = photo(selected);
      img.alt = selected.name;
    }
    const wasNeural = Boolean(neuralCode);
    chooseRenderer();
    if (changed && !wasNeural && !neuralCode) loadOverlay(photo(selected));
    if (!document.querySelector("#grid")) {
      const section = document.createElement("section");
      section.className = "collection";
      section.innerHTML = '<h2>Garment collection</h2><div id="grid"></div>';
      document.querySelector(".layout").after(section);
    }
  }
  if (mode === "display" && snapshotMode && cameraStream) {
    snapshotMode = false;
    document.querySelector("#captured-photo").hidden = true;
    document.querySelector("#camera").style.opacity = "1";
    document.querySelector("#garment-overlay").style.display = "block";
  }
  const cards = state.items.map(item => {
    const card = document.createElement("button");
    card.className = "card";
    card.dataset.look = item.category ? "photo" : "live";
    const active = item.id === state.selected;
    card.setAttribute("aria-pressed",active);
    const img = new Image(); img.src = photo(item); img.alt = ""; img.loading = "lazy";
    const name = document.createElement("strong"); name.textContent = item.name;
    const label = document.createElement("small"); label.textContent = item.category
      ? (active ? "HD photo · Retake" : "HD photo · Capture")
      : (active ? "Live · Selected" : "Live · Try on");
    card.append(img,name,label);
    card.onclick = async () => {
      try {
        const res = await fetch(base + "/select/" + item.id,{method:"POST"});
        if (!res.ok) throw Error();
        statusLine.textContent = item.category ? "Face the mirror and hold still for 3 seconds." : item.name + " selected.";
      } catch { statusLine.textContent = "Selection failed. Tap to retry."; }
    };
    return card;
  });
  document.querySelector("#grid").replaceChildren(...cards);
  filterLooks();
}
async function refresh() {
  if (document.hidden) {
    setTimeout(refresh, 1500);
    return;
  }
  try {
    const res = await fetch(base + "/collection",{cache:"no-store"});
    if (res.status === 410) {
      if (mode === "display" && document.body.dataset.local === "1") return location.reload();
      window.dispatchEvent(new Event("unpaired"));
      document.querySelector("#grid")?.replaceChildren();
      statusLine.textContent = "Pairing expired. Refresh the laptop page and scan the new QR code.";
      document.querySelector("main").prepend(statusLine);
      return;
    }
    if (!res.ok) throw Error();
    const state = await res.json();
    const signature = JSON.stringify(state);
    if (signature !== previous) { render(state); previous = signature; }
    if (statusLine.dataset.offline) { statusLine.textContent = ""; delete statusLine.dataset.offline; }
  } catch { statusLine.dataset.offline = "1"; statusLine.textContent = "Connection lost. Reconnecting…"; }
  setTimeout(refresh,350);
}
if (mode !== "owner") refresh();

let cameraStream;
let selectedCode;
let neuralCode;
let readyModels = [];
const workerUrl = "http://127.0.0.1:8790";
const neuralCanvas = document.createElement("canvas");
neuralCanvas.hidden = true;
let referencePose;
let lastPoseAt = 0;
let garmentRevision = 0;
let motionMesh;
let trackingFps = 0;
const syncFit = document.createElement("input");
syncFit.type = "checkbox";
syncFit.id = "sync-fit";
syncFit.checked = true;
syncFit.style.width = "auto";
const neuralToggle = document.createElement("input");
neuralToggle.type = "checkbox";
neuralToggle.checked = true;
neuralToggle.style.width = "auto";
const engineLabel = document.createElement("span");

function chooseRenderer() {
  const enabled = readyModels.includes(selectedCode) && neuralToggle.checked;
  syncFit.disabled = !enabled;
  engineLabel.textContent = enabled ? " RTV AI" : " RTV AI · using overlay";
  const next = enabled ? selectedCode : null;
  if (next === neuralCode) return;
  if (!next && neuralCode) {
    overlayImage = null;
    const img = document.querySelector("#hero");
    if (img.getAttribute("src")) loadOverlay(img.getAttribute("src"));
  }
  neuralCode = next;
  neuralCanvas.hidden = true;
  document.querySelector(".adjust").hidden = enabled;
  trackShoulders();
}

async function checkModels() {
  try {
    const response = await fetch(workerUrl + "/models", {signal:AbortSignal.timeout(15000)});
    readyModels = (await response.json()).garments;
  } catch {
    readyModels = [];
  }
  chooseRenderer();
  setTimeout(checkModels, readyModels.length === 6 ? 30000 : 6000);
}

// Sample the camera on the same callback as its pose. Never queue old frames.
function createSampler(video, status, session) {
  const inputFrame = document.createElement("canvas");
  const lossless = syncFit.checked;
  const code = neuralCode;
  const current = () => generation === session && code === neuralCode && cameraStream;
  let pending = false;
  let windowStart = 0;
  let count = 0;
  status.textContent = "Loading RTV garment...";
  return async function submit(reference) {
    if (pending || document.hidden || snapshotMode || !current()) return;
    pending = true;
    const sentAt = performance.now();
    try {
      const scale = Math.min(1, 768 / Math.max(video.videoWidth, video.videoHeight));
      const width = Math.max(4, Math.round(video.videoWidth * scale / 4) * 4);
      const height = Math.round(video.videoHeight * scale);
      if (inputFrame.width !== width) inputFrame.width = width;
      if (inputFrame.height !== height) inputFrame.height = height;
      const source = inputFrame.getContext("2d",{willReadFrequently:lossless});
      source.drawImage(video, 0, 0, width, height);
      const body = lossless ? source.getImageData(0,0,width,height).data :
        await new Promise(resolve => inputFrame.toBlob(resolve, "image/jpeg", .96));
      if (!current()) return;
      const size = lossless ? "?width="+width+"&height="+height : "";
      const response = await fetch(workerUrl + "/frame/" + code + size, {
        method:"POST", body, headers:{"Content-Type":lossless ? "application/octet-stream" : "image/jpeg"},
        signal:AbortSignal.timeout(30000)
      });
      if (!current() || snapshotMode) return;
      if (!response.ok) throw Error("RTV frame failed");
      if (performance.now()-sentAt > 700) {
        neuralCanvas.hidden = true;
        drawOverlay();
        return;
      }
      if (response.status === 204) {
        neuralCanvas.hidden = true;
        drawOverlay();
        status.textContent = "Step back so your torso and hips are visible.";
        return;
      }
      const bitmap = await createImageBitmap(lossless ?
        new ImageData(new Uint8ClampedArray(await response.arrayBuffer()),width,height) :
        await response.blob());
      try {
        if (!current() || snapshotMode) return;
        if (neuralCanvas.width !== bitmap.width) neuralCanvas.width = bitmap.width;
        if (neuralCanvas.height !== bitmap.height) neuralCanvas.height = bitmap.height;
        const context = neuralCanvas.getContext("2d");
        context.globalCompositeOperation = "copy";
        if (syncFit.checked) {
          // Composite onto the exact camera pixels that produced the sleeves.
          context.drawImage(inputFrame,0,0);
          context.globalCompositeOperation = "source-over";
        }
        context.drawImage(bitmap,0,0);
      } finally {
        bitmap.close();
      }
      referencePose = reference;
      garmentRevision++;
      motionMesh = null;
      neuralCanvas.hidden = false;
      drawOverlay();
      if (!status.textContent.includes("fps")) status.textContent = "RTV AI / tracking";
      const now = performance.now();
      if (!windowStart) windowStart = sentAt;
      count++;
      if (now-windowStart >= 1500) {
        const rate = (1000*count/(now-windowStart)).toFixed(1);
        const backend = response.headers.get("X-RTV-Backend") || "RTV AI";
        const mode = syncFit.checked ? "Matched frames" : trackingFps+" tracked fps";
        status.textContent = `${backend} / ${mode} / ${rate} neural fps`;
        windowStart = now;
        count = 0;
      }
    } catch {
      if (!current()) return;
      neuralToggle.checked = false;
      chooseRenderer();
      engineLabel.textContent = " RTV failed / check to retry";
    } finally {
      pending = false;
    }
  };
}
let snapshotMode = false;
let overlayImage;
let garmentSeam;
let garmentMesh;
let trackedPose;
let fabricFrame;
const fabricCanvas = document.createElement("canvas");
fabricCanvas.width = 112;
fabricCanvas.height = 144;
const fabricContext = fabricCanvas.getContext("2d", {willReadFrequently:true});

// Compare a neutral fabric patch to the current frame in shoulder coordinates.
// Mean subtraction limits the effect of camera exposure changes.
function matchFabric(reference, current, x, y) {
  let best = Infinity;
  let neutral = Infinity;
  let shiftX = 0, shiftY = 0;
  for (let dy = -14; dy <= 8; dy++) {
    for (let dx = -7; dx <= 7; dx++) {
      let sum = 0, squares = 0;
      for (let row = -6; row <= 6; row += 2) {
        const offset = (y + row) * 112 + x;
        for (let col = -6; col <= 6; col += 2) {
          const delta = reference[offset + col] - current[offset + col + dy * 112 + dx];
          sum += delta;
          squares += delta * delta;
        }
      }
      const error = (squares - sum * sum / 49) / 49 + .65 * (dx * dx + dy * dy);
      if (!dx && !dy) neutral = error;
      if (error < best) {
        best = error;
        shiftX = dx;
        shiftY = dy;
      }
    }
  }
  const confidence = Math.max(0, 1 - best / (neutral + .001)) * Math.max(0, 1 - best / 650);
  return [shiftX * confidence, shiftY * confidence];
}

function followFabric(video, pose) {
  const pixel = i => [pose[i].x * video.videoWidth, pose[i].y * video.videoHeight];
  const [a,b] = [pixel(11),pixel(12)].sort((p,q)=>q[0]-p[0]);
  const dx = b[0]-a[0], dy = b[1]-a[1];
  const length = Math.hypot(dx,dy);
  if (length < 60 || Math.abs(dx) < length*.7) {
    fabricFrame = null;
    return;
  }
  // Mirror the webcam and remove shoulder translation, tilt and scale.
  const scale = 96 / (length * length);
  const local = ([x,y]) => [
    8 + scale * ((x-a[0])*dx + (y-a[1])*dy),
    32 + scale * ((x-a[0])*dy - (y-a[1])*dx)
  ];
  const origin = local([0,0]);
  fabricContext.setTransform(scale*dx,scale*dy,scale*dy,-scale*dx,...origin);
  fabricContext.globalCompositeOperation = "copy";
  fabricContext.drawImage(video,0,0);
  const pixels = fabricContext.getImageData(0,0,112,144).data;
  const gray = new Uint8Array(112*144);
  for (let i=0;i<gray.length;i++) gray[i] = pixels[i*4+1];
  if (!fabricFrame) {
    const patches = [];
    for (const y of [26,45,70,99,126]) {
      for (const x of [33,46,66,79]) patches.push({x,y,mx:0,my:0});
    }
    fabricFrame = {reference:gray,patches};
    return;
  }
  const fingers = [19,20].filter(i=>pose[i].visibility>.5).map(i=>local(pixel(i)));
  for (const patch of fabricFrame.patches) {
    let [mx,my] = matchFabric(fabricFrame.reference,gray,patch.x,patch.y);
    // A passing finger can cover the texture without gripping the fabric.
    const covered = fingers.some(([x,y])=>Math.hypot(x-patch.x,y-patch.y)<13);
    if (covered || Math.hypot(mx,my)<1.4) {
      mx=0;
      my=0;
    }
    patch.mx += .45*(mx-patch.mx);
    patch.my += .45*(my-patch.my);
  }
}
const sampleSeams = {
  lab_03: [.22,.12,.81,.13],
  lab_04: [.25,.15,.75,.16],
  lab_07: [.23,.15,.78,.15],
  jin_17: [.30,.13,.70,.14],
  jin_18: [.31,.15,.66,.16],
  jin_22: [.34,.16,.65,.17]
};

function shoulderSeam(url, pixels) {
  const {width, height, data} = pixels;
  const sample = sampleSeams[url.split("/").pop().split(".")[0]];
  if (sample) return [sample[0]*width,sample[1]*height,sample[2]*width,sample[3]*height];
  // Locate the upper silhouette relative to the garment, including padded uploads.
  let top = height, bottom = 0;
  for (let y=0; y<height; y++) {
    let count = 0;
    for (let x=0; x<width; x++) if (data[(y*width+x)*4+3]) count++;
    if (count > width*.03) { top=Math.min(top,y); bottom=y; }
  }
  const row=Math.max(0,Math.min(height-1,Math.round(top+(bottom-top)*.14)));
  let left=0, right=width-1;
  while(left<right && !data[(row*width+left)*4+3]) left++;
  while(right>left && !data[(row*width+right)*4+3]) right--;
  if (right-left<2) return [width*.25,height*.14,width*.75,height*.14];
  const inset=(right-left)*.06;
  return [left+inset,row,right-inset,row];
}
let overlayRequest = 0;
async function loadOverlay(url) {
  const current = ++overlayRequest;
  const image = new Image();
  image.onload = () => {
    if (current !== overlayRequest) return;
    const surface = document.createElement("canvas");
    surface.width = image.naturalWidth;
    surface.height = image.naturalHeight;
    const context = surface.getContext("2d", {willReadFrequently:true});
    context.drawImage(image,0,0);
    const pixels = context.getImageData(0,0,surface.width,surface.height);
    // Remove only near-white background connected to the photograph's edges.
    const count = surface.width * surface.height;
    const visited = new Uint8Array(count);
    const queue = new Int32Array(count);
    let head = 0, tail = 0;
    function visit(index) {
      if (visited[index]) return;
      visited[index] = 1;
      const offset = index * 4;
      if (Math.min(...pixels.data.slice(offset,offset+3)) < 232) return;
      queue[tail++] = index;
    }
    for (let x=0;x<surface.width;x++) {visit(x);visit(count-surface.width+x);}
    for (let y=0;y<surface.height;y++) {visit(y*surface.width);visit(y*surface.width+surface.width-1);}
    while (head<tail) {
      const index=queue[head++];
      pixels.data[index*4+3]=0;
      if(index%surface.width) visit(index-1);
      if(index%surface.width<surface.width-1) visit(index+1);
      if(index>=surface.width) visit(index-surface.width);
      if(index<count-surface.width) visit(index+surface.width);
    }
    // Feather the cutout boundary by one pixel to avoid a pasted-on edge.
    const softened = new Uint8ClampedArray(pixels.data);
    for (let y=1; y<surface.height-1; y++) for (let x=1; x<surface.width-1; x++) {
      const index=(y*surface.width+x)*4;
      if (!pixels.data[index+3]) continue;
      const neighbors=[index-4,index+4,index-surface.width*4,index+surface.width*4];
      if (neighbors.some(n=>pixels.data[n+3]===0)) softened[index+3]=Math.round(pixels.data[index+3]*.62);
    }
    pixels.data.set(softened);
    context.putImageData(pixels,0,0);
    garmentSeam=shoulderSeam(url,pixels);
    garmentMesh=buildMesh(pixels,garmentSeam,url);
    overlayImage=surface;
    drawOverlay();
  };
  image.onerror=()=>{overlayImage=null;drawOverlay();};
  image.src=url;
}
let shoulders = null;
let poseModel;
let frameTimer;
let generation = 0;
async function trackShoulders() {
  fabricFrame = null;
  const session = ++generation;
  cancelAnimationFrame(frameTimer);
  trackedPose = null;
  lastPoseAt = 0;
  trackingFps = 0;
  shoulders = null;
  drawOverlay();
  const video = document.querySelector("#camera");
  const auto = document.querySelector("#auto-fit");
  const status = document.querySelector("#camera-status");
  if (!cameraStream) return;
  if (!neuralCode && !auto.checked) return;
  status.textContent = "Preparing shoulder tracking...";
  const submit = neuralCode ? createSampler(video,status,session) : null;
  if (submit && syncFit.checked) {
    let last = -1;
    async function matched() {
      if (session !== generation || !cameraStream) return;
      if (video.readyState >= 2 && last !== video.currentTime && !snapshotMode && !document.hidden) {
        last = video.currentTime;
        await submit(null);
        if (session === generation) matched();
        return;
      }
      frameTimer = requestAnimationFrame(matched);
    }
    matched();
    return;
  }
  try {
    poseModel ??= (async () => {
      const {FilesetResolver, PoseLandmarker} = await import("/static/pose/vision_bundle.mjs");
      const files = await FilesetResolver.forVisionTasks("/static/pose/wasm");
      const options = {
        baseOptions: {modelAssetPath:"/static/pose/lite.task"},
        runningMode:"VIDEO", numPoses:1
      };
      try {
        return await PoseLandmarker.createFromOptions(files, {
          ...options, baseOptions: {...options.baseOptions, delegate:"GPU"}
        });
      } catch {
        return PoseLandmarker.createFromOptions(files, options);
      }
    })();
    const model = await poseModel;
    let lastFrame = -1;
    let measured = 0;
    let windowStart = performance.now();
    function schedule() {
      if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(tick);
      else frameTimer = requestAnimationFrame(tick);
    }
    function update() {
      if (session !== generation || !cameraStream || (!auto.checked && !neuralCode)) return;
      if (video.readyState >= 2 && video.currentTime !== lastFrame && !snapshotMode) {
        lastFrame = video.currentTime;
        const pose = model.detectForVideo(video, performance.now()).landmarks[0];
        const span = pose && pose[11].x - pose[12].x;
        // The neural fit also works at an angle. Keep the stricter frontal
        // requirement for flat catalogue photos.
        const reliable = pose && [11,12].some(i => pose[i].visibility > .6);
        const frontal = pose && [11,12].every(i => pose[i].visibility > .72) &&
          span*video.videoWidth > 55 && Math.abs(pose[11].z-pose[12].z) < 1.3*span;
        if (submit ? reliable : frontal) {
          submit?.(pose);
          lastPoseAt = performance.now();
          trackedPose = pose.map((point,i)=>{
            const old=trackedPose?.[i];
            if (!old || !shoulders) return point;
            // Reduce stationary jitter while responding quickly to moving cuffs.
            const motion = Math.hypot(point.x-old.x,point.y-old.y);
            const gain = Math.min(.96,.55+motion*15);
            return {...point, x:old.x+gain*(point.x-old.x), y:old.y+gain*(point.y-old.y)};
          });
          const next = [pose[11].x,pose[11].y,pose[12].x,pose[12].y];
          shoulders = shoulders ? next.map((v,i)=>0.55*v+0.45*shoulders[i]) : next;
          if (!neuralCode && document.querySelector("#fabric-motion").checked) followFabric(video,trackedPose);
        } else {
          // Without reliable landmarks use the next unwarped RTV frame.
          submit?.(null);
          if (!submit || performance.now()-lastPoseAt > 80) {
            shoulders = null;
            trackedPose = null;
            fabricFrame = null;
          }
        }
        if (!neuralCode) status.textContent = shoulders ? "Following your shoulders" : "Face the camera with both shoulders visible.";
        drawOverlay();
        if (trackedPose && referencePose && !neuralCanvas.hidden) measured++;
        const now = performance.now();
        if (now - windowStart >= 1500) {
          trackingFps = Math.round(1000 * measured / (now - windowStart));
          windowStart = now;
          measured = 0;
        }
      }
      schedule();
    }
    function tick() {
      try { update(); } catch { fallback(); }
    }
    tick();
  } catch { poseModel = null; fallback(); }
  function fallback() {
    if (generation !== session) return;
    if (neuralCode) {
      lastPoseAt = 0;
      trackedPose = null;
      trackingFps = 0;
      function neuralOnly() {
        if (session !== generation || !cameraStream) return;
        if (video.readyState >= 2) submit(null);
        frameTimer = requestAnimationFrame(neuralOnly);
      }
      neuralOnly();
      return;
    }
    auto.checked = false;
    auto.dispatchEvent(new Event("change"));
    status.textContent = "Tracking unavailable. Use the sliders to position the garment.";
    drawOverlay();
  }
}

// Bind the cutout to its shoulders, sleeves and hem once per garment.
function buildMesh(pixels,seam,url) {
  const {width:w,height:h,data}=pixels;
  const longSleeve=/jin_/.test(url);
  const anchors=[[seam[0],seam[1]],[seam[2],seam[3]]];
  for(let side=0;side<2;side++){
    const shoulder=anchors[side];
    let extreme=shoulder[0], cuffY=shoulder[1];
    for(let y=Math.ceil(shoulder[1]);y<h*.96;y+=2){
      for(let x=side?w-1:0;side?x>w*.5:x<w*.5;x+=side?-1:1){
        if(data[(y*w+x)*4+3]<160) continue;
        if(side?x>extreme:x<extreme){extreme=x;cuffY=y;}
        break;
      }
    }
    anchors.push([(shoulder[0]+extreme)/2,(shoulder[1]+cuffY)/2],[extreme,cuffY]);
  }
  anchors.push([seam[0],h*.94],[seam[2],h*.94]);
  // Include every seam in the topology so attachment vertices hit their targets exactly.
  const axis=(extent,dimension)=>[...new Set([...Array.from({length:41},(_,i)=>extent*i/40),
    ...anchors.map(a=>a[dimension])])].sort((a,b)=>a-b);
  const xs=axis(w,0), ys=axis(h,1), cols=xs.length-1, rows=ys.length-1, vertices=[];
  for(const v of ys) for(const u of xs){
    const distances=anchors.map(([x,y])=>(x-u)**2+(y-v)**2);
    const pin=distances.indexOf(0);
    const weights=distances.map((d,i)=>pin>=0?Number(i===pin):1/d**1.5);
    const total=weights.reduce((a,b)=>a+b,0);
    vertices.push({u,v,weights:weights.map(n=>n/total)});
  }
  return {anchors,vertices,cols,rows,longSleeve:longSleeve || Math.max(anchors[3][1],anchors[5][1])>h*.58};
}
let clothRenderer;
function createClothRenderer(){
  const canvas=document.createElement("canvas");
  const gl=canvas.getContext("webgl2",{alpha:true,antialias:true,premultipliedAlpha:false});
  if(!gl) return {};
  const program=gl.createProgram();
  function attach(type,source){
    const shader=gl.createShader(type);
    gl.shaderSource(shader,source);gl.compileShader(shader);
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program,shader);
  }
  attach(gl.VERTEX_SHADER,`#version 300 es
    in vec3 position; in vec2 uv; uniform vec2 viewport;
    out vec2 tex; out vec3 point;
    void main(){tex=uv;point=position;
      gl_Position=vec4(2.*position.x/viewport.x-1.,1.-2.*position.y/viewport.y,
        -position.z/(4.*max(viewport.x,viewport.y)),1.);}`);
  attach(gl.FRAGMENT_SHADER,`#version 300 es
    precision highp float; in vec2 tex; in vec3 point;
    uniform sampler2D cloth;
    uniform float projectedArea;
    uniform vec2 body[8];
    uniform float span;
    float segmentDistance(int a,int b){
      vec2 bone=body[b]-body[a], offset=point.xy-body[a];
      float t=clamp(dot(offset,bone)/max(dot(bone,bone),1.),0.,1.);
      return length(offset-t*bone);
    }
    out vec4 color;
    void main(){
      vec4 fabric=texture(cloth,tex);
      if(projectedArea>0.){
        // Fade only severely stretched triangles bridging a moving sleeve
        // and the jacket. Unwarped fabric has a relative density of one.
        float density=abs(determinant(mat2(dFdx(tex),dFdy(tex))))*projectedArea;
        fabric.a*=smoothstep(.16,.48,density);
        // Keep loose fabric around the body, fade detached sleeve fragments.
        float arms=min(min(segmentDistance(0,2),segmentDistance(2,4)),
                       min(segmentDistance(1,3),segmentDistance(3,5)));
        float torso=min(min(segmentDistance(0,6),segmentDistance(1,7)),
                        min(segmentDistance(0,1),segmentDistance(6,7)));
        float envelope=min(arms-.24*span,torso-.69*span);
        fabric.a*=1.-smoothstep(0.,.16*span,envelope);
        if(fabric.a<.03)discard;
        color=fabric;
        return;
      }
      if(fabric.a<.03)discard;
      vec3 normal=normalize(cross(dFdx(point),dFdy(point)));
      if(normal.z<0.)normal=-normal;
      float light=.79+.24*max(0.,dot(normal,normalize(vec3(-.4,-.36,.85))));
      color=vec4(fabric.rgb*light,fabric.a);}`);
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))return {};
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
  for(const [key,size,offset] of [["position",3,0],["uv",2,12]]){
    const loc=gl.getAttribLocation(program,key);
    gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,size,gl.FLOAT,false,20,offset);
  }
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());
  gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  const viewport=gl.getUniformLocation(program,"viewport");
  const projectedArea=gl.getUniformLocation(program,"projectedArea");
  let previousTexture,previousRevision,indexCount,gridKey;
  const bodyLocation=gl.getUniformLocation(program,"body[0]");
  const spanLocation=gl.getUniformLocation(program,"span");
  return {render(ctx,points,cols,rows,image,body,span){
    if(body){
      gl.uniform2fv(bodyLocation,body);
      gl.uniform1f(spanLocation,span);
    }
    if(canvas.width!==ctx.canvas.width)canvas.width=ctx.canvas.width;
    if(canvas.height!==ctx.canvas.height)canvas.height=ctx.canvas.height;
    gl.viewport(0,0,canvas.width,canvas.height);
    gl.uniform2f(viewport,canvas.width,canvas.height);
    const revision = image === neuralCanvas ? garmentRevision : 0;
    const fit = Math.min(canvas.width/image.width, canvas.height/image.height);
    gl.uniform1f(projectedArea, image===neuralCanvas ? image.width*image.height*fit*fit : 0);
    if(previousTexture!==image || previousRevision!==revision){
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image);
      previousTexture = image;
      previousRevision = revision;
    }
    if(gridKey !== cols + "/" + rows){
      gridKey = cols + "/" + rows;
      const indices=[];
      for(let y=0;y<rows;y++)for(let x=0;x<cols;x++){
        const a=y*(cols+1)+x,b=a+1,c=a+cols+1;
        indices.push(a,b,c,b,c+1,c);
      }
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint16Array(indices),gl.STATIC_DRAW);
      indexCount=indices.length;
    }
    gl.bufferData(gl.ARRAY_BUFFER,points,gl.DYNAMIC_DRAW);
    gl.enable(gl.DEPTH_TEST);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.drawElements(gl.TRIANGLES,indexCount,gl.UNSIGNED_SHORT,0);
    ctx.drawImage(canvas,0,0);
  }};
}
// Reduce non-rigid motion until both triangles of every cell preserve orientation
// and stay close to the shoulder-aligned cloth dimensions.
function constrainCloth(points,rest,cols,rows) {
  const stride=(cols+1)*5;
  function valid(a,b,c) {
    const dx=points[b]-points[a], dy=points[b+1]-points[a+1];
    const ex=points[c]-points[a], ey=points[c+1]-points[a+1];
    const width2=(rest[b]-rest[a])**2+(rest[b+1]-rest[a+1])**2;
    const height2=(rest[c]-rest[a])**2+(rest[c+1]-rest[a+1])**2;
    const area=dx*ey-dy*ex;
    return area>.42*Math.sqrt(width2*height2) &&
      dx*dx+dy*dy<1.95*width2 && ex*ex+ey*ey<1.95*height2;
  }
  for(let pass=0;pass<7;pass++){
    let safe=true;
    for(let row=0;row<rows && safe;row++){
      for(let col=0;col<cols;col++){
        const a=row*stride+col*5;
        if(!valid(a,a+5,a+stride) || !valid(a+stride+5,a+stride,a+5)){
          safe=false;
          break;
        }
      }
    }
    if(safe) return;
    const strength=pass===6 ? 0 : .65;
    for(let i=0;i<points.length;i+=5){
      for(let k=i;k<i+3;k++) points[k]=rest[k]+strength*(points[k]-rest[k]);
    }
  }
}

function drawMesh(ctx,project,pose,ratio){
  const {anchors,vertices,cols,rows,longSleeve}=garmentMesh;
  const joint=i=>project(pose[i].x,pose[i].y);
  const sides=joint(11)[0]<joint(12)[0]?[11,12]:[12,11];
  const targets=sides.map(joint);
  const angle=Math.atan2(targets[1][1]-targets[0][1],targets[1][0]-targets[0][0])-
    Math.atan2(anchors[1][1]-anchors[0][1],anchors[1][0]-anchors[0][0]);
  const base=([x,y])=>{
    x-=anchors[0][0]; y-=anchors[0][1];
    return [targets[0][0]+ratio*(x*Math.cos(angle)-y*Math.sin(angle)),targets[0][1]+ratio*(x*Math.sin(angle)+y*Math.cos(angle))];
  };
  const mix=(a,b,t)=>a.map((n,i)=>n+(b[i]-n)*t);
  const span = Math.hypot(targets[1][0]-targets[0][0],targets[1][1]-targets[0][1]);
  const confidence = id => Math.max(0,Math.min(1,(pose[id].visibility-.55)/.3));
  const reliability=[1,1];
  for(const id of sides){
    const shoulder=joint(id), elbow=joint(id+2), wrist=joint(id+4);
    const upperLength=Math.hypot(elbow[0]-shoulder[0],elbow[1]-shoulder[1]);
    const lowerLength=Math.hypot(wrist[0]-elbow[0],wrist[1]-elbow[1]);
    const upper=upperLength<1.35*span ? confidence(id+2) : 0;
    const lower=lowerLength<1.3*span ? upper*confidence(id+4) : 0;
    targets.push(mix(shoulder,elbow,longSleeve ? .94 : .3),
      longSleeve ? mix(elbow,wrist,.9) : mix(shoulder,elbow,.64));
    reliability.push(upper,longSleeve ? lower : upper);
  }
  for(const id of sides){
    targets.push(joint(id+12));
    reliability.push(Math.min(confidence(23),confidence(24)));
  }
  const shifts=anchors.map((a,i)=>{
    const rest=base(a);
    return targets[i].map((n,k)=>(n-rest[k])*reliability[i]);
  });
  clothRenderer ??= createClothRenderer();
  if (!clothRenderer.render) return false;
  const extent=overlayImage.width*ratio;
  const depthScale=Math.abs(project(0,0)[0]-project(1,0)[0]);
  const depth=id=>-(pose[id].z || 0)*depthScale;
  const depths=sides.map(depth);
  for(const id of sides){
    const elbow=pose[id+2].visibility>.55?depth(id+2):depth(id);
    const wrist=pose[id+4].visibility>.55?depth(id+4):elbow;
    depths.push(depth(id)+(elbow-depth(id))*(longSleeve?.94:.3),
      longSleeve?elbow+.9*(wrist-elbow):depth(id)+.64*(elbow-depth(id)));
  }
  for(const id of sides) depths.push(pose[id+12].visibility>.55?depth(id+12):depth(id));
  const positions=new Float32Array(vertices.length*5);
  const restPositions=new Float32Array(positions.length);
  const centerDepth=(depths[0]+depths[1])/2;
  vertices.forEach(({u,v,weights},i)=>{
    let [x,y]=base([u,v]), z=0;
    restPositions[i*5]=x;
    restPositions[i*5+1]=y;
    for(let k=0;k<weights.length;k++){
      x+=weights[k]*shifts[k][0]; y+=weights[k]*shifts[k][1]; z+=weights[k]*reliability[k]*Math.max(-span*.45,Math.min(span*.45,depths[k]-centerDepth));
    }
    const U=u/overlayImage.width,V=v/overlayImage.height;
    // Keep the folds photographed on the garment and a shallow torso contour.
    restPositions[i*5+2]=extent*.045*Math.max(0,1-((U-.5)/.44)**2);
    z+=restPositions[i*5+2];
    if (fabricFrame) {
      const [left,right] = targets;
      const sx = (right[0]-left[0])/96, sy = (right[1]-left[1])/96;
      const span = sx*sx+sy*sy;
      const px = 8 + ((x-left[0])*sx+(y-left[1])*sy)/span;
      const py = 32 + ((y-left[1])*sx-(x-left[0])*sy)/span;
      let pullX=0, pullY=0, total=.18;
      for (const patch of fabricFrame.patches) {
        const distance = (px-patch.x)**2 + (py-patch.y)**2;
        if (distance > 1600) continue;
        const weight = Math.exp(-distance/260);
        pullX += patch.mx*weight;
        pullY += patch.my*weight;
        total += weight;
      }
      const influence = Math.max(0,1-weights[0]-weights[1])/total;
      x += (pullX*sx-pullY*sy)*influence;
      y += (pullX*sy+pullY*sx)*influence;
    }
    positions.set([x,y,z,U,V],i*5);
  });
  constrainCloth(positions,restPositions,cols,rows);
  clothRenderer.render(ctx,positions,cols,rows,overlayImage);
  return true;
}

// Bind a freshly synthesized garment to the pose of its source frame.
// Work in camera pixels so rotations stay correct on portrait and wide feeds.
function joints(pose) {
  const points = [11,12,13,14,15,16,23,24].map(id => ({
    x:pose[id].x * neuralCanvas.width,
    y:pose[id].y * neuralCanvas.height,
    visibility:pose[id].visibility
  }));
  // Foreshortening collapses the shoulder line during turns. Derive a
  // stable torso axis from the hips while retaining the actual sleeve joints.
  const cx = (points[0].x + points[1].x)/2;
  const cy = (points[0].y + points[1].y)/2;
  const dx = (points[6].x + points[7].x)/2 - cx;
  const dy = (points[6].y + points[7].y)/2 - cy;
  const length = Math.max(1, Math.hypot(dx,dy));
  const width = Math.max(12, points[0].x-points[1].x, length*.38);
  const front = Math.max(0, Math.min(1, ((points[0].x-points[1].x)/length-.28)*4));
  const slope = front*(points[0].y-points[1].y)/width - (1-front)*dx/length;
  for (const side of [1,-1]) {
    points.push({x:cx+side*width/2, y:cy+side*width*slope/2, visibility:1});
  }
  return points;
}

const bones = [[8,9],[0,2],[2,4],[1,3],[3,5],[6,7]];

function bindGarment(pose) {
  const ref = joints(pose);
  const span = Math.hypot(ref[8].x-ref[9].x,ref[8].y-ref[9].y);
  const cols = 48, rows = 60;
  const points = new Float32Array((cols+1)*(rows+1)*5);
  const weights = new Float32Array((cols+1)*(rows+1)*bones.length);
  const longSleeve = neuralCode.startsWith("jin_");
  for (let row=0;row<=rows;row++) {
    for (let col=0;col<=cols;col++) {
      const index = row*(cols+1)+col;
      const u = col/cols, v = row/rows;
      const x = u*neuralCanvas.width, y = v*neuralCanvas.height;
      points[index*5+3] = u;
      points[index*5+4] = v;
      const offset = index*bones.length;
      // Keep the jacket sides attached to the torso during an arm raise.
      const axis = ((x-ref[9].x)*(ref[8].x-ref[9].x)+(y-ref[9].y)*(ref[8].y-ref[9].y))/(span*span);
      const atSide = Math.max(0, Math.min(1, (.73-Math.abs(axis-.5))*6));
      const below = Math.max(0, Math.min(1,(y-Math.min(ref[0].y,ref[1].y)+.22*span)/(.28*span)));
      const inside = atSide * below;
      const down = Math.max(0,Math.min(1,(y-(ref[0].y+ref[1].y)/2)/(1.45*span)));
      const torsoWeight = .025 + inside*1.8;
      weights[offset] = torsoWeight*(1-down*.78);
      weights[offset+5] = torsoWeight*down*.78;
      for (let k=1;k<=4;k++) {
        if (!longSleeve && k%2===0) continue;
        const [a,b] = bones[k];
        const dx=ref[b].x-ref[a].x, dy=ref[b].y-ref[a].y;
        const t = Math.max(0,Math.min(1,((x-ref[a].x)*dx+(y-ref[a].y)*dy)/(dx*dx+dy*dy+1)));
        const dist2 = (x-ref[a].x-t*dx)**2+(y-ref[a].y-t*dy)**2;
        const nearSleeve = Math.exp(-dist2/(.032*span*span));
        const cuff = k%2===0 ? t : 0;
        weights[offset+k] = nearSleeve * (1-.98*inside*(1-cuff))*(1+3*cuff);
      }
    }
  }
  return {ref,cols,rows,points,weights,span};
}

function boneTransform(ref,live,a,b,span) {
  const dx=ref[b].x-ref[a].x, dy=ref[b].y-ref[a].y;
  const ex=live[b].x-live[a].x, ey=live[b].y-live[a].y;
  const len=Math.hypot(dx,dy), next=Math.hypot(ex,ey);
  if (len<span*.12 || next<span*.12) return null;
  const arm = b >= 2 && b <= 5;
  const zoom = arm ? Math.max(.65, Math.min(1.4,next/len)) : Math.max(.8, Math.min(1.2,next/len));
  const cos=(dx*ex+dy*ey)*zoom/(len*next);
  const sin=(dx*ey-dy*ex)*zoom/(len*next);
  const visibility = Math.min(ref[a].visibility,ref[b].visibility,live[a].visibility,live[b].visibility);
  const pin = arm ? b : a;
  return {cos,sin, tx:live[pin].x-cos*ref[pin].x+sin*ref[pin].y,
    ty:live[pin].y-sin*ref[pin].x-cos*ref[pin].y,
    confidence: Math.max(0,Math.min(1,(visibility-.45)/.35))};
}

function frontView(pose) {
  // Arm and jacket pixels become indistinguishable in profile. Gradually
  // favor the torso transform instead of folding the shirt across itself.
  const width = pose[11].x - pose[12].x;
  const depth = Math.abs(pose[11].z - pose[12].z);
  return Math.max(0,Math.min(1, 2.4*width/Math.max(.01,depth)-.8));
}

function drawNeural(canvas) {
  if (neuralCanvas.hidden || snapshotMode) return;
  if (referencePose && lastPoseAt && performance.now()-lastPoseAt > 220) return;
  const ctx = canvas.getContext("2d");
  const w = neuralCanvas.width, h = neuralCanvas.height;
  const scale = Math.min(canvas.width/w, canvas.height/h);
  const right = (canvas.width+w*scale)/2, top = (canvas.height-h*scale)/2;
  if (referencePose && trackedPose) {
    motionMesh ??= bindGarment(referencePose);
    const {ref,points,weights,cols,rows,span} = motionMesh;
    const live = joints(trackedPose);
    const transforms = bones.map(([a,b])=>boneTransform(ref,live,a,b,span));
    const frontal = Math.min(frontView(referencePose),frontView(trackedPose));
    clothRenderer ??= createClothRenderer();
    if (clothRenderer.render && transforms[0]) {
      for (let i=0,offset=0;i<points.length;i+=5,offset+=bones.length) {
        const x=points[i+3]*w, y=points[i+4]*h;
        let px=0,py=0,sum=0;
        for (let k=0;k<bones.length;k++) {
          const t=transforms[k];
          if (!t) continue;
          const weight=weights[offset+k]*t.confidence;
          px+=weight*(t.cos*x-t.sin*y+t.tx);
          py+=weight*(t.sin*x+t.cos*y+t.ty);
          sum+=weight;
        }
        const torso = transforms[0];
        const armShare = 1-(weights[offset]+weights[offset+5]* (transforms[5]?.confidence ?? 0))/sum;
        const articulation = frontal+(1-frontal)*armShare;
        const baseX = torso.cos*x-torso.sin*y+torso.tx;
        const baseY = torso.sin*x+torso.cos*y+torso.ty;
        points[i]=right-scale*(baseX+articulation*(px/sum-baseX));
        points[i+1]=top+scale*(baseY+articulation*(py/sum-baseY));
      }
      ctx.save();
      ctx.beginPath();
      ctx.rect(right-w*scale,top,w*scale,h*scale);
      ctx.clip();
      const body = live.slice(0,8).flatMap(joint=>[right-scale*joint.x,top+scale*joint.y]);
      const height = Math.hypot(live[0].x-live[6].x,live[0].y-live[6].y);
      clothRenderer.render(ctx,points,cols,rows,neuralCanvas,body,
        scale*Math.max(height*.62,live[8].x-live[9].x));
      ctx.restore();
      return;
    }
  }
  ctx.setTransform(-scale,0,0,scale,right,top);
  ctx.drawImage(neuralCanvas,0,0);
}

function drawOverlay() {
  const canvas=document.querySelector("#garment-overlay");
  if (!canvas) return;
  const pixelWidth = Math.round(canvas.clientWidth*devicePixelRatio);
  const pixelHeight = Math.round(canvas.clientHeight*devicePixelRatio);
  if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
  if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
  const context = canvas.getContext("2d");
  context.setTransform(1,0,0,1,0,0);
  context.globalAlpha = 1;
  context.clearRect(0,0,canvas.width,canvas.height);
  if (neuralCode) return drawNeural(canvas);
  if (!cameraStream || !overlayImage || !document.querySelector("#overlay-enabled").checked) return;
  const width=canvas.width*document.querySelector("#overlay-size").value/100;
  const height=width*overlayImage.height/overlayImage.width;
  const x=canvas.width*document.querySelector("#overlay-x").value/100-width/2;
  const y=canvas.height*document.querySelector("#overlay-y").value/100-height/2;
  const ctx = canvas.getContext("2d");
  ctx.globalAlpha = document.querySelector("#opacity").value/100;
  if (document.querySelector("#auto-fit").checked) {
    if (!shoulders) return;
    const video = document.querySelector("#camera");
    const scale = Math.min(canvas.width/video.videoWidth,canvas.height/video.videoHeight);
    const vw = video.videoWidth*scale, vh = video.videoHeight*scale;
    const [ax,ay,bx,by] = shoulders;
    const project = (x,y) => [(canvas.width-vw)/2+(1-x)*vw,(canvas.height-vh)/2+y*vh];
    const [left,right] = [project(ax,ay),project(bx,by)].sort((a,b)=>a[0]-b[0]);
    const [lx,ly,rx,ry] = garmentSeam;
    const dx = right[0]-left[0], dy = right[1]-left[1];
    const ratio = Math.hypot(dx,dy)/Math.hypot(rx-lx,ry-ly);
    const coverage = Number(document.querySelector("#coverage").value)/100;
    const centerX = (left[0]+right[0])/2;
    const centerY = (left[1]+right[1])/2;
    ctx.translate(centerX,centerY);
    ctx.scale(coverage,coverage);
    ctx.translate(-centerX,-centerY);
    if (trackedPose && garmentMesh && drawMesh(ctx,project,trackedPose,ratio)) {
      return;
    }
    ctx.save();
    ctx.translate(left[0],left[1]);
    ctx.rotate(Math.atan2(dy,dx)-Math.atan2(ry-ly,rx-lx));
    ctx.scale(ratio,ratio);
    ctx.drawImage(overlayImage,-lx,-ly);
    ctx.restore();
  } else ctx.drawImage(overlayImage,x,y,width,height);
}
if (mode==="display") {
  const actionBar = document.querySelector(".camera-heading");
  const captureButton = document.createElement("button");
  captureButton.id = "capture-photo";
  captureButton.textContent = "Capture photo";
  captureButton.disabled = true;
  actionBar.append(captureButton);
  const stage = document.querySelector(".camera-stage");
  if (document.body.dataset.local === "1") {

    const label = document.createElement("label");
    label.style.display = "flex";
    label.append(neuralToggle,engineLabel);
    actionBar.after(label);
    const quality = document.createElement("label");
    quality.style.display = "flex";
    quality.append(syncFit," Match sleeves to camera frame");
    quality.title = "Keeps the garment and body synchronized. Turn off for smoother live tracking.";
    label.after(quality);
    syncFit.onchange = () => {
      neuralCanvas.hidden = true;
      referencePose = motionMesh = null;
      trackShoulders();
    };
    neuralToggle.onchange = chooseRenderer;
    checkModels();
  }
  const fullscreen = document.createElement("button");
  fullscreen.className = "camera-fullscreen";
  fullscreen.textContent = "Full screen";
  fullscreen.setAttribute("aria-pressed", "false");
  stage.append(fullscreen);

  function syncFullscreen() {
    const expanded = document.fullscreenElement === stage || stage.classList.contains("window-view");
    fullscreen.textContent = expanded ? "Exit full screen" : "Full screen";
    fullscreen.setAttribute("aria-pressed", String(expanded));
    const controls = expanded ? stage : actionBar;
    controls.append(button, captureButton);
    requestAnimationFrame(drawOverlay);
  }
  fullscreen.onclick = async () => {
    if (document.fullscreenElement === stage) {
      await document.exitFullscreen();
    } else if (stage.classList.contains("window-view")) {
      stage.classList.remove("window-view");
      syncFullscreen();
    } else {
      try {
        await stage.requestFullscreen();
      } catch {
        // Embedded browsers can restrict native fullscreen.
        stage.classList.add("window-view");
        syncFullscreen();
      }
    }
  };
  document.addEventListener("fullscreenchange", syncFullscreen);
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && stage.classList.contains("window-view")) {
      stage.classList.remove("window-view");
      syncFullscreen();
      fullscreen.focus();
    }
  });
  const captured = document.createElement("img");
  captured.id = "captured-photo";
  captured.alt = "Saved fitting photo";
  captured.hidden = true;
  document.querySelector(".camera-stage").prepend(captured);
  const saved = document.createElement("div");
  saved.id = "saved-photos";
  saved.className = "saved-photos";
  document.querySelector(".camera-panel").append(saved);
  const savedPhotos = JSON.parse(localStorage.getItem("forme-fitting-photos") || "[]");
  function showPhoto(data) { snapshotMode = true; captured.src = data; captured.hidden = false; document.querySelector("#camera").style.opacity = "0"; document.querySelector("#garment-overlay").style.display = "none"; }
  function renderSaved() {
    saved.replaceChildren();
    savedPhotos.forEach((data, index) => {
      const thumb = document.createElement("button"); thumb.className = "saved-photo"; thumb.title = "Use saved fitting photo";
      const image = new Image(); image.src = data; image.alt = "Saved fitting photo"; thumb.append(image);
      thumb.onclick = () => { neuralCanvas.hidden = true; showPhoto(data); };
      const remove = document.createElement("span"); remove.textContent = "×";
      remove.onclick = (event) => { event.stopPropagation(); savedPhotos.splice(index,1); localStorage.setItem("forme-fitting-photos",JSON.stringify(savedPhotos)); renderSaved(); };
      thumb.append(remove); saved.append(thumb);
    });
  }
  renderSaved();
  const button=document.querySelector("#camera-start");
  const message=document.querySelector("#camera-status");
  const automatic = document.querySelector("#auto-fit");
  const fabricControls = document.createElement("div");
  fabricControls.className = "camera-controls";
  fabricControls.innerHTML = '<label><input type="checkbox" id="fabric-motion" checked> Follow shirt movement</label><button id="reset-shirt">Set relaxed pose</button>';
  document.querySelector(".camera-controls").after(fabricControls);
  const fabricToggle = document.querySelector("#fabric-motion");
  const resetShirt = document.querySelector("#reset-shirt");
  fabricToggle.onchange = () => {
    fabricFrame = null;
    resetShirt.disabled = !fabricToggle.checked;
    drawOverlay();
  };
  resetShirt.onclick = () => { fabricFrame = null; };
  function syncControls() {
    document.querySelector("#coverage").disabled = !automatic.checked;
    fabricControls.hidden = !automatic.checked;
    fabricControls.style.display = automatic.checked ? "flex" : "none";
    for (const id of ["overlay-size","overlay-x","overlay-y"]) {
      document.getElementById(id).disabled = automatic.checked;
    }
  }
  syncControls();
  automatic.onchange=()=>{syncControls();message.textContent="";trackShoulders();};
  function setCamera(stream) {
    neuralCanvas.hidden = true;
    cameraStream?.getTracks().forEach(track => track.stop());
    cameraStream = stream;
    snapshotMode = false;
    captured.hidden = true;
    const video = document.querySelector("#camera");
    video.style.opacity = "1";
    video.srcObject = stream;
    document.querySelector("#garment-overlay").style.display = "block";
    document.querySelector("#camera-hint").hidden = Boolean(stream);
    captureButton.disabled = !stream;
    message.textContent = "";
    button.textContent = stream ? "Stop camera" : "Start webcam";
    trackShoulders();
  }
  window.addEventListener("phone-stream", event => {
    if (event.detail || cameraStream?.remotePhone) setCamera(event.detail);
  });
  button.onclick = async () => {
    if (cameraStream) {
      if (cameraStream.remotePhone) window.dispatchEvent(new Event("stop-phone"));
      setCamera(null);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:"user",frameRate:{ideal:30}},audio:false});
      if (cameraStream) stream.getTracks().forEach(track => track.stop());
      else setCamera(stream);
    } catch {
      message.textContent = "Camera unavailable. Check browser permissions and close other camera apps.";
    }
  };
  captureButton.onclick = () => {
    const video = document.querySelector("#camera");
    if (!video.videoWidth) return;
    snapshotMode = false;
    drawOverlay();
    const overlay=document.querySelector("#garment-overlay");
    const photoCanvas = document.createElement("canvas");
    const matched = neuralCode && syncFit.checked && !neuralCanvas.hidden;
    photoCanvas.width=matched ? neuralCanvas.width : overlay.width;
    photoCanvas.height=matched ? neuralCanvas.height : overlay.height;
    const photoContext=photoCanvas.getContext("2d");
    if (matched) {
      photoContext.setTransform(-1,0,0,1,photoCanvas.width,0);
      photoContext.drawImage(neuralCanvas,0,0);
    } else {
    const scale=Math.min(photoCanvas.width/video.videoWidth,photoCanvas.height/video.videoHeight);
    const dw=video.videoWidth*scale, dh=video.videoHeight*scale;
    photoContext.save(); photoContext.translate(photoCanvas.width,0); photoContext.scale(-1,1); photoContext.drawImage(video,(photoCanvas.width-dw)/2,(photoCanvas.height-dh)/2,dw,dh); photoContext.restore();
    photoContext.drawImage(overlay,0,0);
    }
    const data=photoCanvas.toDataURL("image/jpeg",.9); savedPhotos.unshift(data); savedPhotos.splice(5); localStorage.setItem("forme-fitting-photos",JSON.stringify(savedPhotos)); renderSaved(); message.textContent="Photo saved in this browser.";
  };
  document.querySelectorAll(".camera-controls input").forEach(input=>input.addEventListener("input",drawOverlay));
  new ResizeObserver(drawOverlay).observe(stage);
  window.addEventListener("pagehide",()=>cameraStream?.getTracks().forEach(track=>track.stop()));
}

