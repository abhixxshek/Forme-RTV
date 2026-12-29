(() => {
  const endpoint = base + "/signal";
  const mobile = mode === "mobile";
  const button = document.querySelector("#broadcast");
  const preview = document.querySelector("#monitor");
  const message = document.querySelector("#connection");
  let peer;
  let current;
  let closed = false;

  async function send(body) {
    const result = await fetch(endpoint, {
      method: mobile ? "POST" : "PUT",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify(body)
    });
    if (!result.ok) throw Error("Session unavailable");
  }

  function closeStream() {
    peer?.close();
    peer = null;
    if (mobile) {
      preview.srcObject?.getTracks().forEach(track => track.stop());
      preview.srcObject = null;
      preview.hidden = true;
      button.textContent = "Use phone camera";
      message.textContent = "";
    } else {
      window.dispatchEvent(new CustomEvent("phone-stream", {detail:null}));
    }
  }

  function openPeer() {
    const pc = new RTCPeerConnection();
    peer = pc;
    pc.onconnectionstatechange = () => {
      if (pc !== peer) return;
      if (pc.connectionState === "connected" && mobile) message.textContent = "Live on display";
      if (["failed","disconnected"].includes(pc.connectionState)) {
        closeStream();
        if (mobile) message.textContent = "Stream lost. Tap to reconnect.";
      }
    };
    return pc;
  }

  async function description(pc) {
    await pc.setLocalDescription();
    if (pc.iceGatheringState !== "complete") {
      await new Promise(resolve => {
        pc.onicecandidate = e => { if (!e.candidate) resolve(); };
        setTimeout(resolve, 4000);
      });
    }
    if (pc !== peer) throw Error("Stream ended");
    return pc.localDescription;
  }

  if (mobile) {
    button.onclick = async () => {
      button.disabled = true;
      try {
        if (peer) {
          closeStream();
          await send({id:current});
          return;
        }
        const stream = await navigator.mediaDevices.getUserMedia({
          video:{facingMode:"user", width:{ideal:960}, frameRate:{ideal:30}}, audio:false
        });
        preview.srcObject = stream;
        if (closed) return closeStream();
        preview.hidden = false;
        button.textContent = "Stop sharing";
        message.textContent = "Connecting…";
        current = crypto.randomUUID();
        const pc = openPeer();
        stream.getTracks().forEach(track => pc.addTrack(track,stream));
        await send({id:current, offer:await description(pc)});
      } catch {
        closeStream();
        message.textContent = "Check camera permission and Wi-Fi, then retry.";
      } finally {
        button.disabled = closed;
      }
    };
  } else {
    document.querySelector("#disconnect").onclick = async () => {
      const result = await fetch(base + "/end",{method:"POST"});
      if (result.ok || result.status === 410) {
        localStorage.removeItem("forme-fitting-photos");
        location.reload();
      } else statusLine.textContent = "Could not reset. Try again.";
    };
    window.addEventListener("stop-phone", () => {
      closeStream();
      send({id:current,answer:"stop"}).catch(() => {});
    });
  }

  async function poll() {
    if (closed) return;
    try {
      if (mobile && !peer) return;
      const response = await fetch(endpoint,{cache:"no-store"});
      if (response.status === 410) {
        window.dispatchEvent(new Event("unpaired"));
        return;
      }
      if (!response.ok) return;
      const data = await response.json();
      if (mobile) {
        if (data.id !== current || !peer) return;
        if (data.answer === "stop") closeStream();
        else if (data.answer && !peer.remoteDescription) await peer.setRemoteDescription(data.answer);
      } else if (data.id !== current) {
        closeStream();
        current = data.id;
        if (!data.offer) return;
        const pc = openPeer();
        pc.ontrack = event => {
          if (peer !== pc) return;
          const stream = event.streams[0];
          stream.remotePhone = true;
          window.dispatchEvent(new CustomEvent("phone-stream",{detail:stream}));
        };
        await pc.setRemoteDescription(data.offer);
        await send({id:current,answer:await description(pc)});
      }
    } catch {
      if (mobile) message.textContent = "Checking connection…";
      else current = undefined;
    } finally {
      if (!closed) setTimeout(poll, peer?.connectionState === "connected" ? 950 : 450);
    }
  }
  window.addEventListener("unpaired", () => {
    closed = true;
    closeStream();
    if (button) button.disabled = true;
  });
  window.addEventListener("pagehide", closeStream);
  poll();
})();
