import {sampleIndex} from "./flight-scene.js";

export async function seekableVideoURL(url, signal) {
  const response = await fetch(url, {headers: {Range: "bytes=0-0"}, signal});
  if (!response.ok) throw new Error(`Video returned HTTP ${response.status}`);
  if (response.status === 206) {
    await response.body?.cancel();
    return url;
  }
  return URL.createObjectURL(await response.blob());
}

// Index individual source images by exposure time. Decode a bounded look-ahead so
// long flights can start and seek without fetching a whole movie.
export class SourceFrames {
  constructor(canvas, redraw) {
    this.canvas = canvas;
    this.redraw = redraw;
    this.cache = new Map();
  }

  set(source, base) {
    for (const item of this.cache.values()) { item.abort.abort(); item.image?.close(); }
    this.cache.clear();
    this.source = source;
    this.base = base;
    this.shown = -1;
    this.canvas.getContext("2d").clearRect(0,0,this.canvas.width,this.canvas.height);
  }

  status(time) {
    const i = Math.max(0, sampleIndex(this.source.times,time));
    const item = this.cache.get(i);
    if (item?.failed) return "Camera frame unavailable";
    return item?.image ? "" : "Buffering camera";
  }

  draw(time) {
    if (!this.source?.ext) return;
    const i = Math.max(0,sampleIndex(this.source.times,time));
    const end = Math.min(i+10,this.source.times.length);
    for (const [k,item] of this.cache) {
      if (k>=i-2 && k<end) continue;
      item.abort.abort(); item.image?.close(); this.cache.delete(k);
    }
    let inFlight = [...this.cache.values()].filter(item=>item.loading).length;
    for (let k=i;k<end && inFlight<4;k++) {
      if (this.cache.has(k)) continue;
      const item={abort:new AbortController(), loading:true};
      this.cache.set(k,item); inFlight++;
      const file=String(this.source.first+k).padStart(6,"0")+this.source.ext;
      fetch(this.base+"frames/"+file,{signal:item.abort.signal})
        .then(response=>{if (!response.ok) throw Error(file); return response.blob();})
        .then(blob=>createImageBitmap(blob,{resizeWidth:640,resizeQuality:"low"}))
        .then(image=>{if(item.abort.signal.aborted) image.close(); else item.image=image;})
        .catch(()=>{if(!item.abort.signal.aborted) item.failed=true;})
        .finally(()=>{item.loading=false; if(!item.abort.signal.aborted) this.redraw();});
    }
    const item=this.cache.get(i);
    if (!item?.image) {
      if(this.shown!==-1) this.canvas.getContext("2d").clearRect(0,0,this.canvas.width,this.canvas.height);
      this.shown=-1;
      return;
    }
    if(i===this.shown) return;
    this.canvas.width=item.image.width;
    this.canvas.height=item.image.height;
    this.canvas.getContext("2d").drawImage(item.image,0,0);
    this.shown=i;
  }
}

export class KeyframeMap {
  constructor(info,url,signal,redraw) {
    this.info=info; this.url=url; this.signal=signal; this.redraw=redraw;
    this.cache=new Map();
  }
  at(time) {
    const i=sampleIndex(this.info.times,time);
    if(i<0) return null;
    const chunk=Math.floor(i/this.info.chunkSize);
    for(const key of this.cache.keys()) if(Math.abs(key-chunk)>1) this.cache.delete(key);
    for(const k of [chunk,chunk+1]) {
      if(k>=this.info.offsets.length || this.cache.has(k)) continue;
      const entry={};
      this.cache.set(k,entry);
      fetch(new URL(k+".bin",this.url),{signal:this.signal}).then(r=>{
        if(!r.ok) throw Error("Missing keyframe chunk"); return r.arrayBuffer();
      }).then(bytes=>{entry.data=new Float32Array(bytes);this.redraw();})
        .catch(()=>{entry.failed=true;});
    }
    const buf=this.cache.get(chunk)?.data;
    if(!buf) return null;
    const local=i%this.info.chunkSize, offsets=this.info.offsets[chunk];
    return buf.subarray(offsets[local],offsets[local+1]);
  }
}
