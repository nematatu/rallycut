#!/usr/bin/env python3
"""半自動レビュー画面を作る (画質が悪い固定カメラ前提).

全自動で試合を確定させない。やることは3つだけ:
 1. 60秒ごとのサムネイル列を作る
 2. 境界候補に印を付ける
    - 組成変化: 前後60秒の色分布の距離 (メンバー/配置が替わると動く)
    - 動きと音量のグラフ (補助)
 3. 人がサムネイルをタップして境界を決め、タイトルを付け、
    segments.csv をダウンロード -> tools/split_matches.py cut で切り出す

依存: ffmpeg, numpy のみ。MLなし、ネットワークなし、音声なし。
使い方:
  python3 tools/make_review.py practice.mp4 --out review/
  # review/review.html を開く -> 境界とタイトルを決める -> CSVを保存
  python3 tools/split_matches.py cut practice.mp4 --segments segments.csv --out clips/
"""
import argparse, csv, json, math, subprocess
from pathlib import Path
import numpy as np

def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True)

def duration_of(p):
    out = subprocess.run(["ffprobe","-v","quiet","-show_entries","format=duration",
                          "-of","csv=p=0",str(p)],check=True,capture_output=True,text=True).stdout
    return float(out.strip())

def fmt(t):
    t=int(round(t)); return f"{t//3600:02d}:{(t//60)%60:02d}:{t%60:02d}"

def per_second_signals(p, dur):
    # motion: 2fps, 160x90 gray frame diff -> per second max
    raw = run(["ffmpeg","-v","error","-i",str(p),"-vf","fps=2,scale=160:90,format=gray",
               "-f","rawvideo","-pix_fmt","gray","-"]).stdout
    fb=160*90; n=len(raw)//fb
    motion=np.zeros(int(math.ceil(dur)))
    prev=None
    for i in range(n):
        f=np.frombuffer(raw,dtype=np.uint8,count=fb,offset=i*fb).astype(np.float32)
        if prev is not None:
            s=int(i/2)
            if s<len(motion): motion[s]=max(motion[s], float(np.mean(np.abs(f-prev))))
        prev=f
    # audio rms per second (may be silent / absent)
    r = subprocess.run(["ffmpeg","-v","error","-i",str(p),"-vn","-ac","1","-ar","16000",
               "-f","s16le","-"], capture_output=True)
    raw = r.stdout if r.returncode == 0 else b""
    a=np.frombuffer(raw,dtype=np.int16).astype(np.float32)/32768.0
    audio=np.zeros(int(math.ceil(dur)))
    for s in range(len(audio)):
        seg=a[s*16000:(s+1)*16000]
        if len(seg): audio[s]=float(np.sqrt(np.mean(seg**2)))
    return motion, audio

def composition_change(p, dur):
    """5秒ごとに64x36カラーフレームの平均色ベクトルを取り、
    前後60秒の平均との距離 = 組成変化スコア (時刻は5秒刻み)."""
    W,H,STEP=64,36,5
    raw = run(["ffmpeg","-v","error","-i",str(p),"-vf",f"fps=1/{STEP},scale={W}:{H}",
               "-f","rawvideo","-pix_fmt","rgb24","-"]).stdout
    fb=W*H*3; n=len(raw)//fb
    if n<10: return [], []
    vecs=np.zeros((n,12))
    for i in range(n):
        f=np.frombuffer(raw,dtype=np.uint8,count=fb,offset=i*fb).reshape(H,W,3)
        # 3x4 grid mean color -> captures who is where, coarsely
        for gy in range(3):
            for gx in range(4):
                cell=f[gy*H//3:(gy+1)*H//3, gx*W//4:(gx+1)*W//4]
                vecs[i, (gy*4+gx)] = float(cell.mean())/255.0
    times=[i*STEP for i in range(n)]
    win=60//STEP
    scores=np.zeros(n)
    for i in range(win, n-win):
        scores[i]=float(np.linalg.norm(vecs[i-win:i].mean(axis=0)-vecs[i:i+win].mean(axis=0)))
    return times, scores.tolist()

def pick_candidates(times, scores, dur, top=14, min_gap=120):
    if not scores: return []
    order=np.argsort(scores)[::-1]
    picked=[]
    for idx in order:
        t=times[idx]
        if t<60 or t>dur-60: continue
        if all(abs(t-p)>min_gap for p in picked):
            picked.append(float(t))
        if len(picked)>=top: break
    return sorted(picked)

def make_thumbs(p, out, step=60):
    d=out/"strip"; d.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg","-y","-v","error","-i",str(p),"-vf",f"fps=1/{step},scale=320:-1",
         str(d/"t-%04d.jpg")])
    return sorted(d.glob("t-*.jpg"))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=60, help="サムネイル間隔秒 (既定60)")
    args=ap.parse_args()
    video=Path(args.video); out=Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dur=duration_of(video)
    print(f"duration {fmt(dur)}")
    motion, audio = per_second_signals(video, dur)
    times, scores = composition_change(video, dur)
    cands = pick_candidates(times, scores, dur)
    print(f"境界候補: {[fmt(c) for c in cands]}")
    thumbs = make_thumbs(video, out, args.step)
    thumb_data=[{"t": i*args.step, "label": fmt(i*args.step), "src": f"strip/{f.name}"}
                for i,f in enumerate(thumbs)]
    data={"duration": dur, "candidates": cands, "thumbs": thumb_data,
          "motion": [round(float(x),2) for x in motion],
          "audio": [round(float(x),4) for x in audio]}
    (out/"data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    html = HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    (out/"review.html").write_text(html, encoding="utf-8")
    print(f"保存: {out}/review.html  (サムネイル {len(thumbs)}枚, 候補 {len(cands)}件)")

HTML = r"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>試合区切りの確認</title>
<style>
body{font-family:system-ui,sans-serif;margin:16px;background:var(--bg,#fff);color:#111}
.strip{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
.cell{border:3px solid transparent;border-radius:8px;padding:4px;cursor:pointer;text-align:center}
.cell.boundary{border-color:#d33;background:#ffecec}
.cell img{width:100%;display:block}
.cell small{display:block;margin-top:2px}
.seg{border:1px solid #bbb;border-radius:8px;padding:10px;margin:8px 0}
.seg input{width:70%;font-size:16px;padding:6px}
button{font-size:16px;padding:10px 16px;margin:12px 0}
canvas{width:100%;height:70px;border:1px solid #ccc}
</style></head><body>
<h1>試合区切りの確認</h1>
<p>赤印＝境界候補。サムネイルをタップすると境界を付け外しできます。下に区間とタイトル欄が出ます。最後にCSVを保存してください。音声は含まれません。</p>
<canvas id="graph"></canvas>
<div class="strip" id="strip"></div>
<div id="segs"></div>
<button id="dl">segments.csv をダウンロード</button>
<script>
const D = __DATA__;
const bounds = new Set(D.candidates.map(Math.round));
const cand = new Set(D.candidates.map(Math.round));
const strip = document.getElementById('strip');
function fmt(t){t=Math.round(t);const h=String(Math.floor(t/3600)).padStart(2,'0'),m=String(Math.floor(t/60)%60).padStart(2,'0'),s=String(t%60).padStart(2,'0');return `${h}:${m}:${s}`}
D.thumbs.forEach(th=>{
  const d=document.createElement('div'); d.className='cell'+(bounds.has(th.t)?' boundary':'');
  d.innerHTML=`<img src="${th.src}"><small>${th.label}${cand.has(th.t)?' ・候補':''}</small>`;
  d.onclick=()=>{ bounds.has(th.t)?bounds.delete(th.t):bounds.add(th.t); render(); };
  strip.appendChild(d);
});
const g=document.getElementById('graph').getContext('2d');
function drawGraph(){
  const c=document.getElementById('graph'); c.width=c.clientWidth; c.height=70;
  const mx=Math.max(...D.motion,1);
  g.strokeStyle='#36c'; g.beginPath();
  D.motion.forEach((v,i)=>{const x=i/D.motion.length*c.width, y=68-(v/mx)*60; i?g.lineTo(x,y):g.moveTo(x,y)});
  g.stroke();
  g.strokeStyle='#d33';
  bounds.forEach(t=>{const x=t/D.duration*c.width; g.beginPath(); g.moveTo(x,0); g.lineTo(x,70); g.stroke();});
}
function render(){
  document.querySelectorAll('.cell').forEach((el,i)=>{ el.classList.toggle('boundary', bounds.has(D.thumbs[i].t)); });
  const cuts=[0,...[...bounds].sort((a,b)=>a-b), Math.round(D.duration)];
  const box=document.getElementById('segs'); box.innerHTML='';
  window._segs=[];
  for(let i=0;i<cuts.length-1;i++){
    const s=cuts[i], e=cuts[i+1]; window._segs.push([s,e]);
    const div=document.createElement('div'); div.className='seg';
    div.innerHTML=`<b>${i+1}. ${fmt(s)} – ${fmt(e)}</b> (${Math.floor((e-s)/60)}分)<br>
      <input id="title-${i}" value="試合${i+1} Ａ・Ｂ vs Ｃ・Ｄ"> <label><input type="checkbox" id="keep-${i}" checked> 使う</label>`;
    box.appendChild(div);
  }
  drawGraph();
}
document.getElementById('dl').onclick=()=>{
  let csv='id,start,end,start_sec,end_sec,title,keep\n';
  window._segs.forEach(([s,e],i)=>{
    const title=document.getElementById('title-'+i).value;
    const keep=document.getElementById('keep-'+i).checked?1:0;
    csv+=`${i+1},${fmt(s)},${fmt(e)},${s},${e},"${title.replaceAll('"','""')}",${keep}\n`;
  });
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'})); a.download='segments.csv'; a.click();
};
render();
</script></body></html>"""

if __name__=="__main__":
    main()
