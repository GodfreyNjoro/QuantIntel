"use strict";
const $ = id => document.getElementById(id);
const tasks = {
  persistence: ["Range persistence", "No recorded high or low outside the frozen range."],
  breakout: ["Close breakout", "At least one completed close outside the frozen range."],
  direction: ["Conditional direction", "Upward first close break, conditional on a breakout."]
};
const dash = "—";
let state = null, bars = 120, hover = null, received = 0, fetching = false, connected = false, modelRenderKey = "";
const fmt = (v, digits = 2) => typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : dash;
const pct = v => typeof v === "number" && Number.isFinite(v) ? (100 * v).toFixed(1) + "%" : dash;
const price = v => fmt(v, state?.symbol?.includes("JPY") ? 3 : 5);
const utc = v => v ? new Date(v).toISOString().slice(0, 16).replace("T", " ") + " UTC" : dash;
const timeOnly = v => v ? new Date(v).toISOString().slice(11,16) + " UTC" : dash;
const pretty = value => value ? String(value).replaceAll("_"," ").replace(/^./, x => x.toUpperCase()) : dash;
function put(id, value) { $(id).textContent = value ?? dash; }
function pill(id, label, kind = "neutral") { const e = $(id); e.textContent = label; e.className = "pill " + kind; }
function node(tag, cls, value) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (value !== undefined) n.textContent = value;
  return n;
}
function detail(label, value) {
  const line = node("div", "detail");
  line.append(node("span", "", label), node("strong", "", value));
  return line;
}
function progress(label, fraction, description) {
  const wrap = node("div");
  const info = node("div","progress-info");
  info.append(node("span","",label),node("strong","",description));
  const bar = node("progress");
  bar.max = 1; bar.value = typeof fraction === "number" ? Math.max(0, Math.min(1,fraction)) : 0;
  bar.setAttribute("aria-label", label);
  wrap.append(info,bar);
  return wrap;
}
function viewState() {
  if (!state) return {};
  const elapsed = performance.now() - received;
  const serverNow = Date.parse(state.served_at || state.as_of) + elapsed;
  const slot = Math.floor(serverNow / 300000) * 300000;
  const close = Date.parse(state.data?.latest_close);
  const age = (serverNow - close) / 1000;
  const current = connected && elapsed <= 20000 && state.data?.ready && close === slot && age >= 0 && age <= 120;
  return {current, age, serverNow};
}
function renderModels() {
  const {current} = viewState();
  const grid = $("model-grid");
  grid.replaceChildren();
  for (const [key, [title, definition]] of Object.entries(tasks)) {
    const m = state?.tasks?.[key] || {};
    const dev = state?.development?.[key] || {};
    const p = current ? m.probability : null;
    const card = node("article", "panel");
    const titleRow = node("div","model-title");
    titleRow.append(node("h3","",title),node("span","pill "+(p != null ? "good":"warn"),p != null ? "RESEARCH":"WAIT"));
    card.append(titleRow,node("p","",m.algorithm ? pretty(m.algorithm)+" · "+m.minutes+" minutes" : "No verified model"),
      node("div","probability "+(p == null ? "wait":""), p != null ? pct(p) : "—"),
      node("p","",definition),
      node("p","model-reason",(!current && m.probability!=null) ? "Current decision window expired" : m.reason || "Waiting for a frozen model snapshot"));
    if (p != null) card.append(detail("Decision / expiry", timeOnly(m.decision_at)+" / "+timeOnly(m.horizon_end)));
    const meta = node("div","model-meta");
    meta.append(node("span","","Development accuracy"),node("strong","",pct(dev.accuracy)));
    const meta2 = node("div","model-meta");
    meta2.append(node("span","","Development log-loss skill"),node("strong","",pct(dev.skill)));
    card.append(node("div","line"),meta,meta2);
    grid.append(card);
  }
  put("coherence-note", state?.coherent === false ?
    "WAIT: inconsistent same-horizon probability pair withheld. No probability rescaling has been applied." :
    "Independent estimates only, not trading signals or platform settlement probabilities. A probability is displayed only for a fresh eligible event.");
}
function renderForward() {
  const grid = $("forward-grid"); grid.replaceChildren();
  for (const key of Object.keys(tasks)) {
    const m = state?.tasks?.[key];
    if (!m?.forward_start) continue;
    const card = node("article","panel forward-card");
    const title = node("div","model-title");
    const label = pretty(m.forward_state);
    title.append(node("h3","",tasks[key][0]),node("span","pill neutral",label));
    const verified = m.artifact_verified && m.history_verified;
    card.append(title,detail("Start",utc(m.forward_start)),detail("End (exclusive)",utc(m.forward_end)),
      detail("Lock integrity",verified ? "Verified" : "Unverified"),
      progress("Calendar time elapsed",m.elapsed_fraction,pct(m.elapsed_fraction)),
      progress("Forward candle coverage",m.coverage?.coverage_fraction,pct(m.coverage?.coverage_fraction)),
      detail("Valid / expected bars",String(m.coverage?.observed ?? dash)+" / "+String(m.coverage?.expected ?? dash)),
      detail("Minimum coverage",pct(m.minimum_coverage)));
    const drift = m.drift;
    if (drift) {
      card.append(node("div","line"), detail("Max model-feature PSI",fmt(drift.max_model_psi,3)),
        detail("Flagged model inputs",String(drift.flagged_model_features.length)),
        detail("Raw range-width PSI",fmt(drift.raw_width_psi,3)),
        node("p","drift","Feature shift only; not a measure of prediction accuracy. "+(drift.flagged_model_features.length ? drift.flagged_model_features.join(", ") : "No model-input PSI flags.")));
    } else {
      card.append(node("p","drift","Drift monitoring requires at least 100 sampled events. Observed: "+String(m.drift_events ?? 0)+"."));
    }
    grid.append(card);
  }
  if (!grid.children.length) {
    const card = node("article","panel");
    card.append(node("h3","","No verified forward lock"),node("p","","Select the original trusted Phase 7.5 run when starting the dashboard. Unavailable or incompatible locks cannot produce estimates."));
    grid.append(card);
  }
}
function updateStatus() {
  const s = state || {}, data = s.data || {}, market = s.market || {};
  const {current,age,serverNow} = viewState();
  const research = current && Object.values(s.tasks || {}).some(x => x.probability != null);
  put("state",research ? "RESEARCH" : "WAIT");
  $("state").style.color = research ? "#53d7bf" : "#efbc78";
  put("state-note", !connected ? "Dashboard connection unavailable" : (research ? "Current eligible research event" : (s.status === "RESEARCH" && !current ? "Current decision window expired" : s.reason || "Waiting for snapshot")));
  put("updated",s.as_of ? "Snapshot "+timeOnly(s.as_of) : "Waiting for snapshot");
  put("age",Number.isFinite(age) ? Math.max(0,Math.round(age))+" s" : dash);
  const candleCurrent = connected && performance.now()-received <= 20000 && data.fresh && Number.isFinite(age) && age >= 0 && age <= 120 &&
    Date.parse(data.latest_close) === Math.floor(serverNow/300000)*300000;
  put("fresh", candleCurrent ? "Yes" : "No");
  pill("connection", connected ? (candleCurrent ? "Fresh feed" : "Feed waiting") : "Disconnected", connected ? (candleCurrent ? "good" : "warn") : "bad");
  // Keep the last market observation labeled by its timestamp, even if stale.
  put("regime",pretty(market.regime));
  put("regime-note",market.ready ? (market.sampled ? "Latest bar sampled" : market.eligible ? "Cooldown / eligibility wait" : "Not a consolidation event") : "Waiting for feature history");
  put("quality", candleCurrent ? (data.quality_ready ? "Ready" : "Not ready") : "Waiting");
  put("quality-time",timeOnly(data.quality_observed));
  put("latest-consistency",data.latest_candle_matches_stored==null ? dash : data.latest_candle_matches_stored ? "Matches stored" : "Conflict");
  put("prior-revisions",data.prior_revisions ?? dash);
  const gate = data.quality_gate_reason;
  put("quality-reason",gate==="prior_revisions_preserved" ? "Older revisions logged; original candles preserved." :
    gate==="consistent" ? "Batch matches immutable observations." :
    gate ? pretty(gate) : "No revision-aware report yet.");
  put("session",data.market_open===undefined ? dash : data.market_open ? "Open" : "Closed");
  const key = [s.as_of, s.served_at, current, connected].join("|");
  if (key !== modelRenderKey) { modelRenderKey = key; renderModels(); }
}
function renderLedger() {
  const ledger = state?.prospective || {}, capture = ledger.capture || {}, recovery = ledger.recovery || {};
  const groups = ledger.groups || [], recent = ledger.recent || [];
  const label = ledger.error ? "Ledger unavailable" : state?.record_enabled ? (capture.active ? "Recorder active" : "Waiting for heartbeat") : "Recorder off";
  pill("capture-status",label,ledger.error ? "bad" : state?.record_enabled && capture.active ? "good" : "neutral");
  put("published-count",ledger.published == null ? dash : String(ledger.published));
  const taskList = $("published-tasks");taskList.replaceChildren();
  for(const group of groups) taskList.append(detail(tasks[group.task]?.[0] || group.task,String(group.published)));
  put("capture-time",utc(capture.observed_at));
  put("capture-note",ledger.error ? "Check the Phase 7.7 migration and database connection." :
      capture.reason || "Start with --record to capture current events.");
  put("recovered-count",ledger.recovery_today?.inserted == null ? dash : String(ledger.recovery_today.inserted));
  put("recovery-windows",ledger.recovery_today?.windows == null ? dash : String(ledger.recovery_today.windows));
  put("recovery-status",recovery.status ? pretty(recovery.status)+" · "+timeOnly(recovery.attempted_at) : dash);
  const body=$("ledger-rows");body.replaceChildren();
  for(const item of recent){
    const row=node("tr");
    for(const value of [utc(item.decision_at),utc(item.published_at),tasks[item.task]?.[0]||item.task,item.minutes+" min",pct(item.probability)])
      row.append(node("td","",value));
    body.append(row);
  }
  $("ledger-empty").hidden=recent.length>0;
  put("ledger-empty",ledger.error ? "Ledger unavailable." : "No eligible estimates recorded yet. WAIT is expected until a qualifying event.");
  const results=$("ledger-results");results.replaceChildren();
  for(const group of groups.filter(g=>g.mature)){
    const section=node("div","notice");
    section.append(node("h3","", (tasks[group.task]?.[0]||group.task)+" · post-end published-only results"));
    section.append(detail("Resolved / recorded",group.resolved+" / "+group.published));
    if(group.metrics){
      section.append(detail("Accuracy",pct(group.metrics.model.accuracy)),detail("Log-loss skill",pct(group.metrics.log_loss_skill)),
        detail("Scored samples",String(group.metrics.scored_rows)),
        node("p","helper",group.metrics.minimum_support_met ?
          "Descriptive results only; separate Phase 7.5 formal evaluation is required." :
          "Insufficient descriptive sample support; do not infer validation success."));
    } else section.append(node("p","helper","Run the explicit post-end settlement command to score complete paths."));
    results.append(section);
  }
  const alerts=$("operational-alerts");alerts.replaceChildren();
  for(const a of (state?.alerts||[])) alerts.append(node("div","",a));
  if(!alerts.children.length) alerts.textContent=state ? "No operational alerts in latest snapshot." : "Waiting for data health snapshot.";
}
function render() {
  const s = state || {}, m = s.market || {}, d = s.data || {}, b = s.budget || {};
  put("pair",s.symbol || dash);
  const last = s.candles?.at(-1);
  put("price",price(last?.close)); put("price-time", d.latest_close ? utc(d.latest_close) : "No candle received");
  put("resistance",price(m.resistance)); put("support",price(m.support));
  put("adx",fmt(m.adx,1)); put("rsi",fmt(m.rsi,1)); put("compression",fmt(m.compression,2));
  put("event-time",timeOnly(m.last_event?.decision_at)); put("cooldown",timeOnly(m.last_event?.next_eligible_at));
  const marker = $("location-marker");
  marker.hidden = !(m.resistance>m.support && m.close!=null);
  if (!marker.hidden) marker.style.left = Math.max(0,Math.min(100,100*(m.close-m.support)/(m.resistance-m.support)))+"%";
  put("range-note",m.ready ? "Rolling context only. Event boundaries freeze at the sampled decision." : "Waiting for complete contiguous history.");
  put("run-name",s.run || "No run selected");
  put("daily",b.daily_limit!=null ? b.daily_used+" / "+b.daily_limit : dash);
  $("daily-bar").max=b.daily_limit || 800; $("daily-bar").value=b.daily_used || 0;
  put("minute",b.minute_limit!=null ? b.rolling_used+" / "+b.minute_limit : dash);
  $("minute-bar").max=b.minute_limit || 8; $("minute-bar").value=b.rolling_used || 0;
  put("reset",utc(b.reset_at)); put("blocked",b.blocked===undefined ? dash : b.blocked ? "Provider blocked" : b.daily_used>=b.daily_limit ? "Exhausted" : "Not blocked");
  put("rate-cooldown", b.cooldown_until ? utc(b.cooldown_until) : b.rolling_used==null ? dash : "None");
  renderForward(); renderLedger(); updateStatus(); draw();
}
const canvas = $("candles");
const ctx = canvas.getContext("2d");
function draw() {
  const rect = canvas.getBoundingClientRect();
  const w = rect.width, h = rect.height, scale = window.devicePixelRatio || 1;
  if (!w || !h) return;
  canvas.width = Math.round(w*scale); canvas.height = Math.round(h*scale);
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,w,h);
  const data = (state?.candles || []).slice(-bars);
  $("chart-empty").hidden = data.length>0;
  if (!data.length) {put("ohlc","No completed OHLC candles available");return;}
  // Equal-width observed bars preserve readability across weekends. Mark every
  // discontinuity; never interpolate missing periods or draw artificial candles.
  const left=7, right=76, top=14, bottom=27, width=Math.max(1,w-left-right), height=h-top-bottom;
  const m=state.market || {};
  const lows=data.map(d=>d.low), highs=data.map(d=>d.high);
  if (m.support!=null && m.resistance!=null) {lows.push(m.support);highs.push(m.resistance);}
  const min=Math.min(...lows), max=Math.max(...highs), pad=Math.max((max-min)*.09,Math.abs(max)*.00001);
  const y0=min-pad, y1=max+pad, step=width/data.length;
  const y=v=>top+(y1-v)/(y1-y0)*height, x=i=>left+(i+.5)*step;
  ctx.font="11px Segoe UI, sans-serif"; ctx.textAlign="left"; ctx.textBaseline="middle";
  for(let i=0;i<=5;i++){
    const value=y1-(y1-y0)*i/5, yy=y(value);
    ctx.strokeStyle="#293648";ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(left+width,yy);ctx.stroke();
    ctx.fillStyle="#99acc1";ctx.fillText(price(value),left+width+8,yy);
  }
  if(m.support!=null && m.resistance!=null){
    const start=x(Math.max(0,data.length-24))-step/2;
    ctx.fillStyle="rgba(90,153,240,.09)";ctx.fillRect(start,y(m.resistance),left+width-start,y(m.support)-y(m.resistance));
    ctx.setLineDash([5,4]);ctx.strokeStyle="#75a9f8";
    for(const v of [m.support,m.resistance]){ctx.beginPath();ctx.moveTo(start,y(v));ctx.lineTo(left+width,y(v));ctx.stroke();}
    ctx.setLineDash([]);
  }
  const bodyWidth=Math.max(1,Math.min(9,step*.64));
  data.forEach((d,i)=>{
    if(i>0 && Date.parse(d.time)-Date.parse(data[i-1].time)>300000){
      ctx.strokeStyle="#e5b372";ctx.setLineDash([2,4]);ctx.beginPath();ctx.moveTo(x(i)-step/2,top);ctx.lineTo(x(i)-step/2,top+height);ctx.stroke();ctx.setLineDash([]);
    }
    ctx.strokeStyle=ctx.fillStyle=d.close>=d.open?"#53cba4":"#eb7889";
    ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x(i),y(d.high));ctx.lineTo(x(i),y(d.low));ctx.stroke();
    ctx.fillRect(x(i)-bodyWidth/2,Math.min(y(d.open),y(d.close)),bodyWidth,Math.max(1,Math.abs(y(d.open)-y(d.close))));
  });
  ctx.textAlign="center";ctx.fillStyle="#99acc1";
  const labels=Math.max(2,Math.min(5,Math.floor(width/95)));
  for(let i=0;i<labels;i++){
    const idx=Math.round((data.length-1)*i/(labels-1));
    const label=new Date(data[idx].time).toISOString().slice(5,16).replace("T"," ");
    ctx.fillText(label,Math.min(left+width-34,Math.max(left+34,x(idx))),h-13);
  }
  const index=hover==null?data.length-1:Math.max(0,Math.min(data.length-1,Math.floor((hover-left)/step)));
  const d=data[index];
  if(hover!=null){ctx.strokeStyle="#90abc6";ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(x(index),top);ctx.lineTo(x(index),top+height);ctx.stroke();ctx.setLineDash([]);}
  put("ohlc",utc(d.time)+" · O "+price(d.open)+"  H "+price(d.high)+"  L "+price(d.low)+"  C "+price(d.close));
  put("chart-note",data.length+" observed candles · UTC · gaps marked with dotted amber lines");
  canvas.setAttribute("aria-label","Completed five-minute OHLC chart: "+data.length+" observed candles; latest close "+price(data.at(-1).close));
}
canvas.addEventListener("pointermove",e=>{hover=e.clientX-canvas.getBoundingClientRect().left;draw();});
canvas.addEventListener("pointerleave",()=>{hover=null;draw();});
new ResizeObserver(draw).observe(canvas);
document.querySelectorAll("[data-bars]").forEach(button=>{
  button.setAttribute("aria-pressed",String(button.classList.contains("selected")));
  button.addEventListener("click",()=>{bars=Number(button.dataset.bars);hover=null;
    document.querySelectorAll("[data-bars]").forEach(b=>{b.classList.toggle("selected",b===button);b.setAttribute("aria-pressed",String(b===button));});draw();});
});
document.querySelectorAll(".nav-link").forEach(link=>link.addEventListener("click",()=>{
  document.querySelectorAll(".nav-link").forEach(x=>x.classList.toggle("active",x===link));
}));
async function refresh(){
  if(fetching)return;
  fetching=true;
  $("refresh").disabled=true;
  try{
    const response=await fetch("/api/snapshot",{cache:"no-store",signal:AbortSignal.timeout(5000)});
    if(!response.ok)throw Error("Unavailable");
    state=await response.json();received=performance.now();connected=true;
    render();
  }catch(_error){
    connected=false;updateStatus();
  }finally{fetching=false;$("refresh").disabled=false;}
}
$("refresh").addEventListener("click",refresh);
render();refresh();
setInterval(refresh,10000);
setInterval(updateStatus,1000);
