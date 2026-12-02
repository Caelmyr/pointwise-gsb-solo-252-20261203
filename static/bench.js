const by = id => document.getElementById(id);
const state = {library:null, source:null, result:null, displayed:null, family:'camera', frame:0, point:null, masked:false, restore:null};
const baseline = 'steps';
const labelFormat = value => value === null || value === undefined ? '—' : typeof value === 'number' ? new Intl.NumberFormat('en',{maximumFractionDigits:4}).format(value) : String(value);

async function request(path, body) {
  const data = body instanceof FormData ? {method:'POST',body} : body === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)};
  const res = await fetch(path,data);
  const content = await res.json();
  if (!res.ok) throw new Error(content.error || 'The original measurement could not be read.');
  return content;
}

function notice(message, failed=false) {
  by('status').textContent = message;
  by('status').classList.toggle('failure',failed);
}

function activate(button, work) {
  return async () => {
    if (button) button.disabled = true;
    try { await work(); }
    catch (error) { notice(error.message,true); }
    finally { if (button) button.disabled = false; }
  };
}

function choices(node, items, selected, placeholder) {
  const entries = [];
  if (placeholder) entries.push(new Option(placeholder,''));
  for (const [key,title] of items) entries.push(new Option(title,key));
  node.replaceChildren(...entries);
  if ([...node.options].some(option => option.value === selected)) node.value = selected;
}

function download(id,path) {
  const node = by(id);
  node.hidden = !path;
  if (path) node.href = path;
  else node.removeAttribute('href');
}

function sourceBase() { return state.source ? `/api/captures/${state.source.id}` : ''; }
function resultBase() { return state.result ? `/api/results/${state.result.id}` : ''; }
function nativeParams(point) {
  return new URLSearchParams({family:state.family,frame:state.frame,column:point[0],row:point[1]});
}

async function refresh(focus) {
  const library = await request('/api/library');
  state.library = library;
  const sourceValue = focus ?? by('capture').value;
  choices(by('sample'),library.samples.map(row=>[row.id,row.title]),by('sample').value || baseline);
  choices(by('capture'),library.captures.map(row=>[row.id,row.title]),sourceValue,'Choose a capture');
  choices(by('operation'),library.operations.map(row=>[row.id,row.name]),by('operation').value || 'absolute');
  choices(by('saved'),library.saved.map(row=>[row.id,row.label || row.operation]),by('saved').value,'Choose a finding');
  await sourceChanged();
}

function operationChanged() {
  const operation = state.library?.operations.find(row=>row.id === by('operation').value);
  by('operationHint').textContent = operation?.description || '';
  by('referenceField').hidden = operation?.second === 'none';
  const oldRepeat = by('repeat').value;
  choices(by('repeat'),(state.library?.captures || []).filter(row=>row.id !== by('capture').value).map(row=>[row.id,row.title]),oldRepeat,
    operation?.second === 'required' ? 'Choose a separate visit' : 'Reference contained in this observation');
  by('measure').disabled = !state.source;
}

function updateSourceFrame() {
  if (!state.source) return;
  const gates = state.source.gates[state.family];
  const gate = gates[state.frame];
  by('clock').textContent = `#${gate.counter}  ·  ${labelFormat(gate.frequency_hz/1e6)} MHz  ·  ${labelFormat(gate.phase_degrees)}°  ·  ${labelFormat((gate.stop_s-gate.start_s)*1000)} ms`;
  const preview = new URLSearchParams({family:state.family,frame:state.frame,mask:state.masked ? '1':'0'});
  const source = by('sourceImage');
  source.src = `${sourceBase()}/preview.png?${preview}`;
  source.setAttribute('width',state.source.shape[1]);
  source.setAttribute('height',state.source.shape[0]);
  by('sourceCursor').hidden = true;
  by('mask').textContent = state.masked ? 'Show original' : 'Show mask';
  const point = state.point || [Math.floor(state.source.shape[1]/2),Math.floor(state.source.shape[0]/2)];
  by('nativePoint').textContent = 'Select a pixel to read its native codes.';
  download('rawData',`${sourceBase()}/plane.npy?${preview}`);
  download('rawTrace',`${sourceBase()}/trace?${nativeParams(point)}&export=csv`);
  download('sourceZip',`${sourceBase()}/original`);
  download('cameraFiles',`${sourceBase()}/camera-files.zip`);
}

async function sourceChanged() {
  const sourceId = by('capture').value;
  if (!sourceId) {
    state.source = null;
    operationChanged();
    return;
  }
  if (state.source?.id !== sourceId) {
    state.source = {...await request(`/api/captures/${sourceId}`),id:sourceId};
    state.family = 'camera';
    state.frame = 0;
    state.masked = false;
    state.point = null;
  }
  by('sourceTag').textContent = state.source.kind;
  choices(by('family'),Object.keys(state.source.gates).map(name=>[name,name[0].toUpperCase()+name.slice(1)]),state.family);
  gateOptions();
  updateSourceFrame();
  operationChanged();
}

function gateOptions() {
  choices(by('gate'),state.source.gates[state.family].map((gate,index)=>[index,`#${gate.counter} · ${labelFormat(gate.phase_degrees)}°`]),String(state.frame));
}

function pointer(event, image, markerId) {
  const nativeWidth = image.naturalWidth;
  const nativeHeight = image.naturalHeight;
  if (!nativeWidth || !nativeHeight) return null;
  const bounds = image.getBoundingClientRect();
  const scale = Math.min(bounds.width/nativeWidth,bounds.height/nativeHeight);
  const insetX = (bounds.width-nativeWidth*scale)/2;
  const insetY = (bounds.height-nativeHeight*scale)/2;
  const x = Math.floor((event.clientX-bounds.left-insetX)/scale);
  const y = Math.floor((event.clientY-bounds.top-insetY)/scale);
  if (x<0 || y<0 || x>=nativeWidth || y>=nativeHeight) return null;
  const marker = by(markerId);
  marker.style.left = `${insetX+(x+.5)*scale}px`;
  marker.style.top = `${insetY+(y+.5)*scale}px`;
  marker.hidden = false;
  return [x,y];
}

function numberMetric(grid,title,value,unit='') {
  const card = document.createElement('div');
  card.className = 'metric';
  const amount = document.createElement('strong');
  amount.textContent = `${labelFormat(value)}${value === null || !unit ? '' : ' '+unit}`;
  const heading = document.createElement('span');
  heading.textContent = title;
  card.append(amount,heading);
  grid.append(card);
}

function renderLayer() {
  const result = state.result?.result;
  const selected = result?.layers.find(one=>one.id === by('layer').value);
  if (!selected) return;
  state.displayed = selected;
  const base = resultBase();
  const photo = by('resultImage');
  photo.src = `${base}/image/${selected.id}`;
  photo.hidden = false;
  photo.setAttribute('width',selected.width);
  photo.setAttribute('height',selected.height);
  by('resultFrame').classList.remove('empty');
  by('measurementEmpty').hidden = true;
  by('resultCursor').hidden = true;
  by('rangePoint').textContent = 'Select a pixel to read the measured value and its support.';
  by('layerMin').textContent = labelFormat(selected.display_min);
  by('layerMax').textContent = `${labelFormat(selected.display_max)} ${selected.unit}`;
  const phase = 'linear-gradient(90deg,#ee7c63,#e1c468,#70c6a4,#5aa6de,#9378df,#c9615e)';
  const signed = 'linear-gradient(90deg,#0d6990,#41b9cf,#e0edf2,#ed8f6c,#a32e50)';
  const numeric = 'linear-gradient(90deg,#182338,#315479,#6ca9aa,#d8f4da)';
  by('legend').style.background = selected.palette==='phase' ? phase : selected.palette==='diverging' ? signed : numeric;
  download('grid',`${base}/pixels/${selected.id}`);
  const metricLayers = ['absolute-range','first-range','repeat-range','slant'];
  download('xyz',metricLayers.includes(selected.id) ? `${base}/metric/${selected.id}` : '');
  const metrics = by('metrics');
  metrics.replaceChildren();
  const primary = result.summary.primary_metric;
  if (primary) numberMetric(metrics,primary.label,primary.value,primary.unit);
  numberMetric(metrics,'Measured layer pixels',selected.pixels_supported,'px');
  numberMetric(metrics,'Layer median',selected.statistics.median,selected.unit);
}

function loadResult(data) {
  state.result = data;
  const current = data.result;
  by('resultTitle').textContent = current.summary.title;
  by('receiptTitle').textContent = data.status === 'saved' ? (data.label || 'Saved finding') : 'Unsaved measurement from original gates';
  by('receipt').hidden = false;
  by('json').textContent = JSON.stringify(current.summary,null,2);
  by('layer').disabled = false;
  choices(by('layer'),current.layers.map(layer=>[layer.id,layer.title]),'');
  by('save').disabled = data.status === 'saved';
  by('reproduce').disabled = false;
  download('report',`${resultBase()}/report.csv`);
  download('values',`${resultBase()}/values.zip`);
  download('evidence',data.status === 'saved' ? `${resultBase()}/evidence.zip` : '');
  renderLayer();
}

function readSettings() {
  let values;
  try { values = JSON.parse(by('settings').value); }
  catch (_) { throw new Error('Measurement settings must be valid JSON.'); }
  if (!values || Array.isArray(values) || typeof values !== 'object') throw new Error('Measurement settings need a JSON object.');
  if (state.point && !('point' in values)) values.point = state.point;
  if (by('operation').value === 'original') {
    values.family ??= state.family;
    values.frame ??= state.frame;
  }
  return values;
}

by('load').onclick = activate(by('load'),async () => {
  const res = await request('/api/samples',{id:by('sample').value});
  await refresh(res.capture.id);
  notice(`${res.capture.title} opened from the local original gate stack.`);
});
by('import').onchange = activate(null,async () => {
  const chosen = by('import').files[0];
  if (!chosen) return;
  const data = new FormData();
  data.append('file',chosen);
  const res = await request('/api/captures',data);
  await refresh(res.capture.id);
  notice(`${res.capture.title} retained with its original bytes.`);
  by('import').value='';
});
by('cameraImport').onchange = activate(null,async()=>{
  const file=by('cameraImport').files[0];
  if (!file) return;
  const data=new FormData();
  data.append('file',file);
  const response=await request('/api/intake/import',data);
  await refresh(response.capture.id);
  by('cameraImport').value='';
  notice(`${response.receipt.decoded_originals.length} gate photographs imported with original encoded bytes.`);
});
by('capture').onchange=activate(null,sourceChanged);
by('operation').onchange=operationChanged;
by('family').onchange=()=>{state.family=by('family').value; state.frame=0; gateOptions(); updateSourceFrame();};
by('gate').onchange=()=>{state.frame=Number(by('gate').value); updateSourceFrame();};
by('mask').onclick=()=>{state.masked=!state.masked; updateSourceFrame();};
by('layer').onchange=renderLayer;
by('sourceImage').onclick=async event=>{
  if (!state.source) return;
  const point = pointer(event,by('sourceImage'),'sourceCursor');
  if (!point) return;
  state.point=point;
  await activate(null,async ()=>{
    const datum = await request(`${sourceBase()}/point?${nativeParams(point)}`);
    const value = datum.raw_adu ?? datum.adu ?? datum.raw;
    by('nativePoint').textContent=`(${point.join(', ')})  ·  ${labelFormat(value)} ADU · ${datum.camera_support ? 'original observed':'check original support'}`;
    download('rawTrace',`${sourceBase()}/trace?${nativeParams(point)}&export=csv`);
  })();
};
by('resultImage').onclick=async event=>{
  const point=pointer(event,by('resultImage'),'resultCursor');
  if (!point || !state.displayed) return;
  await activate(null,async ()=>{
    const value=await request(`${resultBase()}/point/${state.displayed.id}?column=${point[0]}&row=${point[1]}`);
    by('rangePoint').textContent=`(${point.join(', ')})  ·  ${value.value===null ? value.reasons.join(' · ') : `${labelFormat(value.value)} ${value.unit}`}`;
    if (!by('xyz').hidden && value.value!==null) {
      const ray=await request(`${resultBase()}/ray/${state.displayed.id}`,{point});
      by('rangePoint').textContent+=`  ·  XYZ ${ray.cartesian_xyz_m.map(labelFormat).join(', ')} m`;
    }
  })();
};
by('measure').onclick=activate(by('measure'),async()=>{
  if (!state.source) throw new Error('Open an optical acquisition first.');
  const payload={operation:by('operation').value,capture_id:state.source.id,options:readSettings()};
  if (!by('referenceField').hidden && by('repeat').value) payload.repeat_capture_id=by('repeat').value;
  notice('Reading original gates and computing the selected measurement…');
  loadResult(await request('/api/measure',payload));
  notice('Measurement complete. The image and record refer to the selected native originals.');
});
by('save').onclick=activate(null,async()=>{
  if (state.result.status === 'saved') return;
  const label=`${state.result.result.summary.title} · ${state.source?.title || 'saved observation'}`;
  const data=await request(`${resultBase()}/save`,{label:label.slice(0,95)});
  loadResult(data);
  await refresh(by('capture').value);
  by('saved').value=data.id;
  notice('Finding saved with its original gate data and numerical layers.');
});
by('reproduce').onclick=activate(by('reproduce'),async()=>{
  const data=await request(`${resultBase()}/reproduce`,{});
  notice(data.ok ? 'Reproduced the same measurement report and numerical layers.' : `Reproduction status · ${JSON.stringify(data)}`);
});
by('reopen').onclick=activate(by('reopen'),async()=>{
  if (!by('saved').value) throw new Error('Choose a saved finding first.');
  const result=await request(`/api/results/${by('saved').value}`);
  await refresh(result.capture_id);
  by('operation').value=result.operation;
  operationChanged();
  by('repeat').value=result.repeat_capture_id || '';
  by('settings').value=JSON.stringify(result.result.options,null,2);
  loadResult(result);
  notice('Reopened a frozen finding and its original observation.');
});
by('exchange').onchange=activate(null,async()=>{
  const chosen=by('exchange').files[0];
  if (!chosen) return;
  const data=new FormData();
  data.append('file',chosen);
  const result=await request('/api/exchange/inspect',data);
  state.restore=chosen;
  by('restore').disabled=false;
  notice(`Evidence originals checked · ${result.capture_titles.join(', ')}`);
});
by('restore').onclick=activate(by('restore'),async()=>{
  if (!state.restore) throw new Error('Inspect an evidence archive first.');
  const data=new FormData();
  data.append('file',state.restore);
  const saved=await request('/api/exchange/restore',data);
  await refresh(saved.result.capture_id);
  by('saved').value=saved.result.id;
  loadResult(await request(`/api/results/${saved.result.id}`));
  notice('Verified evidence restored and opened.');
});
activate(null,()=>refresh())();
