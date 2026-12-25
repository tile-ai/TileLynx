// Saved output diagnosis is independent of intermediate point filters.
R.resultLabel=s=>({sample_clean:'No anomaly in sample',matched:'Matches reference',mismatch:'Reference differences found',nonfinite_found:'NaN/Inf found',no_nonfinite_found:'No NaN/Inf found (does not establish numeric correctness)',empty:'Empty tensor',unique_cta:'Unique CTA',multiple_ctas:'Multiple CTAs',atomic_contributors:'Atomic contributors',incomplete:'Incomplete',no_observed_writer:'No observed writer',not_collected:'Not collected',not_analyzed:'Not analyzed'})[s]||R.status(s);
R.jumpWriteback=(candidate,tab)=>{
 const p=R.model.points.find(p=>p.key===candidate.point_key);if(!p)return;
 document.getElementById('launch-filter').value=String(p.launch);
 document.getElementById('point-search').value='';
 R.select(p);R.filters={block:R.show(candidate.block)};
 R.irSelection={key:p.key,ids:candidate.ir_source_ids};
 R.tab=tab;R.renderDetail();
 document.getElementById('workspace').scrollIntoView({behavior:'smooth',block:'start'});
};
R.replay=(host,entry)=>{
 const r=entry.result,w=r.writes;
 const labels={exact:'Same anomaly and bits',variant:'Still anomalous, different bits',not_reproduced:'Anomaly not reproduced'};
 const panel=R.el('details');panel.open=true;host.append(panel);
 const warning=w.coverage!=='complete'||r.reproduction!=='exact';
 panel.append(R.el('summary',`Targeted replay · ${R.show(r.coordinates)} · ${labels[r.reproduction]}`,warning?'result-warning':''));
 R.note(panel,`Original ${r.original_bits} · Replay ${r.replay_bits} · ${w.hits} hits · ${R.status(w.coverage)}`);
 R.note(panel,'Candidates describe source write requests in this replay only. They do not establish the original writer, final store order or numerical cause.');
 const verdict=w.coverage==='complete'?R.resultLabel(w.status):'Partial candidates only';
 panel.append(R.el('h4',verdict));
 if(w.candidates.length){
  R.table(panel,[['CTA',c=>c.block],['Source',c=>'L'+c.line],['Operation',c=>c.kind],
   ['Recording thread',c=>R.show(c.thread)+(c.representative?' (CTA representative)':'')],
   ['Visit',c=>c.visit],['Loop coordinates',c=>c.coordinates],['Origin',c=>c.origin],['Extent',c=>c.extent]],
   w.candidates.slice(0,100));
  if(w.candidates.length>100)R.note(panel,'Showing 100 records. The JSON file contains all retained candidates.');
 }
 const link=R.el('a','Download replay evidence summary (JSON)');
 link.href=entry.evidence+'/attribution.json';panel.append(link);
};
R.results=()=>{
 const host=document.getElementById('results'),entries=R.model.locations||[];host.replaceChildren();
 host.append(R.el('h2','Output tensor diagnostics'));
 if(!entries.length){R.note(host,'No output diagnosis attached. Run locate, then use report --location <directory>; repeat the option for multiple diagnoses.');return;}
 const label=R.el('label','Tensor / Launch '),select=R.el('select');select.id='result-selector';
 entries.forEach(e=>{const r=e.result,t=r.target;R.option(select,e.id,`#${Number(e.id)+1} · Launch ${t.launch} · ${t.name} (${t.id}) · ${R.resultLabel(r.outcome)}`);});label.append(select);host.append(label);
 const detail=R.el('div');host.append(detail);
 const draw=()=>{
  detail.replaceChildren();const entry=entries.find(e=>e.id===select.value),r=entry.result,t=r.target;
  const anomalyClass=r.anomalies>0?'result-anomaly':'';
  const stats=R.el('div',undefined,'stats');for(const [text,cls] of [
   [R.resultLabel(r.outcome),anomalyClass],
   [`Shape ${R.show(t.shape)} · ${t.dtype}`,''],
   [`${r.checked_elements??r.elements} / ${r.elements} checked (${r.compare_mode||'full'})`,r.scan_complete===false?'result-warning':''],
   [`${r.anomalies} anomalies found`,anomalyClass],
   [`Original writeback coverage: ${r.writeback_coverage?R.status(r.writeback_coverage.coverage):'Not collected'}`,r.writeback_coverage&&r.writeback_coverage.coverage!=='complete'?'result-warning':'']
  ])stats.append(R.el('span',text,`stat ${cls}`));detail.append(stats);
  for(const replay of entry.replays||[])R.replay(detail,replay);
  const fold=R.el('details');fold.id='result-comparison';
  fold.append(R.el('summary',`${r.mode==='reference'?'Reference comparison details':'Numeric check details'} and CTA attribution · ${r.anomalies} anomalies`,anomalyClass));
  R.resultExpanded??={};fold.open=R.resultExpanded[entry.id]||false;
  fold.ontoggle=()=>{R.resultExpanded[entry.id]=fold.open;};detail.append(fold);
  R.note(fold,`${r.scan_complete===false?'Partial scan. Counts cover only checked elements.':'All elements checked.'} ${r.mode==='reference'?`Compared with saved reference, atol=${r.atol}, rtol=${r.rtol}`:'No reference provided; checking NaN/Inf only'}. Capture status: ${R.status(r.capture_integrity)}. Source writeback associations do not establish the numeric root cause; log order does not identify the last writer. ${(r.writeback_coverage?.reasons||[]).join('; ')}`);
  const downloads=R.el('div',undefined,'result-links');for(const [file,title] of [['errors.jsonl','Recorded anomalies and attribution (JSONL)'],['location.json','Diagnosis summary'],['report.html','Standalone diagnosis']]){const a=R.el('a',title);a.href=`${entry.evidence}/${file}`;downloads.append(a);}fold.append(downloads);
  if(!r.preview.length){R.empty(fold,r.outcome==='empty'?'The output tensor is empty.':'No anomalies among checked elements.');return;}
  R.note(fold,`Showing ${r.preview.length} of ${r.anomalies} recorded anomalies. See JSONL for recorded coordinates. Select a row to inspect candidate writes.`);
  const wrap=R.table(fold,[['Tensor coordinates',e=>e.coordinates],['Actual value',e=>e.actual],['Reference',e=>e.expected],['Absolute error',e=>e.abs_error],['Reason',e=>e.reason],['Writeback attribution',e=>R.resultLabel(e.attribution?.status||'not_analyzed')],['CTA',e=>e.attribution?.ctas]],r.preview);
  wrap.classList.add('result-errors');const writes=R.el('div');writes.id='result-writebacks';fold.append(writes);
  const choose=(error,index)=>{
   wrap.querySelectorAll('tbody tr').forEach((row,i)=>row.classList.toggle('selected-result',i===index));
   writes.replaceChildren();writes.append(R.el('h3',`Candidate writes for element ${R.show(error.coordinates)}`));
   const a=error.attribution;
   if(!a){R.note(writes,'No original writeback capture. Targeted replays, when attached, appear separately above.');return;}
   R.note(writes,`${R.resultLabel(a.status)} · Coverage: ${R.status(a.coverage)}. ${(a.reasons||[]).join('; ')} ${a.candidates.length} frontend-thread requests; multiple requests for one region do not imply repeated physical copies.`);
   if(!a.candidates.length){R.empty(writes,'No candidate writes are available; this does not establish a root cause.');return;}
   let page=0;const rows=R.el('div');writes.append(rows);
   const show=()=>{
    rows.replaceChildren();const slice=a.candidates.slice(page*50,(page+1)*50);
    const table=R.table(rows,[['CTA',c=>c.block],['Source',c=>`L${c.line} · ${c.point}`],['Thread',c=>c.thread],['Visit',c=>c.visit],['Loop coordinates',c=>c.coordinates],['Iteration ordinals',c=>c.ordinals],['Write origin',c=>c.origin],['Region extent',c=>c.extent]],slice);
    table.querySelector('thead tr').append(R.el('th','Related views'));
    table.querySelectorAll('tbody tr').forEach((tr,i)=>{const c=slice[i],td=R.el('td');for(const [tab,title] of [['accesses','Source / Access'],['compiler','IR / CUDA']]){const b=R.el('button',title);b.disabled=!c.point_key;b.onclick=()=>R.jumpWriteback(c,tab);td.append(b);}tr.append(td);});
    const bar=R.el('div',undefined,'pager');for(const [title,step] of [['Previous',-1],['Next',1]]){const b=R.el('button',title);b.disabled=page+step<0||(page+step)*50>=a.candidates.length;b.onclick=()=>{page+=step;show();};bar.append(b);}bar.append(R.el('span',`Page ${page+1} / ${Math.ceil(a.candidates.length/50)}`));rows.append(bar);
   };show();
  };
  wrap.querySelectorAll('tbody tr').forEach((row,i)=>{row.tabIndex=0;row.onclick=()=>choose(r.preview[i],i);row.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose(r.preview[i],i);}};});
  choose(r.preview[0],0);
 };select.onchange=draw;draw();
};
