R.compiler=(host,p)=>{
 if(p.compile===null){R.empty(host,'This point is not associated with an executed compilation.');return;}
 const options=R.el('div',undefined,'compiler-options'),version=R.el('select'),stage=R.el('select');
 version.setAttribute('aria-label','Compilation version');stage.setAttribute('aria-label','Compilation stage');
 R.option(version,'baseline','Baseline · Uninstrumented');R.option(version,'instrumented','Instrumented · Instrumented');
 for(const [k,l] of [['provenance','Layered tile provenance'],['frontend','Frontend IR'],['device','Final device IR'],['cuda','CUDA'],['settings','Compilation settings']])R.option(stage,k,l);
 options.append(version,stage);host.append(options);const view=R.el('div');host.append(view);
 const draw=()=>{view.replaceChildren();const entry=R.model.compiler.find(c=>c.compile===p.compile&&c.mode===version.value);if(stage.value==='provenance'){R.provenance(view,p,entry?.provenance);return;}view.append(R.el('pre',entry?typeof entry[stage.value]==='string'?entry[stage.value]:JSON.stringify(entry[stage.value],null,2):'Not exported'));};
 version.onchange=stage.onchange=draw;draw();R.note(host,`Compile ${p.compile} · Baseline and instrumented provenance are saved separately.`);
};
R.init();
