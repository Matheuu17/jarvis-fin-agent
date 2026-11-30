'use strict';
const $=id=>document.getElementById(id);
let result=null, applied=null, chatHistory=[],recognition=null, busy=false;
const fmt=formatMarketNumber;
const date=s=>new Intl.DateTimeFormat('es-PE',{day:'2-digit',month:'short',year:'numeric',timeZone:'UTC'}).format(new Date(s+'T12:00:00Z'));
const elem=(tag,text,className)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(className)e.className=className;return e;};
function settings(){return {asset:$('asset').value,window:Number($('window').value),depth:Number($('depth').value),include_lstm:$('neural').checked};}
async function post(path,data){const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),120000);try{const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data),signal:controller.signal});const json=await response.json().catch(()=>({error:'El servidor no devolvió una respuesta válida.'}));if(!response.ok)throw new Error(json.error||'No se pudo completar el cálculo. Reintenta con una configuración menor.');return json;}catch(e){if(e.name==='AbortError')throw new Error('El cálculo está tardando demasiado. Prueba sin LSTM y vuelve a intentarlo.');throw e;}finally{clearTimeout(timer);}}
function showError(message){$('error').textContent=message;$('error').hidden=false;}
async function run(event){event?.preventDefault();if(busy)return;busy=true;const options=settings();$('run').disabled=true;$('run').textContent=options.include_lstm?'Entrenando y comparando…':'Comparando…';$('error').hidden=true;$('status').textContent=options.include_lstm?'Reentrenando LSTM en tres bloques temporales. Puede tardar unos segundos.':'Evaluando tres técnicas con el mismo conjunto de prueba…';$('chart').setAttribute('aria-busy','true');$('export').disabled=true;
try{result=await post('/api/experiment',options);applied=options;render();$('status').textContent=`Comparación terminada: ${result.test_n} predicciones por técnica, en tres bloques temporales.`;$('export').disabled=false;$('invoice-results').replaceChildren();const tr=elem('tr'),td=elem('td','Ejecuta la simulación con esta configuración.');td.colSpan=4;tr.append(td);$('invoice-results').append(tr);$('invoice-status').textContent='Configura una factura para comparar decisiones históricas.';$('invoice-rule').textContent='';}catch(e){showError(e.message);$('status').textContent=result?'Se mantienen los resultados del último experimento completado.':'No se pudo cargar el experimento. Puedes reintentar con «Comparar técnicas».';$('export').disabled=!result;}finally{busy=false;$('run').disabled=false;$('run').innerHTML='Comparar técnicas <span aria-hidden="true">→</span>';$('chart').setAttribute('aria-busy','false');}}
function render(){
 $('snapshot').textContent=`Captura histórica · ${date(result.as_of)}`;$('chart-unit').textContent=result.unit;$('range').textContent=`${result.name} · ${date(result.test_start)} — ${date(result.as_of)}`;$('test-count').textContent=`${result.test_n} predicciones · 3 bloques`;
 const old=$('chart-model').value;$('chart-model').replaceChildren(...result.rows.map(row=>{const option=elem('option',row.name);option.value=row.id;return option;}));$('chart-model').value=result.rows.some(r=>r.id===old)?old:'linear';
 $('results').replaceChildren();for(const row of result.rows){const tr=elem('tr',undefined,row.id===result.winner?'winner':'');const name=elem('td',row.name);if(row.id===result.winner)name.append(elem('span','Menor MAE','winner-label'));tr.append(name,elem('td',fmt(row.mae,result.decimals)),elem('td',fmt(row.rmse,result.decimals)));const improvement=row.improvement_pct;tr.append(elem('td',improvement===null?'No aplica':`${improvement>0?'+':''}${fmt(improvement,1)} %`,improvement>0?'positive':improvement<0?'negative':''),elem('td',`${fmt(row.evaluation_ms,1)} ms`));$('results').append(tr);}
 const winner=result.rows.find(r=>r.id===result.winner);$('verdict').textContent=winner.id==='base'?'En este experimento ganó el último cierre. Las técnicas más complejas no redujeron el error medio. Este resultado también importa.':`${winner.name} obtuvo el menor MAE en este período: ${fmt(winner.mae,result.decimals)} ${result.unit}. La mejora frente a la base fue ${fmt(winner.improvement_pct,1)} %. No garantiza el mismo resultado en otro período.`;
 $('protocol').textContent=result.protocol;$('folds').replaceChildren();result.folds.forEach((fold,i)=>{const tr=elem('tr');tr.append(elem('td',String(i+1)),elem('td',fold.train_end),elem('td',`${fold.test_start} → ${fold.test_end}`),elem('td',String(fold.test_n)));$('folds').append(tr);});
 const source=$('provenance');source.replaceChildren(elem('span',`Fuente: ${result.source.source}. ${result.n} observaciones, desde ${result.source.first_date} hasta ${result.source.last_date}. `));const a=elem('a','Consultar fuente');a.href=result.source.url;a.target='_blank';a.rel='noreferrer';source.append(a);
 $('invoice-section').hidden=result.asset!=='USDPEN';drawChart();
}
function drawChart(){if(!result)return;const row=result.rows.find(r=>r.id===$('chart-model').value)||result.rows[1];const points=$('show-all').checked?result.points:result.points.slice(-80);$('legend-method').textContent=row.name;$('projection-method').textContent=row.name;$('last-close').textContent=fmt(result.last_close,result.decimals);$('next-close').textContent=fmt(row.next_close,result.decimals);$('close-date').textContent=date(result.as_of);
 renderMarketChart($('chart'),result,row,points);$('chart-note').textContent=`Mostrando ${points.length} de ${result.test_n} sesiones de prueba. Cada predicción usa solo el pasado.`;
}
async function setMode(next) {
 const isKambia = next === 'kambia';
 document.body.dataset.mode = next;
 $('market-mode').removeAttribute('aria-current');
 $('kambia-mode').removeAttribute('aria-current');
 $(isKambia ? 'kambia-mode' : 'market-mode').setAttribute('aria-current', 'page');
 $('breadcrumb').textContent = isKambia ? 'Jarvis / KambIA' : 'Jarvis / Mercados';
 $('page-title').textContent = isKambia ? 'Una factura. Distintas decisiones.' : 'Pon a prueba la predicción.';
 $('page-description').textContent = isKambia
  ? 'Explora el dólar/sol y mide cómo una predicción cambia el costo de pagar a un proveedor.'
  : 'Compara técnicas con los mismos datos. Descubre cuánto aportan frente al último cierre.';
 $('asset').value = isKambia ? 'USDPEN' : 'IXIC';
 $('asset').disabled = isKambia;
 await run();
}
for (const mode of ['market', 'kambia']) {
 const link = $(`${mode}-mode`);
 link.addEventListener('click', event => {
  if (busy || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  if (document.body.dataset.mode === mode) return;
  history.pushState(null, '', link.href);
  void setMode(mode);
 });
}
window.addEventListener('popstate', () => {
 if (busy) location.reload();
 else void setMode(location.pathname === '/kambia' ? 'kambia' : 'market');
});
$('experiment-form').addEventListener('submit',run);$('chart-model').addEventListener('change',drawChart);$('show-all').addEventListener('change',drawChart);$('experiment-form').addEventListener('change',()=>{$('status').textContent='Configuración modificada. Pulsa «Comparar técnicas» para aplicar los cambios.';});
$('invoice-form').addEventListener('submit',async e=>{e.preventDefault();if(!result||result.asset!=='USDPEN'||busy)return;$('simulate').disabled=true;$('invoice-status').textContent='Simulando facturas sobre los datos de prueba…';try{const r=await post('/api/invoices',{...applied,amount:Number($('amount').value),deadline:Number($('deadline').value),spread_pct:Number($('spread').value)});$('invoice-results').replaceChildren();for(const row of r.rows){const tr=elem('tr');tr.append(elem('td',row.name),elem('td',fmt(row.mean_cost_pen)),elem('td',fmt(row.mean_savings_pen),row.mean_savings_pen>0?'positive':row.mean_savings_pen<0?'negative':''),elem('td',`${row.wins} / ${row.losses} / ${row.ties}`));$('invoice-results').append(tr);}$('invoice-status').textContent=`${r.count} facturas sin solapamiento · US$ ${fmt(r.amount)} · Plazo: ${r.deadline} sesiones.`;$('invoice-rule').textContent=r.rule;}catch(error){$('invoice-status').textContent=error.message;}finally{$('simulate').disabled=false;}});
$('export').addEventListener('click',async()=>{if(!applied)return;try{const response=await fetch('/api/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(applied)});if(!response.ok)throw new Error('No se pudieron exportar los resultados.');const url=URL.createObjectURL(await response.blob());const a=elem('a');a.href=url;a.download=`jarvis-${result.asset}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(e){showError(e.message);}});
function message(role,text){const box=elem('div',undefined,`message ${role}-message`);box.append(elem('strong',role==='user'?'Tú':'Jarvis'),elem('p',text));$('chat-history').append(box);$('chat-history').scrollTop=$('chat-history').scrollHeight;}
$('chat-form').addEventListener('submit',async e=>{e.preventDefault();const text=$('message').value.trim();if(!text||$('send').disabled)return;$('send').disabled=true;$('chat-status').textContent='Jarvis está consultando los resultados…';message('user',text);try{const data=await post('/api/chat',{message:text,asset:applied?.asset||$('asset').value,method:$('chart-model').value,window:applied?.window||20,depth:applied?.depth||4,history:chatHistory.slice(-6)});message('assistant',data.reply);chatHistory.push({role:'user',content:text},{role:'assistant',content:data.reply});$('message').value='';$('chat-status').textContent=data.notice||'Respuesta completada.';$('assistant-mode').textContent=data.mode==='groq'?'Explicación con Groq':'Resumen calculado localmente';if($('speak').checked&&'speechSynthesis'in window){speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(data.reply);u.lang='es-PE';u.rate=1;$('stop-voice').hidden=false;u.onend=()=>{$('stop-voice').hidden=true;};u.onerror=u.onend;speechSynthesis.speak(u);}}catch(error){$('chat-status').textContent=error.message;}finally{$('send').disabled=false;}});
document.querySelectorAll('[data-prompt]').forEach(button=>button.addEventListener('click',()=>{$('message').value=button.dataset.prompt;$('message').focus();}));$('stop-voice').addEventListener('click',()=>{speechSynthesis.cancel();$('stop-voice').hidden=true;});$('speak').addEventListener('change',()=>{if(!$('speak').checked&&'speechSynthesis'in window){speechSynthesis.cancel();$('stop-voice').hidden=true;}});
const SpeechRecognition=window.SpeechRecognition||window.webkitSpeechRecognition;
if(SpeechRecognition){recognition=new SpeechRecognition();recognition.lang='es-PE';recognition.interimResults=false;recognition.continuous=false;recognition.onresult=e=>{$('message').value=e.results[0][0].transcript;$('message').focus();$('chat-status').textContent='Revisa la transcripción y pulsa «Consultar».';};recognition.onerror=e=>{$('chat-status').textContent=e.error==='not-allowed'?'No se permitió el micrófono. Puedes escribir tu consulta.':'No se pudo transcribir. Reintenta o escribe tu consulta.';};recognition.onend=()=>{$('microphone').setAttribute('aria-pressed','false');$('microphone').textContent='Usar micrófono';};$('microphone').addEventListener('click',()=>{if($('microphone').getAttribute('aria-pressed')==='true'){recognition.stop();return;}try{recognition.start();$('microphone').setAttribute('aria-pressed','true');$('microphone').textContent='Detener escucha';$('chat-status').textContent='Escuchando. Di tu consulta.';}catch(e){$('chat-status').textContent='El micrófono no está disponible. Puedes escribir tu consulta.';}});}else{$('microphone').disabled=true;$('microphone').textContent='Voz no disponible';$('chat-status').textContent='Este navegador no admite dictado. Usa el campo de texto.';}
(async()=>{try{const config=await fetch('/api/config').then(r=>r.json());$('assistant-mode').textContent=config.groq_available?'Groq configurado':'Resumen calculado localmente';if(!config.neural_available){$('neural').disabled=true;$('neural-hint').textContent='Requiere PyTorch en el servidor';}}catch(e){$('assistant-mode').textContent='Conectando con el servidor…';}await setMode(document.body.dataset.mode);})();

let resizeTimer;window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(drawChart,150);});
