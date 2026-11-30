"""Live training dashboard: python dashboard.py, then open http://localhost:8765."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
LOG = HERE / 'steam_v2_training.log'
LINE = re.compile(r'(Validation|Test) (\S+)(?: (d=\S+ lr=\S+ l2=\S+ seed=\d+))?: Hit@1 ([\d.]+)%, macro recall ([\d.]+)%, '
                  r'hit_macro_harmonic ([\d.]+)%(?:, epoch (\d+))?')
STAGES = ['Cleaning', 'Train ', 'Feature set', 'Validation logistic', 'Validation mlp', 'Validation xgboost',
          'Validation mf', 'Validation fmc', 'Validation fpmc', 'Selected on validation', 'Test ', '"winner"']

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Steam V2 training</title><style>
body{font:14px -apple-system,system-ui,sans-serif;margin:24px;background:#0f1419;color:#d8dee9}
h1{font-size:20px;margin:0 0 4px}.muted{color:#7d8794}.card{background:#1a2029;border-radius:8px;padding:14px 16px;margin:14px 0}
table{border-collapse:collapse;width:100%}th,td{padding:5px 8px;text-align:right;border-bottom:1px solid #262e3a}
th:first-child,td:first-child,td:nth-child(2){text-align:left}tr.best td{color:#8fd694;font-weight:600}
.bar{display:inline-block;height:8px;background:#5e81ac;border-radius:2px;vertical-align:middle;margin-right:6px}
.stages span{display:inline-block;padding:3px 8px;margin:2px;border-radius:10px;background:#262e3a}
.stages span.done{background:#2f4a36;color:#8fd694}.stages span.now{background:#5e81ac;color:#fff}
pre{white-space:pre-wrap;max-height:220px;overflow:auto;font-size:12px;color:#a3abb7}</style></head><body>
<h1>Steam V2 genre recommender: training</h1><div class="muted" id="status"></div>
<div class="card stages" id="stages"></div>
<div class="card"><b>Validation: best configuration per model</b> <span class="muted">(selection metric: harmonic mean of user Hit@1 and macro recall@1)</span>
<table id="val"></table></div>
<div class="card"><b>Test window</b> <span class="muted">(scored once, after selection)</span><table id="test"></table></div>
<div class="card"><b>Log tail</b><pre id="log"></pre></div>
<script>
const pct=v=>v.toFixed(2)+'%';
function table(el,rows){if(!rows.length){el.innerHTML='<tr><td class=muted>Not reached yet</td></tr>';return}
 const best=Math.max(...rows.map(r=>r.harmonic));
 el.innerHTML='<tr><th>Model</th><th>Config</th><th>Hit@1</th><th>Macro recall@1</th><th>Combined</th></tr>'+
 rows.map(r=>`<tr class="${r.harmonic===best?'best':''}"><td>${r.model}</td><td class=muted>${r.config||''}</td><td>${pct(r.hit)}</td>
 <td>${pct(r.macro)}</td><td><span class=bar style="width:${(r.harmonic/best*120).toFixed(0)}px"></span>${pct(r.harmonic)}</td></tr>`).join('')}
async function tick(){try{const d=await (await fetch('/data')).json();
 document.getElementById('status').textContent=(d.running?'Running':'Not running')+' · elapsed '+(d.elapsed||'n/a')+' · updated '+new Date().toLocaleTimeString();
 document.getElementById('stages').innerHTML=d.stages.map(s=>`<span class="${s.state}">${s.name}</span>`).join('');
 table(document.getElementById('val'),d.validation);table(document.getElementById('test'),d.test);
 document.getElementById('log').textContent=d.tail}catch(e){document.getElementById('status').textContent='Dashboard server unreachable'}}
tick();setInterval(tick,5000);
</script></body></html>"""


def data():
    text = LOG.read_text(errors='replace').replace('\x00', '') if LOG.exists() else ''
    best = {'Validation': {}, 'Test': {}}
    for m in LINE.finditer(text):
        kind, model, config, hit, macro, harmonic, epoch = m.groups()
        row = {'model': model, 'config': (config or '') + (f' epoch {epoch}' if epoch else ''),
               'hit': float(hit), 'macro': float(macro), 'harmonic': float(harmonic)}
        if model not in best[kind] or row['harmonic'] > best[kind][model]['harmonic']:
            best[kind][model] = row
    reached = [any(s in line for line in text.splitlines()) for s in STAGES]
    last = max([i for i, r in enumerate(reached) if r], default=-1)
    names = ['Load + clean', 'Split', 'Features', 'Logistic', 'MLP', 'XGBoost', 'MF-BPR', 'FMC', 'FPMC',
             'Select', 'Test', 'Done']
    stages = [{'name': n, 'state': 'done' if i < last or (i == last and n == 'Done') else 'now' if i == last else ''}
              for i, n in enumerate(names)]
    ps = subprocess.run(['ps', '-axo', 'etime,command'], capture_output=True, text=True).stdout
    proc = [l.split()[0] for l in ps.splitlines() if 'experiments.py --dataset steam_v2' in l and 'Python' in l]
    return {'validation': sorted(best['Validation'].values(), key=lambda r: -r['harmonic']),
            'test': sorted(best['Test'].values(), key=lambda r: -r['harmonic']),
            'stages': stages, 'running': bool(proc), 'elapsed': proc[0] if proc else None,
            'tail': '\n'.join(l[-400:] for l in text.strip().splitlines()[-15:])}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body, kind = (json.dumps(data()).encode(), 'application/json') if self.path == '/data' else (PAGE.encode(), 'text/html')
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', 8765), Handler).serve_forever()
