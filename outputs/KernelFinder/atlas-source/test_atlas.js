// Extract inline scripts, syntax-check all, run derivation in Node and compare with JSON.
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(require('path').join(__dirname, '../kernel-atlas.html'), 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
scripts.forEach((s, i) => new vm.Script(s, { filename: 'inline' + i }));
const ctx = { module: { exports: null } }; vm.createContext(ctx);
vm.runInContext(scripts[0] + '\n' + scripts[1] + '\n;this.Atlas=Atlas;', ctx);
const A = ctx.Atlas;
for (const c of A.cuts) console.log(c.after, 'needs', c.needs.join(','), 'cross', c.crossing, 'shared', c.shared.join(','), c.sharedEl, 'extra', c.extra, 'k1w', c.k1Writes.join(','), 'total-fused', c.total - A.fused.total);
console.log('checks', JSON.stringify(A.checks), 'minOk', A.minOk, JSON.stringify(A.minimum));
console.log('shapes', JSON.stringify(A.shape));
for (const m of A.MODES) for (const r of ['AB|C', 'ABC']) console.log(m, r, A.gain(m, r).map(c => c.gain_pct.toFixed(2)).join(' '));
const be = A.seeds.map((_, i) => { const dw = A.med('reused','AB|C')[i]-A.med('reused','ABC')[i], dc = A.med('after_sweep','AB|C')[i]-A.med('after_sweep','ABC')[i]; return (-dc/(dw-dc)*100).toFixed(1); });
console.log('breakeven', be.join(' '));
if (!A.checks.every(c => c.ok) || !A.minOk) process.exit(1);
console.log('OK, scripts:', scripts.length);
