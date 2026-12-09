// Usage: node tex2svg.js < jobs.json  -> prints JSON {id: svgString}
// jobs.json: [{"id": "...", "tex": "..."}]
const {mathjax} = require('mathjax-full/js/mathjax.js');
const {TeX} = require('mathjax-full/js/input/tex.js');
const {AllPackages} = require('mathjax-full/js/input/tex/AllPackages.js');
const {SVG} = require('mathjax-full/js/output/svg.js');
const {liteAdaptor} = require('mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler} = require('mathjax-full/js/handlers/html.js');
const adaptor = liteAdaptor(); RegisterHTMLHandler(adaptor);
const doc = mathjax.document('', {InputJax: new TeX({packages: AllPackages}), OutputJax: new SVG({fontCache: 'none'})});
let input = ''; process.stdin.on('data', d => input += d).on('end', () => {
  const out = {};
  for (const j of JSON.parse(input)) {
    const node = doc.convert(j.tex, {display: true});
    out[j.id] = adaptor.innerHTML(node); // inner <svg ...>
  }
  process.stdout.write(JSON.stringify(out));
});
