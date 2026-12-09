// Usage: node render.js jobs.json   jobs: [{html, out, w, h, scale, transparent}]
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const jobs = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const b = await chromium.launch();
  for (const j of jobs) {
    const pg = await b.newPage({ viewport: { width: j.w, height: j.h }, deviceScaleFactor: j.scale || 1 });
    await pg.setContent(j.html, { waitUntil: 'load' });
    await pg.evaluate(() => document.fonts.ready);
    await pg.screenshot({ path: j.out, omitBackground: !!j.transparent });
    await pg.close();
  }
  await b.close();
})();
