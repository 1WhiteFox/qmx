import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const htmlPath = path.resolve(__dirname, '../apps/qmx-server/webui.html');
const html = fs.readFileSync(htmlPath, 'utf8');

const startMarker = '/* Markdown & <think> */';
const endMarker = '/* Health & Runtime Config */';
const startIdx = html.indexOf(startMarker);
const endIdx = html.indexOf(endMarker);
assert.ok(startIdx !== -1 && endIdx > startIdx, 'Could not locate Markdown block in webui.html');

const mdCode = `
const CUR_MARK = '\\uE000';
${html.slice(startIdx, endIdx)}
globalThis.__exports = { esc, splitThink, splitStableMdBlocks, renderMd };
`;

const sandbox = {};
vm.runInNewContext(mdCode, sandbox);
const { esc, splitThink, splitStableMdBlocks, renderMd } = sandbox.__exports;
assert.equal(typeof esc, 'function');
assert.equal(typeof splitThink, 'function');
assert.equal(typeof splitStableMdBlocks, 'function');
assert.equal(typeof renderMd, 'function');

function countTags(str, tag) {
  const open = (str.match(new RegExp(`<${tag}(?:\\s[^>]*)?>`, 'g')) || []).length;
  const close = (str.match(new RegExp(`</${tag}>`, 'g')) || []).length;
  return { open, close };
}

// 1. Standard GFM table
{
  const md = [
    '| Model | Quant | Speed |',
    '| :--- | :---: | ---: |',
    '| QMX | Q4 | 191 t/s |',
    '| QVX | Q8 | 420 t/s |',
  ].join('\n');
  const out = renderMd(md, false);
  assert.match(out, /<div class="md-table-wrap"><table>/, 'wraps table in .md-table-wrap');
  assert.match(out, /<thead><tr><th[^>]*>Model<\/th><th[^>]*>Quant<\/th><th[^>]*>Speed<\/th><\/tr><\/thead>/);
  assert.match(out, /<tbody><tr><td[^>]*>QMX<\/td><td[^>]*>Q4<\/td><td[^>]*>191 t\/s<\/td><\/tr>/);
  assert.match(out, /<tr><td[^>]*>QVX<\/td><td[^>]*>Q8<\/td><td[^>]*>420 t\/s<\/td><\/tr><\/tbody><\/table><\/div>/);
  assert.ok(!out.includes('| :--- |'), 'delimiter row must not leak into output');
}

// 2. User-reported bug: blank lines between table rows (common in small LLM outputs)
{
  const md = [
    '| Параметр | Значение |',
    '',
    '| :--- | :--- |',
    '',
    '| **Точность** | Q4_R32 |',
    '',
    '| **Платформа** | i486 / P54C |',
  ].join('\n');
  const out = renderMd(md, false);
  assert.equal(countTags(out, 'table').open, 1, 'blank-line separated rows must form a single table');
  assert.equal(countTags(out, 'table').close, 1);
  assert.match(out, /<th>Параметр<\/th>|style="text-align:left">Параметр<\/th>/);
  assert.match(out, /<strong>Точность<\/strong>/);
  assert.match(out, /<strong>Платформа<\/strong>/);
  assert.ok(!out.includes('| :--- |'), 'separator must not appear as text');
  assert.ok(!out.includes('<p>|'), 'raw pipe rows must not be rendered as paragraphs');
}

// 3. Column alignments (:---, :---:, ---:, ---)
{
  const md = [
    '| Left | Center | Right | Default |',
    '| :--- | :---: | ---: | --- |',
    '| a | b | c | d |',
  ].join('\n');
  const out = renderMd(md, false);
  assert.match(out, /<th style="text-align:left">Left<\/th>/);
  assert.match(out, /<th style="text-align:center">Center<\/th>/);
  assert.match(out, /<th style="text-align:right">Right<\/th>/);
  assert.match(out, /<th>Default<\/th>/);
  assert.match(out, /<td style="text-align:left">a<\/td>/);
  assert.match(out, /<td style="text-align:center">b<\/td>/);
  assert.match(out, /<td style="text-align:right">c<\/td>/);
  assert.match(out, /<td>d<\/td>/);
}

// 4. Inline formatting & pipes inside inline code (`a | b`)
{
  const md = [
    '| Expr | Note |',
    '| --- | --- |',
    '| `a | b` | **bold** & *italic* |',
  ].join('\n');
  const out = renderMd(md, false);
  assert.match(out, /<td><code>a \| b<\/code><\/td>/, 'pipe inside backticks must not split cell');
  assert.match(out, /<td><strong>bold<\/strong> &amp; <em>italic<\/em><\/td>/);
}

// 5. Escaped pipes (\|) and escaped backslash before pipe (\\|) inside cells
{
  const md = [
    '| Pattern | Meaning |',
    '| --- | --- |',
    '| foo \\| bar | literal pipe |',
    '| trail\\\\| next cell |',
  ].join('\n');
  const out = renderMd(md, false);
  assert.match(out, /<td>foo \| bar<\/td>/, 'escaped pipe must render as literal | in same cell');
  assert.match(out, /<td>literal pipe<\/td>/);
  assert.match(out, /<td>trail\\<\/td><td>next cell<\/td>/, 'escaped backslash before | ends cell cleanly');
}

// 6. HTML / XSS escaping inside headers and cells
{
  const md = [
    '| <b>Hdr</b> | "Attr" |',
    '| --- | --- |',
    '| <img src=x onerror=alert(1)> | <script>evil()</script> |',
  ].join('\n');
  const out = renderMd(md, false);
  assert.ok(!out.includes('<script>'), 'raw <script> must be escaped');
  assert.ok(!out.includes('<img '), 'raw <img> must be escaped');
  assert.ok(out.includes('&lt;b&gt;Hdr&lt;/b&gt;'));
  assert.ok(out.includes('&quot;Attr&quot;'));
  assert.ok(out.includes('&lt;img src=x onerror=alert(1)&gt;'));
}

// 7. Character-by-character streaming prefix fuzzing (standard + blank-line separated)
{
  const samples = [
    [
      'Intro paragraph.',
      '',
      '| A | B |',
      '| :--- | ---: |',
      '| **1** | `x | y` |',
      '| 2 | foo \\| bar |',
      '',
      'Outro paragraph.',
    ].join('\n'),
    [
      '| K | V |',
      '',
      '| :--- | :--- |',
      '',
      '| **one** | 1 |',
      '',
      '| **two** | 2 |',
    ].join('\n'),
  ];
  for (const sample of samples) {
    for (let len = 0; len <= sample.length; len++) {
      const prefix = sample.slice(0, len);
      const out = renderMd(prefix, true);
      assert.ok(!out.includes('\uE000'), `CUR_MARK leaked at len=${len}`);
      assert.ok(!out.includes('undefined'), `undefined leaked at len=${len}`);
      for (const tag of ['table', 'thead', 'tbody', 'tr', 'th', 'td']) {
        const c = countTags(out, tag);
        assert.equal(c.open, c.close, `unbalanced <${tag}> at len=${len}: ${out}`);
      }
    }
  }
  // Mid-stream: delimiter complete, partial body row still being typed (with cursor)
  const midStream = '| Col1 | Col2 |\n| :--- | ---: |\n| **val** | typ';
  const midOut = renderMd(midStream, true);
  assert.equal(countTags(midOut, 'table').open, 1, 'mid-stream row stays inside table');
  assert.match(midOut, /<td[^>]*><strong>val<\/strong><\/td>/);
  assert.match(midOut, /typ<span class="cursor"><\/span>/);

  // Mid-stream: cursor sits right at the end of the delimiter line before first body row arrives
  const atDelim = '| Col1 | Col2 |\n| :--- | ---: |';
  const delimOut = renderMd(atDelim, true);
  assert.equal(countTags(delimOut, 'table').open, 1, 'cursor on delimiter line still recognizes table');
  assert.ok(!delimOut.includes('| :--- |'), 'delimiter line must not leak during streaming');
}

// 8. Fenced code block containing pipe table must NOT render as <table>
{
  const md = [
    '```markdown',
    '| A | B |',
    '| --- | --- |',
    '| 1 | 2 |',
    '```',
  ].join('\n');
  const out = renderMd(md, false);
  assert.equal(countTags(out, 'table').open, 0, 'fenced code table must remain code');
  assert.match(out, /<div class="code-card">/);
}

// 9. Uneven cell counts & multiple separate tables
{
  const md = [
    '| C1 | C2 | C3 |',
    '| --- | --- | --- |',
    '| short |',
    '| a | b | c | extra_ignored |',
    '',
    'Between tables.',
    '',
    '| X | Y |',
    '| --- | --- |',
    '| 1 | 2 |',
  ].join('\n');
  const out = renderMd(md, false);
  assert.equal(countTags(out, 'table').open, 2, 'two tables separated by prose must stay separate');
  assert.match(out, /<tr><td>short<\/td><td><\/td><td><\/td><\/tr>/, 'short rows padded to header count');
  assert.ok(!out.includes('extra_ignored'), 'extra cells beyond header count truncated per GFM');
  assert.match(out, /<p>Between tables\.<\/p>/);
}

// 10. Minimalist scrollable table CSS exists in webui.html (and allows cell wrapping)
{
  assert.match(html, /\.md-table-wrap\{[^}]*overflow-x:\s*auto/, 'webui.html defines .md-table-wrap with horizontal scroll');
  assert.match(html, /\.prose table\{[^}]*border-collapse:\s*collapse/, 'webui.html defines .prose table styling');
  assert.doesNotMatch(html, /\.prose table\{[^}]*min-width:\s*max-content/, '.prose table must allow normal cell wrapping');
}

// 11. Borderless GFM table & blank-line guard against prose with pipes
{
  const md = [
    'Col1 | Col2',
    '--- | ---',
    'a | b',
    '',
    'Note: x | y is bitwise OR.',
  ].join('\n');
  const out = renderMd(md, false);
  assert.equal(countTags(out, 'table').open, 1, 'borderless table renders cleanly');
  assert.match(out, /<tbody><tr><td>a<\/td><td>b<\/td><\/tr><\/tbody>/);
  assert.match(out, /<p>Note: x \| y is bitwise OR\.<\/p>/, 'prose with pipe after blank line must not be swallowed into table');
}

// 12. Unclosed backtick in table cell must NOT swallow subsequent pipe delimiter
{
  const md = [
    '| Key | Value |',
    '| --- | --- |',
    '| `unclosed | right cell |',
  ].join('\n');
  const out = renderMd(md, false);
  assert.equal(countTags(out, 'table').open, 1);
  assert.match(out, /<td>`unclosed<\/td><td>right cell<\/td>/, 'unclosed ` treated as literal so | splits cells');
}

// 13. 4-backtick fence containing nested ``` and inline ``` inside paragraph
{
  const md = [
    'Use ```inline code``` right inside a paragraph.',
    '',
    '````markdown',
    '```js',
    'console.log("nested");',
    '```',
    '````',
  ].join('\n');
  const out = renderMd(md, false);
  assert.equal((out.match(/class="code-card"/g) || []).length, 1, 'only the 4-backtick fence opens a code-card');
  assert.match(out, /<p>Use <code>inline code<\/code> right inside a paragraph\.<\/p>/, 'inline ``` renders as inline code, not fence');
  assert.match(out, /```js\nconsole\.log\(&quot;nested&quot;\);\n```/, 'nested ``` preserved inside 4-backtick fence');
}

// 14. Windows paths \\server\share and C:\\Users\\a preserved inside table cells
{
  const md = [
    '| Share | Local |',
    '| --- | --- |',
    '| \\\\server\\share | C:\\\\Users\\\\a |',
  ].join('\n');
  const out = renderMd(md, false);
  assert.match(out, /<td>\\\\server\\share<\/td><td>C:\\\\Users\\\\a<\/td>/, 'Windows backslashes not before | must remain intact');
}

// 15. Multi-backtick inline code spans (CommonMark)
{
  const out1 = renderMd('Value: ``a ` b`` and `` `padded` `` end.', false);
  assert.match(out1, /<code>a ` b<\/code>/, 'double-backtick inline code preserves inner single backtick');
  assert.match(out1, /<code>`padded`<\/code>/, 'double-backtick inline code strips single outer padding spaces');
}

// 16. Literal placeholders (%%CB_0%%, \x00C0\x00, \uE000) must NOT be corrupted or leak undefined
{
  const lit = 'Literal %%CB_0%% and \x00C0\x00 and \uE000 stay intact.';
  const outNoCur = renderMd(lit, false);
  assert.ok(outNoCur.includes('%%CB_0%%'), 'literal %%CB_0%% preserved');
  assert.ok(outNoCur.includes('\x00C0\x00'), 'literal \\x00C0\\x00 preserved');
  assert.ok(outNoCur.includes('\uE000'), 'literal \\uE000 preserved');
  assert.ok(!outNoCur.includes('undefined'), 'no undefined leaked');

  const outCur = renderMd(lit, true);
  assert.ok(outCur.includes('%%CB_0%%'), 'literal %%CB_0%% preserved with cursor');
  assert.ok(outCur.includes('\x00C0\x00'), 'literal \\x00C0\\x00 preserved with cursor');
  assert.ok(outCur.includes('\uE000'), 'literal \\uE000 preserved even with cursor enabled');
  assert.ok(outCur.includes('<span class="cursor"></span>'), 'cursor still rendered cleanly');
  assert.ok(!outCur.includes('undefined'), 'no undefined leaked with cursor');
}

// 17. XSS escaping (single quote, c.id, msg.id, c.backend_name) + header CSS + 503 degraded config
{
  assert.equal(esc(`a'b"c<d>&`), 'a&#39;b&quot;c&lt;d&gt;&amp;', "esc() escapes ' -> &#39;");
  assert.ok(html.includes("esc(c.id)"), 'webui.html escapes c.id');
  assert.ok(html.includes("esc(msg.id)"), 'webui.html escapes msg.id');
  assert.ok(html.includes("esc(c.backend_name"), 'webui.html escapes c.backend_name');
  assert.ok(html.includes('dataset.mid===msgObj.id'), 'runGeneration locates element via dataset.mid without selector concatenation');
  assert.ok(html.includes('r.status!==503'), 'refreshRuntimeConfig parses degraded 503 JSON for recovery');
  assert.ok(html.includes('<option value="auto">Auto (GPU → CPU)</option>'), 'Auto option uses compact label Auto (GPU → CPU)');
  assert.ok(!html.includes('Auto (QVX / GPU с откатом на CPU)'), 'Old truncated Auto label removed');
  assert.match(html, /catch\(e\)\{[\s\S]*?await refreshHealth\(\);[\s\S]*?await refreshRuntimeConfig\(\);/,
    'applyRuntimeSettings refreshes health and runtime config on reload error / 503');

  // WD-01: buildDevicesPlaceholder filters out is_software & cross-API duplicates of same physical GPU
  {
    const fnMatch = html.match(/function buildDevicesPlaceholder\(devs\)\{[\s\S]*?\n\}/);
    assert.ok(fnMatch, 'buildDevicesPlaceholder helper exists in webui.html');
    const buildDevicesPlaceholder = new Function(`${fnMatch[0]}; return buildDevicesPlaceholder;`)();
    assert.equal(buildDevicesPlaceholder([
      { name: 'llvmpipe (LLVM 19.1.7)', backend: 'vulkan', index: 0 },
      { name: 'Microsoft Basic Render Driver', backend: 'd3d11', index: 0 },
      { name: 'QVX CPU Reference HAL', backend: 'cpu_ref', index: 0 },
    ]), 'auto', 'software-only devices fall back to placeholder auto');
    assert.equal(buildDevicesPlaceholder([
      { name: 'AMD Radeon VII', backend: 'vulkan', index: 0 },
      { name: 'AMD Radeon VII', backend: 'd3d11', index: 0 },
      { name: 'AMD Radeon VII (TM)', backend: 'opencl', index: 0 },
      { name: 'Microsoft Basic Render Driver', backend: 'd3d11', index: 1, is_software: true },
      { name: 'QVX CPU Reference HAL', backend: 'cpu_ref', index: 0 },
    ]), 'vulkan:0', 'same GPU across vulkan/d3d11/opencl deduplicates to vulkan:0');
    assert.equal(buildDevicesPlaceholder([
      { name: 'AMD Radeon VII', backend: 'vulkan', index: 0 },
      { name: 'AMD Radeon VII', backend: 'vulkan', index: 1 },
      { name: 'AMD Radeon VII', backend: 'd3d11', index: 0 },
    ]), 'vulkan:0+vulkan:1', 'dual identical GPUs on same backend stay listed while cross-API dup is dropped');
    assert.equal(buildDevicesPlaceholder([
      { name: 'AMD Radeon(TM) 780M Graphics', backend: 'vulkan', index: 0 },
      { name: 'gfx1103', backend: 'opencl', index: 0 },
    ]), 'vulkan:0', 'AMD 780M Vulkan deduplicates OpenCL gfx1103');
    assert.equal(buildDevicesPlaceholder([
      { name: 'AMD Radeon VII (RADV VEGA20)', backend: 'vulkan', index: 0 },
      { name: 'gfx906', backend: 'opencl', index: 0 },
      { name: 'AMD Radeon VII (radeonsi, vega20, LLVM 19.1.7)', backend: 'opencl', index: 1 },
    ]), 'vulkan:0', 'AMD Radeon VII (RADV VEGA20) deduplicates OpenCL gfx906 and Rusticl suffix');
  }

  // Header layout rules at 1280-1366px
  assert.match(html, /\.hdr-left\{[^}]*flex:\s*0 1 auto[^}]*min-width:\s*0/);
  assert.match(html, /\.model-wrap\{[^}]*min-width:\s*0[^}]*flex:\s*0 1 auto/);
  assert.match(html, /\.model-btn\{[^}]*max-width:\s*100%/);
  assert.match(html, /\.model-name\{[^}]*max-width:\s*260px/);
  assert.match(html, /\.seg\{[^}]*flex-shrink:\s*0/);
  assert.match(html, /\.hdr-right\{[^}]*flex:\s*1 1 auto[^}]*justify-content:\s*flex-end[^}]*min-width:\s*0[^}]*overflow:\s*hidden/);
  assert.match(html, /\.hdr-stats\{[^}]*min-width:\s*0[^}]*overflow:\s*hidden[^}]*text-overflow:\s*ellipsis/);
  assert.match(html, /@media\s*\(max-width:1366px\)\{[\s\S]*?\.model-name\{max-width:200px\}[\s\S]*?\.seg-btn\{padding:5px 9px\}/);
  assert.match(html, /@media\s*\(max-width:1180px\)\{[\s\S]*?\.hdr-stats\{display:none\}/);

  // WD-02: compact QVX header badge, tooltips, SSE diagnostics UI & report formatting
  {
    assert.ok(html.includes("$('hdrModel').title=mName"), 'header model sets full model name title tooltip');
    assert.ok(html.includes("$('hdrStats').title=fullParts.join"), 'header stats sets full accel title tooltip');
    assert.ok(html.includes("id=\"diagCancelBtn\""), 'diagnostics tab has Cancel button');
    assert.ok(html.includes("id=\"diagProgFill\""), 'diagnostics tab has progress bar');
    assert.ok(html.includes("id=\"diagWarn\""), 'diagnostics tab has checksum mismatch warning banner');
    assert.ok(html.includes("id=\"diagRoundsBody\""), 'diagnostics tab has per-round results table');
    assert.ok(html.includes("/v1/diagnostics?stream=1"), 'diagnostics uses SSE stream endpoint');

    const compactFn = html.match(/function formatCompactAccel\(accel\)\{[\s\S]*?\n\}/);
    assert.ok(compactFn, 'formatCompactAccel helper exists in webui.html');
    const formatCompactAccel = new Function(`${compactFn[0]}; return formatCompactAccel;`)();
    assert.equal(
      formatCompactAccel('QVX 0.3.0a (vulkan+dp4a, full-gpu, layers=0..28, head=dev, kv=dev)'),
      'QVX vulkan+dp4a · full-gpu',
      'formatCompactAccel shortens QVX full-gpu badge cleanly'
    );
    assert.equal(
      formatCompactAccel('QVX 0.3.0a (orch:2 [vulkan+dp4a:0..14+cpu_ref:14..28], burst=pipe/4, layers=0..28)'),
      'QVX orch:2 [vulkan+dp4a:0..14+cpu_ref:14..28] · burst=pipe/4',
      'formatCompactAccel preserves orchestrator summary + burst mode'
    );
    assert.equal(formatCompactAccel(''), '', 'formatCompactAccel handles empty string');

    const repFn = html.match(/function formatDiagReport\(d\)\{[\s\S]*?\n\}/);
    assert.ok(repFn, 'formatDiagReport helper exists in webui.html');
    const formatDiagReport = new Function(`${repFn[0]}; return formatDiagReport;`)();
    const repOk = formatDiagReport({
      version: '1.5.2', os: 'Windows', arch: 'x86_64', model: 'deepseek.qmx',
      ctx: 4096, mode: 'RAM', kv_type: 'fp16', backend: 'AVX-512', threads: 8, arena_kb: 16384,
      accel: 'QVX 0.3.0a (vulkan+dp4a, full-gpu, layers=0..28, head=dev, kv=dev)',
      budget_profile: 'fast', rounds_completed: 3, warmup_ms: 420.5, warmup_prefill_tps: 110.2,
      prefill_tokens: 128, prefill_tps: 450.0, prefill_min_tps: 440.0, prefill_max_tps: 460.0, prefill_cv_pct: 1.8,
      decode_tokens: 64, decode_tps: 42.5, decode_min_tps: 41.0, decode_max_tps: 43.2, decode_cv_pct: 2.1,
      step0_checksum: 2.611259, checksum_consistent: true,
      rounds: [
        { round: 1, prefill_tps: 440.0, decode_tps: 41.0 },
        { round: 2, prefill_tps: 450.0, decode_tps: 42.5 },
        { round: 3, prefill_tps: 460.0, decode_tps: 43.2 },
      ],
      status: 'ok'
    });
    assert.ok(repOk.includes('Accelerator:') && repOk.includes('vulkan+dp4a'), 'report includes accelerator line');
    assert.ok(repOk.includes('Prefill (median):') && repOk.includes('450.00 tok/s') && repOk.includes('±1.8% CV'), 'report includes prefill median + spread');
    assert.ok(repOk.includes('Decode (median):') && repOk.includes('42.50 tok/s') && repOk.includes('±2.1% CV'), 'report includes decode median + spread');
    assert.ok(repOk.includes('excluded') && repOk.includes('R1: 440.0/41.0'), 'report notes excluded warmup and per-round summary');
    assert.ok(repOk.includes('Status:** PASS'), 'consistent run reports PASS');

    const repWarn = formatDiagReport({
      version: '1.5.2', os: 'Linux', arch: 'x86_64', model: 'm.qmx',
      ctx: 128, mode: 'RAM', kv_type: 'fp32', backend: 'Scalar', threads: 1, arena_kb: 128,
      accel: '', prefill_tokens: 32, prefill_tps: 10, prefill_ms: 3200,
      decode_tokens: 16, decode_tps: 5, decode_ms: 3200,
      step0_checksum: 1.234567, checksum_consistent: false, status: 'ok'
    });
    assert.ok(repWarn.includes('WARN (checksum mismatch)') && repWarn.includes('MISMATCH!'), 'report flags checksum mismatch');
  }
}

// 18. Step-by-step streaming paintNow equivalence vs full renderMd(fullText)
{
  const fullStream = [
    '<think>',
    'Step 1: plan table and 4-backtick block.',
    '</think>',
    '',
    'Intro with ``a ` b`` and ```inline```.',
    '',
    '| Параметр | Значение |',
    '',
    '| :--- | ---: |',
    '',
    '| **Путь** | `C:\\\\Users\\\\a` |',
    '',
    '| **Платформа** | P54C |',
    '',
    '````markdown',
    '```c',
    'int main(void) { return 0; }',
    '```',
    '````',
    '',
    'Final paragraph after fence.',
  ].join('\n');

  let stablePieces = [];
  let tailHtml = '';
  for (let len = 1; len <= fullStream.length; len++) {
    const partial = fullStream.slice(0, len);
    const st = splitThink(partial, false);
    if (!st.answerText) continue;
    const { stableBlocks, tail } = splitStableMdBlocks(st.answerText);
    if (stableBlocks.length < stablePieces.length) {
      stablePieces = [];
    }
    while (stablePieces.length < stableBlocks.length) {
      stablePieces.push(renderMd(stableBlocks[stablePieces.length], false));
    }
    const liveOut = stablePieces.join('') + renderMd(tail, true);
    assert.ok(!liveOut.includes('undefined'), `stream step ${len} must not leak undefined`);
    for (const tag of ['table', 'thead', 'tbody', 'tr', 'th', 'td']) {
      const c = countTags(liveOut, tag);
      assert.equal(c.open, c.close, `unbalanced <${tag}> during incremental stream at len=${len}`);
    }
    tailHtml = renderMd(tail, false);
  }
  const finalThink = splitThink(fullStream, false);
  assert.ok(finalThink.hasThink && !finalThink.thinking, '<think> parsed cleanly');
  const expectedFull = renderMd(finalThink.answerText, false);
  const incrementalFinal = stablePieces.join('') + tailHtml;
  assert.ok(stablePieces.length >= 3, `expected >= 3 committed stable blocks, got ${stablePieces.length}`);
  assert.equal(incrementalFinal, expectedFull, 'incremental paintNow streaming output must equal full renderMd(answerText)');

  // Regression: table with blank line between header & delimiter, followed by Outro with or without blank line
  const tblRegressionCases = [
    '| A | B |\n\n| --- | --- |\n| 1 | 2 |\nOutro line',
    '| A | B |\n\n| --- | --- |\n| 1 | 2 |\n\nOutro line',
  ];
  for (const sample of tblRegressionCases) {
    let sp = [];
    let th = '';
    for (let len = 1; len <= sample.length; len++) {
      const partial = sample.slice(0, len);
      const { stableBlocks, tail } = splitStableMdBlocks(partial);
      if (stableBlocks.length < sp.length) sp = [];
      while (sp.length < stableBlocks.length) {
        sp.push(renderMd(stableBlocks[sp.length], false));
      }
      th = renderMd(tail, false);
    }
    const incFinal = sp.join('') + th;
    const expFull = renderMd(sample, false);
    assert.equal(incFinal, expFull, `incremental streaming must match full renderMd for: ${JSON.stringify(sample)}`);
    assert.ok(!incFinal.includes('<p>|'), `table must not break into raw <p>| paragraphs for: ${JSON.stringify(sample)}`);
    assert.equal(countTags(incFinal, 'table').open, 1);
  }
}

// 19. qmx_webui.h must stay byte-for-byte synchronized with webui.html
{
  const hdrPath = path.resolve(__dirname, '../apps/qmx-server/qmx_webui.h');
  const hdrText = fs.readFileSync(hdrPath, 'utf8');
  const hexes = [...hdrText.matchAll(/0x([0-9A-Fa-f]{2})u/g)].map(m => parseInt(m[1], 16));
  assert.ok(hexes.length > 0 && hexes[hexes.length - 1] === 0, 'qmx_webui.h must be NUL-terminated');
  const decoded = Buffer.from(hexes.slice(0, -1));
  const rawHtml = fs.readFileSync(htmlPath);
  assert.ok(decoded.equals(rawHtml), 'qmx_webui.h is out of sync with webui.html (run tools/embed_webui.py)');
}

console.log('[PASS] WebUI GFM Markdown, XSS, streaming & header test suite passed (all 19 groups)!');
