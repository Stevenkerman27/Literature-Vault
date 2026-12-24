#!/usr/bin/env node
'use strict';
/**
 * download.js — AIAA ARC (AIAA Journal / Journal of Aircraft / ...) PDF downloader.
 *
 * Reuses the cookies in the user's existing Chrome profile (default
 * D:\3D\Projects\web\chrome-profile) through a CDP-controlled real Chrome.
 * It downloads the publisher's official PDF into one flat folder.
 *
 *   node download.js 10.2514/1.C038430
 *   node download.js 10.2514/1.C038430 https://arc.aiaa.org/doi/10.2514/1.C037168
 *   node download.js dois.txt
 *   node download.js --out D:\some\folder 10.2514/1.C038430
 */
const fs = require('node:fs');
const fsp = fs.promises;
const path = require('node:path');
const http = require('node:http');
const { spawn } = require('node:child_process');

const HERE = __dirname;
const VERSION = '1.0.0';
const DEFAULT_PORT = 9222;
const DEFAULT_PROFILE = 'D:\\3D\\Projects\\web\\chrome-profile';
const DEFAULT_OUT = path.join(HERE, 'downloads');
const MANIFEST_NAME = '_manifest.jsonl';

const sleep = ms => new Promise(r => setTimeout(r, ms));
const nowIso = () => new Date().toISOString();

class AppError extends Error {
  constructor(code, message) { super(message); this.code = code; }
}

function usage() {
  return [
    'AIAA ARC PDF downloader ' + VERSION,
    '',
    '用法:',
    '  node download.js <DOI|文章URL|列表.txt> [...] [选项]',
    '',
    '示例:',
    '  node download.js 10.2514/1.C038430',
    '  node download.js https://arc.aiaa.org/doi/10.2514/1.C038430',
    '  node download.js dois.txt          # 每行一个 DOI / URL，# 开头为注释',
    '',
    '选项:',
    '  --out <目录>        PDF 输出目录（默认: ' + DEFAULT_OUT + '）',
    '  --profile <目录>    存放登录 Cookie 的 Chrome 配置目录（默认: ' + DEFAULT_PROFILE + '）',
    '  --cdp <地址>        已运行的 Chrome 调试地址（默认: http://127.0.0.1:<port>）',
    '  --port <端口>       自动启动 Chrome 时使用的调试端口（默认: ' + DEFAULT_PORT + '）',
    '  --chrome <路径>     指定 chrome.exe 路径',
    '  --no-start          不自动启动 Chrome，仅连接已经开着的调试端口',
    '  --force, -f         即使 PDF 已存在也重新下载',
    '  --keep-open         脚本自己启动 Chrome 时，下完后不关闭它（便于检查登录态）',
    '  --page-wait <秒>    等待文章页/Cloudflare 验证的最长秒数（默认: 60）',
    '  --timeout <秒>      单个 PDF 的下载超时秒数（默认: 180）',
    '  -h, --help          显示本帮助',
    '  --version           显示版本',
    '',
    '说明:',
    '  · 默认直接下 PDF，不分主题、不建子目录；文件名为 DOI 把 / 换成 _。',
    '  · Cookie 取自 --profile 配置目录，不读取、不导出明文 Cookie。',
    '  · 自己启动 Chrome 时会加 --no-proxy-server：本机直连是机构订阅 IP，',
    '    系统代理出口可能没有订阅权限。',
    '  · AIAA ARC 是主要支持目标；其他出版社页面只有在能公开拿到',
    '    citation_pdf_url / PDF 链接时才会顺带尝试。',
  ].join('\n');
}

function parseArgs(argv) {
  const o = {
    items: [], out: DEFAULT_OUT, profile: DEFAULT_PROFILE,
    cdp: null, port: DEFAULT_PORT, chrome: null, start: true, force: false,
    keepOpen: false, pageWaitMs: 60000, pdfTimeoutMs: 180000,
    help: false, version: false,
  };
  const need = (i, name) => {
    if (i + 1 >= argv.length) throw new AppError('ARGS', name + ' 需要一个值');
    return argv[i + 1];
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') o.help = true;
    else if (a === '--version') o.version = true;
    else if (a === '--out') { o.out = path.resolve(need(i, a)); i++; }
    else if (a === '--profile') { o.profile = need(i, a); i++; }
    else if (a === '--cdp') { o.cdp = need(i, a); i++; }
    else if (a === '--port') { o.port = Number(need(i, a)); i++; }
    else if (a === '--chrome') { o.chrome = need(i, a); i++; }
    else if (a === '--no-start') o.start = false;
    else if (a === '--force' || a === '-f') o.force = true;
    else if (a === '--keep-open') o.keepOpen = true;
    else if (a === '--page-wait') { o.pageWaitMs = Number(need(i, a)) * 1000; i++; }
    else if (a === '--timeout') { o.pdfTimeoutMs = Number(need(i, a)) * 1000; i++; }
    else if (a.startsWith('--')) throw new AppError('ARGS', '未知选项: ' + a + '（--help 查看用法）');
    else o.items.push(a);
  }
  if (!Number.isFinite(o.port) || o.port < 1 || o.port > 65535) throw new AppError('ARGS', '无效的端口');
  if (!Number.isFinite(o.pageWaitMs) || o.pageWaitMs < 5000) throw new AppError('ARGS', '--page-wait 至少 5 秒');
  if (!Number.isFinite(o.pdfTimeoutMs) || o.pdfTimeoutMs < 10000) throw new AppError('ARGS', '--timeout 至少 10 秒');
  if (!o.cdp) o.cdp = 'http://127.0.0.1:' + o.port;
  return o;
}

function loadPlaywright() {
  const candidates = [
    process.env.PLAYWRIGHT_MODULE,
    path.join(HERE, 'node_modules', 'playwright'),
    path.join(HERE, '..', 'node_modules', 'playwright'),
    'D:\\3D\\Projects\\web\\web-assistant\\node_modules\\playwright',
  ].filter(Boolean);
  let last = null;
  for (const c of candidates) {
    try { return require(c); } catch (e) { last = e; }
  }
  throw new AppError('DEPENDENCY', '找不到 Playwright（可设环境变量 PLAYWRIGHT_MODULE 指向 playwright 模块）。' + (last ? ' ' + last.message.split('\n')[0] : ''));
}

const DOI_RE = /10\.\d{4,9}\/[^\s?#"<>]+/i;

function normalizeItem(raw) {
  const original = String(raw).trim();
  let s = original.replace(/^doi:\s*/i, '');
  let doi = null;
  let url = null;
  const m = s.match(DOI_RE);
  if (m) doi = m[0].replace(/[),.;]+$/, '');
  if (/^https?:\/\//i.test(s)) {
    url = s;
    if (!doi) {
      try {
        const u = new URL(s);
        const d = u.searchParams.get('doi');
        if (d) doi = d.replace(/^doi:\s*/i, '');
      } catch { /* ignore */ }
    }
  }
  if (!doi && !url) return { original, error: '不是 DOI、http(s) 文章链接或文本文件' };
  if (doi && doi.toLowerCase().startsWith('10.2514/')) {
    url = 'https://arc.aiaa.org/doi/' + doi;
  } else if (!url) {
    url = 'https://doi.org/' + doi;
  }
  return { original, doi, url };
}

function collectInputs(o) {
  const rawList = [];
  for (const x of o.items) {
    let st = null;
    try { st = fs.statSync(x); } catch { /* not a path */ }
    if (st && st.isFile()) {
      const text = fs.readFileSync(x, 'utf8');
      for (const line of text.split(/\r?\n/)) {
        const t = line.replace(/\s+#.*$/, '').trim();
        if (t && !t.startsWith('#')) rawList.push(t);
      }
    } else rawList.push(x);
  }
  const seen = new Set();
  const out = [];
  for (const raw of rawList) {
    const it = normalizeItem(raw);
    if (!it.error) {
      const key = (it.doi || it.url || it.original).toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
    }
    out.push(it);
  }
  return out;
}

function safeStem(doi, url) {
  let s = doi || url || 'article';
  try { s = s.replace(/^https?:\/\//i, ''); } catch {}
  s = s.replace(/^10\./,'10.').replace(/[\\/:*?"<>|\s]+/g, '_').replace(/_+/g, '_').replace(/^[_.]+|[_.]+$/g, '');
  return s.slice(0, 160) || 'article';
}

function shortErr(e) {
  return String(e && e.message ? e.message : e).split('\n')[0].slice(0, 260);
}

function cdpVersion(cdpUrl) {
  return new Promise(resolve => {
    let u;
    try { u = new URL(cdpUrl); } catch { return resolve(null); }
    const req = http.get({
      hostname: u.hostname, port: u.port || 80,
      path: u.pathname.replace(/\/+$/, '') + '/json/version',
      timeout: 1500,
    }, res => {
      let d = '';
      res.on('data', c => { d += c; });
      res.on('end', () => {
        if (res.statusCode !== 200) return resolve(null);
        try { resolve(JSON.parse(d)); } catch { resolve(null); }
      });
    });
    req.on('error', () => resolve(null));
    req.on('timeout', () => { req.destroy(); resolve(null); });
  });
}

function findChrome(explicit) {
  if (explicit) return explicit;
  const envExe = process.env.CHROME_PATH;
  const list = [
    envExe,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, 'Google\\Chrome\\Application\\chrome.exe') : null,
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  ].filter(Boolean);
  return list.find(p => { try { return fs.existsSync(p); } catch { return false; } }) || null;
}

async function ensureChrome(o, log) {
  let v = await cdpVersion(o.cdp);
  if (v) {
    log('[browser] 复用已在监听的调试 Chrome: ' + (v.Browser || 'Chrome'));
    return { owned: false, child: null };
  }
  if (!o.start) {
    throw new AppError('CDP', '连不上 ' + o.cdp + '。请先运行 .\\start-chrome.ps1，或去掉 --no-start 让脚本自动启动 Chrome。');
  }
  const exe = findChrome(o.chrome);
  if (!exe) throw new AppError('CHROME', '找不到 Chrome/Edge，可用 --chrome <chrome.exe 路径> 指定。');
  if (!fs.existsSync(path.join(o.profile, 'Default'))) {
    throw new AppError('PROFILE', '找不到 Chrome 配置目录或其中没有 Default profile: ' + o.profile + '（用 --profile 指定存放登录 Cookie 的配置目录）。');
  }
  const args = [
    '--remote-debugging-port=' + o.port,
    '--user-data-dir=' + o.profile,
    '--no-first-run',
    '--no-default-browser-check',
    '--no-proxy-server',
    'about:blank',
  ];
  log('[browser] 启动 Chrome（你的 Cookie 配置: ' + o.profile + '）...');
  const child = spawn(exe, args, { stdio: 'ignore', windowsHide: false });
  let exited = false;
  let exitDesc = '';
  let spawnErr = null;
  child.on('error', e => { spawnErr = e; exited = true; exitDesc = e.message.split('\n')[0]; });
  child.on('exit', (code, signal) => { exited = true; exitDesc = 'code=' + code + (signal ? ' signal=' + signal : ''); });
  const deadline = Date.now() + 45000;
  while (Date.now() < deadline) {
    await sleep(500);
    if (exited) break;
    v = await cdpVersion(o.cdp);
    if (v) {
      log('[browser] Chrome 已就绪: ' + (v.Browser || 'Chrome'));
      return { owned: true, child };
    }
  }
  if (spawnErr) throw new AppError('CHROME', '无法启动 Chrome: ' + spawnErr.message);
  if (exited) {
    throw new AppError('CHROME', 'Chrome 启动后立即退出（' + exitDesc + '）。常见原因：该配置目录正被另一个 Chrome 窗口占用——先关闭那个窗口，或用 --profile 换一个配置目录。');
  }
  throw new AppError('CHROME', '等待调试端口 ' + o.port + ' 超时。若该端口被其它程序占用，请用 --port 换一个端口。');
}

function isChallengeState(s) {
  if (!s) return true;
  if (/Just a moment|请稍候|Checking your browser|Verify you are human|Attention Required|正在进行安全验证/i.test(s.title || '')) return true;
  if ((s.bodyLen || 0) < 1800 && /Enable JavaScript and cookies|Cloudflare|安全验证|验证您不是自动程序/i.test(s.body || '')) return true;
  return false;
}

async function waitRendered(page, waitMs) {
  const deadline = Date.now() + waitMs;
  while (Date.now() < deadline) {
    const state = await page.evaluate(() => ({
      title: document.title || '',
      bodyLen: document.body ? (document.body.innerText || '').length : 0,
      body: document.body ? (document.body.innerText || '').slice(0, 3000) : '',
    })).catch(() => null);
    if (state && !isChallengeState(state)) return true;
    await sleep(1000);
  }
  return false;
}

async function openArticle(page, url, o, log) {
  let lastErr = null;
  for (let attempt = 1; attempt <= 2; attempt++) {
    try {
      await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 90000 });
    } catch (e) {
      lastErr = e;
      log('  [warn] 页面加载尚未完成: ' + shortErr(e));
    }
    if (await waitRendered(page, o.pageWaitMs)) {
      await sleep(1200); // let the article DOM settle
      return;
    }
    const t = await page.title().catch(() => '?');
    lastErr = new Error('Cloudflare 验证仍未通过（' + t.slice(0, 60) + '）');
    log('  [retry] 页面还在验证/加载: ' + t.slice(0, 60));
  }
  throw new AppError('PAGE', '文章页没有完成加载' + (lastErr ? ': ' + shortErr(lastErr) : ''));
}

async function readArticle(page) {
  return await page.evaluate(() => {
    const norm = s => (s || '').replace(/\s+/g, ' ').trim();
    const meta = n => {
      const el = document.querySelector('meta[name="' + n + '"]') || document.querySelector('meta[property="' + n + '"]');
      return el ? norm(el.getAttribute('content') || '') : '';
    };
    const text = document.body ? document.body.innerText : '';
    const h1 = document.querySelector('h1');
    const anchors = Array.from(document.querySelectorAll('a[href]')).map(a => a.href);
    const pdfA = anchors.find(h => /\/doi\/pdf\//i.test(h)) || anchors.find(h => /\/doi\/epdf\//i.test(h)) || '';
    const accessMatch = text.match(/(?:^|\n)\s*(No Access|Full Access|Open Access|Free Access)\s*(?:\n|$)/i);
    const brought = (text.match(/Brought to you by[^\n]*/) || [])[0] || '';
    return {
      url: location.href,
      pageTitle: document.title,
      title: meta('citation_title') || (h1 ? norm(h1.innerText) : '') || norm(document.title).replace(/\s*\|\s*[^|]+$/, ''),
      journal: meta('citation_journal_title') || '',
      doi: meta('publication_doi') || meta('citation_doi') || '',
      date: meta('citation_publication_date') || meta('citation_online_date') || '',
      authors: Array.from(document.querySelectorAll('meta[name="citation_author"]')).map(m => norm(m.content)).filter(Boolean),
      access: accessMatch ? accessMatch[1] : '',
      brought,
      pdfUrl: meta('citation_pdf_url') || pdfA || '',
      textLength: text.length,
    };
  });
}

function isAiaaHost(host) {
  return /(^|\.)arc\.aiaa\.org$/i.test(host);
}

function looksLikePdfBuffer(buf) {
  if (!buf || buf.length < 1000) return false;
  if (buf.subarray(0, 5).toString('latin1') !== '%PDF-') return false;
  const tail = buf.subarray(Math.max(0, buf.length - 4096)).toString('latin1');
  return tail.includes('%%EOF');
}

function looksLikePdfFile(file) {
  try {
    const st = fs.statSync(file);
    if (!st.isFile() || st.size < 1000) return false;
    const fd = fs.openSync(file, 'r');
    try {
      const head = Buffer.alloc(5);
      fs.readSync(fd, head, 0, 5, 0);
      if (head.toString('latin1') !== '%PDF-') return false;
      const n = Math.min(4096, st.size);
      const tail = Buffer.alloc(n);
      fs.readSync(fd, tail, 0, n, st.size - n);
      return tail.toString('latin1').includes('%%EOF');
    } finally { fs.closeSync(fd); }
  } catch { return false; }
}

async function writeAtomic(file, buf) {
  const tmp = file + '.part-' + process.pid + '-' + Date.now();
  await fsp.writeFile(tmp, buf);
  try { await fsp.rm(file, { force: true }); } catch {}
  await fsp.rename(tmp, file);
}

function bufferLooksLikeChallenge(buf) {
  try { return /Just a moment|cf-mitigated|challenge-platform|Verify you are human|请稍候|安全验证/i.test(buf.toString('utf8', 0, Math.min(buf.length, 8000))); } catch { return false; }
}

async function fetchPdfInPage(page, pdfUrl) {
  // Fallback: let the browser tab itself fetch the PDF, so the exact browser
  // cookies, User-Agent and Cloudflare state are used. Returns a Buffer or null.
  const b64 = await page.evaluate(async (u) => {
    try {
      const r = await fetch(u, { credentials: 'include', redirect: 'follow' });
      if (!r.ok) return { error: 'HTTP ' + r.status };
      const ct = r.headers.get('content-type') || '';
      if (!/pdf|octet-stream/i.test(ct)) return { error: 'content-type ' + ct };
      const buf = new Uint8Array(await r.arrayBuffer());
      let s = '';
      const chunk = 0x8000;
      for (let i = 0; i < buf.length; i += chunk) s += String.fromCharCode.apply(null, buf.subarray(i, i + chunk));
      return { b64: btoa(s) };
    } catch (e) { return { error: String(e && e.message || e) }; }
  }, pdfUrl).catch(e => ({ error: String(e && e.message || e) }));
  if (!b64 || b64.error) return { error: b64 && b64.error ? b64.error : 'evaluate failed' };
  return { buf: Buffer.from(b64.b64, 'base64') };
}

async function downloadPdf(context, page, pdfUrl, dest, o, log) {
  let lastMsg = '';
  for (let attempt = 1; attempt <= 3; attempt++) {
    let resp;
    try {
      // No custom headers: Playwright adds the browser's own User-Agent and
      // cookie jar. Extra headers (Referer/Accept) can invalidate Cloudflare clearance.
      resp = await context.request.get(pdfUrl, { timeout: o.pdfTimeoutMs, failOnStatusCode: false });
    } catch (e) {
      lastMsg = '请求失败: ' + shortErr(e);
      if (attempt < 3) { await sleep(2000 * attempt); continue; }
      break;
    }
    const status = resp.status();
    const headers = await resp.headers();
    const contentType = headers['content-type'] || '';
    let buf = Buffer.alloc(0);
    try { buf = await resp.body(); } catch (e) { lastMsg = '读取响应失败: ' + shortErr(e); }
    if (status === 200 && looksLikePdfBuffer(buf)) {
      await writeAtomic(dest, buf);
      return { status, contentType, bytes: buf.length, attempts: attempt };
    }
    if (status === 200 && buf.length >= 1000 && buf.subarray(0, 5).toString('latin1') === '%PDF-') {
      lastMsg = 'PDF 不完整（缺少 %%EOF），大小 ' + buf.length;
    } else if (bufferLooksLikeChallenge(buf)) {
      lastMsg = 'HTTP ' + status + '，PDF 请求被 Cloudflare 验证页拦截';
      // Cloudflare can reject the API request even though the tab is cleared.
      // Retry once through the article tab itself.
      log('  [fallback] 通过文章页内 fetch 重试 PDF...');
      await sleep(1500);
      const inPage = await fetchPdfInPage(page, pdfUrl);
      if (inPage.buf && looksLikePdfBuffer(inPage.buf)) {
        await writeAtomic(dest, inPage.buf);
        return { status: 200, contentType: 'application/pdf', bytes: inPage.buf.length, attempts: attempt, via: 'in-page' };
      }
      if (inPage.error) lastMsg += '；页内 fetch: ' + inPage.error;
      // Also try re-opening the article page in case the clearance is stale.
      try { await page.reload({ waitUntil: 'domcontentloaded', timeout: 60000 }); await sleep(2500); } catch {}
    } else {
      const head = buf.toString('utf8', 0, Math.min(buf.length, 3000)).replace(/\s+/g, ' ');
      lastMsg = 'HTTP ' + status + ' ' + (contentType || '') + ' ' + head.slice(0, 120);
      if (status === 401 || status === 403 || /No Access|Institution Login|Access through your institution|Buy PDF|Get Access|Purchase/i.test(head)) {
        throw new AppError('NO_ACCESS', 'PDF 被付费/登录墙拦截（订阅未在这份浏览器会话中生效）: ' + lastMsg);
      }
    }
    log('  [retry ' + attempt + '/3] PDF 下载未成功: ' + lastMsg.slice(0, 200));
    if (attempt < 3) await sleep(2500 * attempt);
  }
  throw new AppError('PDF', 'PDF 下载失败: ' + (lastMsg || '未知错误'));
}

function appendManifest(outDir, rec) {
  try {
    fs.mkdirSync(outDir, { recursive: true });
    fs.appendFileSync(path.join(outDir, MANIFEST_NAME), JSON.stringify(rec) + '\n', 'utf8');
  } catch (e) { console.error('[warn] 写 ' + MANIFEST_NAME + ' 失败: ' + shortErr(e)); }
}

async function main() {
  let o;
  try { o = parseArgs(process.argv.slice(2)); }
  catch (e) { console.error('[参数错误] ' + e.message); process.exitCode = 2; return; }
  if (o.help) { console.log(usage()); return; }
  if (o.version) { console.log(VERSION); return; }
  if (!o.items.length) { console.error(usage()); process.exitCode = 2; return; }

  let pw;
  try { pw = loadPlaywright(); }
  catch (e) { console.error('[依赖] ' + e.message); process.exitCode = 2; return; }
  const { chromium } = pw;
  const log = (...a) => console.log(...a);

  const inputs = collectInputs(o);
  if (!inputs.length) { console.error('[参数错误] 没有可下载的输入'); process.exitCode = 2; return; }
  fs.mkdirSync(o.out, { recursive: true });
  let summary = { ok: 0, skipped: 0, failed: 0 };

  // First report inputs that are already on disk, so an all-skipped run needs no browser.
  const pending = [];
  for (let i = 0; i < inputs.length; i++) {
    const item = inputs[i];
    const prefix = '[' + (i + 1) + '/' + inputs.length + '] ';
    if (item.error) {
      console.error(prefix + '跳过: ' + item.original + ' —— ' + item.error);
      summary.failed++;
      continue;
    }
    const doi = item.doi || '';
    const stem = safeStem(doi || item.url, item.url);
    const dest = path.join(o.out, stem + '.pdf');
    if (!o.force && looksLikePdfFile(dest)) {
      console.log(prefix + (doi || item.url));
      console.log('  已存在有效 PDF，跳过: ' + dest);
      appendManifest(o.out, { time: nowIso(), status: 'skipped', doi: doi || null, url: item.url, file: dest, bytes: fs.statSync(dest).size });
      summary.skipped++;
      continue;
    }
    pending.push({ i, item, prefix, doi, dest });
  }
  if (!pending.length) {
    console.log('完成: ' + summary.ok + ' 下载, ' + summary.skipped + ' 已存在, ' + summary.failed + ' 失败. 输出目录: ' + o.out);
    if (summary.failed > 0) process.exitCode = 1;
    return;
  }

  let launchInfo;
  try { launchInfo = await ensureChrome(o, log); }
  catch (e) { console.error('[浏览器] ' + e.message); process.exitCode = 2; return; }

  let browser = null;
  let page = null;
  try {
    browser = await chromium.connectOverCDP(o.cdp, { timeout: 20000 });
    const context = browser.contexts()[0] || await browser.newContext();
    page = await context.newPage();

    for (const { i, item, prefix, doi, dest } of pending) {
      const item = inputs[i];
      const prefix = '[' + (i + 1) + '/' + inputs.length + '] ';
      if (item.error) {
        console.error(prefix + '跳过: ' + item.original + ' —— ' + item.error);
        summary.failed++;
        continue;
      }
      const doi = item.doi || '';
      const stem = safeStem(doi || item.url, item.url);
      const dest = path.join(o.out, stem + '.pdf');
      const shown = doi || item.url;
      console.log(prefix + shown);

      let meta = null;
      try {
        await openArticle(page, item.url, o, log);
        meta = await readArticle(page);
        // The article body can still be filling in after the challenge clears.
        for (let waitTry = 0; waitTry < 10 && !meta.access && !meta.brought && meta.textLength < 2500; waitTry++) {
          await sleep(1500);
          meta = await readArticle(page);
        }
        log('  ' + (meta.journal ? '[' + meta.journal + '] ' : '') + (meta.title || '(无标题)'));
        if (meta.date) log('  日期: ' + meta.date);
        const aiaaHost = isAiaaHost(new URL(meta.url).hostname);
        const accessLower = (meta.access || '').toLowerCase();
        if (meta.brought) log('  ' + meta.brought + (meta.access ? ' · ' + meta.access : ''));
        else if (meta.access) log('  访问状态: ' + meta.access);

        if (aiaaHost && accessLower === 'no access') {
          throw new AppError('NO_ACCESS', '文章页显示 No Access —— 这份浏览器会话没有机构访问权限。');
        }
        if (aiaaHost && meta.access && !/full access|open access|free access/i.test(meta.access)) {
          log('  [warn] 未识别的访问状态: ' + meta.access + '，仍尝试下载 PDF');
        }

        let pdfUrl = meta.pdfUrl;
        if (aiaaHost) {
          const d = meta.doi || doi;
          const hasPdfPath = /\/doi\/pdf\//i.test(pdfUrl);
          if (!pdfUrl || !hasPdfPath) {
            const epdf = pdfUrl;
            if (d) pdfUrl = 'https://arc.aiaa.org/doi/pdf/' + d + '?download=true';
            else if (epdf) pdfUrl = epdf.replace('/doi/epdf/', '/doi/pdf/');
          } else if (pdfUrl.startsWith('/')) {
            pdfUrl = new URL(pdfUrl, meta.url).href;
          }
        }
        if (!pdfUrl) {
          throw new AppError('NO_PDF', '页面没有找到 PDF 链接（不是 AIAA ARC 页面，或文章没有可下载的 PDF）。');
        }
        if (!aiaaHost) log('  [note] 非 AIAA ARC 页面，按页面提供的 citation_pdf_url 尝试: ' + pdfUrl);

        const dl = await downloadPdf(context, page, pdfUrl, dest, o, log);
        const mb = (dl.bytes / 1048576).toFixed(2);
        console.log('  已保存: ' + dest + '  (' + mb + ' MB, HTTP ' + dl.status + ')');
        appendManifest(o.out, {
          time: nowIso(), status: 'ok', doi: meta.doi || doi || null,
          title: meta.title || '', journal: meta.journal || '', date: meta.date || '',
          authors: meta.authors || [], access: meta.access || '',
          brought: meta.brought || '', pageUrl: meta.url, pdfUrl,
          file: dest, bytes: dl.bytes,
        });
        summary.ok++;
      } catch (e) {
        summary.failed++;
        console.error('  [失败' + (e.code ? ' ' + e.code : '') + '] ' + shortErr(e));
        if (e.code === 'NO_ACCESS') {
          console.error('  提示: 确认机构订阅仍有效。本机直连（--no-proxy-server）显示 "Brought to you by Northwestern Polytechnic University / Full Access"；若 9222 端口的 Chrome 是开着系统代理启动的，请关闭它后重跑本脚本让它自行直连启动。');
        }
        appendManifest(o.out, {
          time: nowIso(), status: 'failed', code: e.code || null, error: shortErr(e),
          doi: doi || null, url: item.url, pageUrl: meta ? meta.url : null,
          title: meta ? meta.title : null, journal: meta ? meta.journal : null,
          access: meta ? meta.access : null, brought: meta ? meta.brought : null,
          file: dest,
        });
      }
      if (i < inputs.length - 1) await sleep(1200);
    }
  } catch (e) {
    console.error('[错误] ' + (e && e.message ? e.message : e));
    process.exitCode = 2;
  } finally {
    try { if (page) await page.close(); } catch {}
    if (browser) {
      if (launchInfo && launchInfo.owned && !o.keepOpen) {
        try {
          const s = await browser.newBrowserCDPSession();
          await s.send('Browser.close');
        } catch (e) { console.error('[warn] 关闭 Chrome 时: ' + shortErr(e)); }
        await sleep(800);
        try { if (launchInfo.child && launchInfo.child.exitCode === null) launchInfo.child.kill(); } catch {}
      } else {
        try { await browser.close(); } catch {}
      }
    }
    if (summary) {
      console.log('\n完成: ' + summary.ok + ' 下载, ' + summary.skipped + ' 已存在, ' + summary.failed + ' 失败. 输出目录: ' + o.out);
      if (summary.failed > 0 && !process.exitCode) process.exitCode = 1;
    }
  }
}

main().catch(e => { console.error('[fatal] ' + (e && e.message ? e.message : e)); process.exit(2); });
