'use strict';

// Mood2Music desktop shell.
// - finds the project root (env -> project-root.json -> ../)
// - starts the local Python server if it is not already running
// - opens the existing web UI in a standalone window
// - stops the server it started when the app quits

const { app, BrowserWindow, Menu, dialog, session } = require('electron');
const { spawn } = require('node:child_process');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

const HOST = '127.0.0.1';
const PORT = 8787;
const BASE = `http://${HOST}:${PORT}`;

let appRoot = null;

function log(msg) {
  try {
    if (!appRoot) return;
    fs.mkdirSync(path.join(appRoot, 'out'), { recursive: true });
    fs.appendFileSync(
      path.join(appRoot, 'out', 'desktop-app.log'),
      `[${new Date().toISOString()}] ${msg}\n`
    );
  } catch { /* ignore */ }
}

let serverProc = null;
let windowRef = null;

function stopServer() {
  if (serverProc) {
    try { serverProc.kill('SIGTERM'); } catch { /* ignore */ }
    serverProc = null;
  }
}

function readJson(p) {
  try { return JSON.parse(fs.readFileSync(p, 'utf8')); } catch { return null; }
}

function looksLikeRoot(dir) {
  return !!dir
    && fs.existsSync(path.join(dir, 'm2m', 'web.py'))
    && fs.existsSync(path.join(dir, '.venv', 'bin', 'python'));
}

function findRoot() {
  const candidates = [];
  if (process.env.MOOD2MUSIC_HOME) candidates.push(process.env.MOOD2MUSIC_HOME);
  const meta = readJson(path.join(__dirname, 'project-root.json'));
  if (meta && meta.root) candidates.push(meta.root);
  candidates.push(path.resolve(__dirname, '..')); // dev mode: desktop/..
  return candidates.find(looksLikeRoot) || null;
}

function probe(timeout = 1200) {
  return new Promise((resolve) => {
    const req = http.get({ host: HOST, port: PORT, path: '/api/status', timeout }, (res) => {
      let body = '';
      res.on('data', (d) => { body += d; });
      res.on('end', () => {
        try {
          resolve(res.statusCode === 200 && typeof JSON.parse(body).sensevoice_ready === 'boolean');
        } catch {
          resolve(false);
        }
      });
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => { req.destroy(); resolve(false); });
  });
}

async function ensureServer(root) {
  if (await probe()) return { ok: true, reused: true };

  const logPath = path.join(root, 'out', 'desktop-server.log');
  fs.mkdirSync(path.dirname(logPath), { recursive: true });
  const logFd = fs.openSync(logPath, 'a');
  serverProc = spawn(
    path.join(root, '.venv', 'bin', 'python'),
    ['-m', 'm2m.web', '--no-browser', '--port', String(PORT)],
    { cwd: root, env: { ...process.env, PYTHONUNBUFFERED: '1' }, stdio: ['ignore', logFd, logFd] }
  );
  serverProc.once('exit', () => { serverProc = null; });

  const deadline = Date.now() + 30000;
  while (Date.now() < deadline) {
    if (await probe()) return { ok: true, reused: false };
    await new Promise((r) => setTimeout(r, 350));
  }
  return { ok: false, logPath };
}

function installPermissionHandler() {
  session.defaultSession.setPermissionRequestHandler((wc, permission, callback, details) => {
    const url = (details && details.requestingUrl) || (wc && wc.getURL && wc.getURL()) || '';
    const wantsMic = permission === 'media' || permission === 'audioCapture';
    callback(url.startsWith(BASE) && wantsMic);
  });
}

function createWindow() {
  windowRef = new BrowserWindow({
    width: 1000,
    height: 900,
    minWidth: 420,
    minHeight: 560,
    title: 'Mood2Music',
    backgroundColor: '#ffffff',
    show: false,
    webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true },
  });
  windowRef.once('ready-to-show', () => windowRef.show());
  windowRef.webContents.on('did-finish-load', () => {
    log(`window loaded: ${windowRef.webContents.getTitle()} | ${windowRef.webContents.getURL()}`);
  });
  windowRef.webContents.on('did-fail-load', (_e, code, desc, url) => {
    log(`load failed: ${code} ${desc} | ${url}`);
    dialog.showErrorBox('Mood2Music', `页面加载失败 (${code} ${desc})\n${url}`);
  });
  windowRef.loadURL(BASE);
  windowRef.on('closed', () => { windowRef = null; });
}

function buildMenu() {
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    {
      label: 'Mood2Music',
      submenu: [
        { role: 'about' }, { type: 'separator' },
        { role: 'hide' }, { role: 'hideOthers' }, { role: 'unhide' },
        { type: 'separator' }, { role: 'quit' },
      ],
    },
    { role: 'editMenu' },
    { role: 'viewMenu' },
    { role: 'windowMenu' },
  ]));
}

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (windowRef) {
      if (windowRef.isMinimized()) windowRef.restore();
      windowRef.focus();
    }
  });

  app.whenReady().then(async () => {
    const root = findRoot();
    if (!root) {
      dialog.showErrorBox(
        'Mood2Music',
        '找不到 Mood2Music 项目目录（需要 m2m/web.py 和 .venv）。\n可设置 MOOD2MUSIC_HOME 环境变量后重试。'
      );
      app.quit();
      return;
    }
    appRoot = root;
    log(`app starting; project root = ${root}`);
    const res = await ensureServer(root);
    if (!res.ok) {
      dialog.showErrorBox('Mood2Music 启动失败', `本地服务没有启动起来。\n日志：${res.logPath}`);
      app.quit();
      return;
    }
    log(`local server ready (${res.reused ? 'reused existing' : 'started by app'})`);
    installPermissionHandler();
    buildMenu();
    createWindow();
  });

  app.on('window-all-closed', () => { app.quit(); });
  app.on('before-quit', stopServer);
  process.on('exit', stopServer);
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGHUP']) {
    process.on(sig, () => { stopServer(); app.quit(); });
  }
}
