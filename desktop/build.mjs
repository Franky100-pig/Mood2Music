import { packager } from '@electron/packager';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const dir = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(dir, '..');
const aceRoot = path.resolve(root, '..', 'ACE-Step-1.5');
// extraResource copies a directory's CONTENTS into Resources/, so the staging
// directory itself must be named "bundle" to produce Resources/bundle/.
const bundle = path.join(dir, 'bundle');
const dist = path.join(dir, 'dist');

function copyDir(src, dst, ignore) {
  if (!fs.existsSync(src)) throw new Error(`missing source: ${src}`);
  fs.cpSync(src, dst, {
    recursive: true,
    filter: (p) => !ignore.some((re) => re.test(p)),
  });
}

// Build a self-contained source bundle Resources/bundle:
//   Mood2Music (m2m, scripts, assets, requirements.txt) + ACE-Step-1.5 source
// Model weights and Python venvs are downloaded on first run by scripts/bootstrap.py.
fs.mkdirSync(bundle, { recursive: true });
const skip = /(\.venv|checkpoints|\.git|__pycache__|\.DS_Store|\/out\/|\/samples\/|\/site\/|\/desktop\/)/;
for (const item of ['m2m', 'scripts', 'assets', 'requirements.txt', 'README.md']) {
  const s = path.join(root, item);
  const d = path.join(bundle, item);
  if (fs.statSync(s).isDirectory()) copyDir(s, d, [skip]);
  else fs.copyFileSync(s, d);
}
// Only what ACE-Step needs to run: package sources + uv frozen lock.
const aceDst = path.join(bundle, 'ACE-Step-1.5');
fs.mkdirSync(aceDst, { recursive: true });
copyDir(path.join(aceRoot, 'acestep'), path.join(aceDst, 'acestep'), [skip]);
for (const f of ['cli.py', 'pyproject.toml', 'uv.lock', 'LICENSE']) {
  fs.copyFileSync(path.join(aceRoot, f), path.join(aceDst, f));
}
console.log('Bundle staged:', bundle);

const built = await packager({
  dir,
  out: dist,
  name: 'Mood2Music',
  appBundleId: 'app.mood2music.desktop',
  appCategoryType: 'public.app-category.music',
  platform: 'darwin',
  arch: process.arch,
  overwrite: true,
  icon: path.join(dir, 'assets', 'icon.icns'),
  extraResource: [bundle],
  electronZipDir: path.join(process.env.HOME, 'Library', 'Caches', 'electron'),
  ignore: [
    /^\/dist($|\/)/,
    /^\/\.bundle($|\/)/,
    /^\/node_modules($|\/)/,
    /^\/build\.mjs$/,
    /^\/make_icon\.py$/,
    /^\/package-lock\.json$/,
    /^\/project-root\.json$/,  // never ship the developer's absolute path
  ],
  extendInfo: {
    NSMicrophoneUsageDescription:
      'Mood2Music uses the microphone to record your voice locally for emotion recognition and music generation.',
    NSHighResolutionCapable: true,
  },
});

console.log('Built:', built.join(', '));

// Produce a distributable .dmg from the built .app
const appPath = built[0];
const dmgPath = path.join(dist, 'Mood2Music-0.2.0-darwin-arm64.dmg');
try {
  execFileSync('hdiutil', ['create', '-volname', 'Mood2Music', '-srcfolder', appPath,
    '-ov', '-format', 'UDZO', dmgPath], { stdio: 'inherit' });
  console.log('DMG:', dmgPath, `${(fs.statSync(dmgPath).size / 1e6).toFixed(1)} MB`);
} catch (e) {
  console.warn('DMG creation failed:', e.message);
}
