import { packager } from '@electron/packager';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const dir = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(dir, '..');

// The packaged app lives inside desktop/dist/..., far from the repo, so write
// the resolved project root next to main.js for runtime lookup.
fs.writeFileSync(path.join(dir, 'project-root.json'), JSON.stringify({ root }, null, 2));

const built = await packager({
  dir,
  out: path.join(dir, 'dist'),
  name: 'Mood2Music',
  appBundleId: 'app.mood2music.desktop',
  appCategoryType: 'public.app-category.music',
  platform: 'darwin',
  arch: process.arch,
  overwrite: true,
  icon: path.join(dir, 'assets', 'icon.icns'),
  ignore: [
    /^\/dist($|\/)/,
    /^\/node_modules($|\/)/,
    /^\/build\.mjs$/,
    /^\/make_icon\.py$/,
    /^\/package-lock\.json$/,
  ],
  extendInfo: {
    NSMicrophoneUsageDescription:
      'Mood2Music uses the microphone to record your voice locally for emotion recognition and music generation.',
    NSHighResolutionCapable: true,
  },
});

console.log('Built:', built.join(', '));
