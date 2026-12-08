// Keep the entry point the same for the Node, Python and Blender stages.
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const runner = fileURLToPath(new URL('./capture.py', import.meta.url));
const result = spawnSync('nice', ['-n', '10', process.env.CAPTURE_PYTHON || 'python3',
  '-B', runner, ...process.argv.slice(2)], { stdio: 'inherit' });
if (result.error) console.error(result.error.message);
process.exitCode = result.status ?? 1;
