// Writes the test bundle (tests/support/bundle.rs) under target/, once per run.
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';

export const root = join(import.meta.dirname, '..', '..', '..', '..');
export const fixtureDir = join(root, 'target', 'web-test-bundle');

export default function setup(): void {
  execFileSync('cargo', ['run', '--locked', '--quiet', '--example', 'fixture_bundle', '--', fixtureDir], {
    cwd: root,
    stdio: 'inherit',
  });
}
