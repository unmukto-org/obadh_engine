'use client';
// The page is rendered on the server first, so importing the library there must be safe.
import { useEffect } from 'react';
import { run } from '../src/app.js';

export default function Page() {
  useEffect(() => {
    run();
  }, []);
  return (
    <main>
      <textarea id="field" />
      <obadh-bar id="bar" />
    </main>
  );
}
