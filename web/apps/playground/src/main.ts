// The page's entry: the editor, mounted over the empty frame index.html draws so the page has its
// final shape before this script runs.
import { defineObadhBar } from 'obadh-engine/input';
import { mount } from 'svelte';
import Playground from './components/Playground.svelte';
import { playground } from './copy';
import './styles/playground.css';

// The candidate window's element is registered before anything renders: WebKit does not upgrade
// an element a template made before its definition existed.
defineObadhBar();

const root = document.getElementById('app');
if (!root) throw new Error('index.html has no #app');
root.replaceChildren();
mount(Playground, { target: root, props: { copy: playground } });
