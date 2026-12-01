import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { buildDependencyLayout } from '../src/matters/web_assets/cloud-layout.js';

const nodes = ids => ids.map(id => ({id}));
const edges = pairs => pairs.map(([source, target]) => ({source, target}));
const point = (layout, id) => layout.nodes[id];

function finite(layout) {
  for (const value of Object.values(layout.nodes)) {
    for (const axis of ['x', 'y', 'z']) assert.ok(Number.isFinite(value[axis]), `finite ${axis}`);
    assert.ok(Number.isInteger(value.rank) && value.rank >= 0);
    assert.ok(Math.abs(value.z) <= 6, 'depth remains shallow at every rank');
  }
  assert.deepEqual(layout.topics, {});
}

function aboveDependencies(layout, pairs) {
  for (const [source, target] of pairs) {
    assert.ok(point(layout, source).rank < point(layout, target).rank, `${source} precedes ${target}`);
    assert.ok(point(layout, source).y > point(layout, target).y, `${source} is above ${target}`);
  }
}

function freeze(value) {
  if (value && typeof value === 'object') {
    Object.freeze(value);
    for (const child of Object.values(value)) freeze(child);
  }
  return value;
}

test('forks, diamonds and multiple roots use longest prerequisite paths', () => {
  const pairs = [
    ['first', 'left'], ['first', 'right'], ['left', 'join'], ['right', 'join'],
    ['join', 'finish'], ['second_root', 'finish'], ['first', 'finish'],
  ];
  const layout = buildDependencyLayout(nodes(['first', 'second_root', 'left', 'right', 'join', 'finish']), edges(pairs));
  finite(layout);
  aboveDependencies(layout, pairs);
  assert.equal(point(layout, 'first').rank, 0);
  assert.equal(point(layout, 'second_root').rank, 0);
  assert.equal(point(layout, 'finish').rank, 3, 'a shortcut edge cannot shorten a dependent rank');
  assert.equal(point(layout, 'left').y, point(layout, 'right').y);
  assert.ok(Math.abs(point(layout, 'left').x - point(layout, 'right').x) >= 72 - 1e-8);
});

test('sibling ordering removes an avoidable crossing within one connected graph', () => {
  const pairs = [['root', 'a'], ['root', 'b'], ['a', 'd'], ['b', 'c'], ['c', 'finish'], ['d', 'finish']];
  const layout = buildDependencyLayout(nodes(['root', 'a', 'b', 'c', 'd', 'finish']), edges(pairs));
  aboveDependencies(layout, pairs);
  assert.ok((point(layout, 'a').x - point(layout, 'b').x) * (point(layout, 'd').x - point(layout, 'c').x) > 0);
  assert.ok(Math.abs(point(layout, 'a').x - point(layout, 'd').x) < 1e-8, 'connected siblings align across ranks');
  assert.ok(Math.abs(point(layout, 'b').x - point(layout, 'c').x) < 1e-8);
});

test('actual edges group components; names and incidental neighbor fields do not', () => {
  const data = [
    {id:'same_topic_one', prerequisites:['same_topic_two'], dependents:[]},
    {id:'same_topic_two', prerequisites:[], dependents:['same_topic_one']},
    {id:'unrelated_words', prerequisites:[], dependents:[]},
  ];
  const layout = buildDependencyLayout(data, edges([['unrelated_words', 'same_topic_one']]));
  assert.equal(point(layout, 'unrelated_words').component, point(layout, 'same_topic_one').component);
  assert.notEqual(point(layout, 'same_topic_one').component, point(layout, 'same_topic_two').component);
  aboveDependencies(layout, [['unrelated_words', 'same_topic_one']]);
  assert.equal(point(layout, 'same_topic_two').rank, 0);
});

test('disconnected chains have separate bounds while isolated graphs pack compactly', () => {
  const pairs = [['a1', 'a2'], ['a2', 'a3'], ['b1', 'b2'], ['b2', 'b3']];
  const layout = buildDependencyLayout(nodes(['a1', 'a2', 'a3', 'b1', 'b2', 'b3']), edges(pairs));
  aboveDependencies(layout, pairs);
  const a = ['a1', 'a2', 'a3'].map(id => point(layout, id));
  const b = ['b1', 'b2', 'b3'].map(id => point(layout, id));
  assert.ok(Math.abs(a[0].x - b[0].x) >= 96, 'disconnected columns are separated');
  assert.ok(Math.hypot(a[0].x - a[1].x, a[0].y - a[1].y) < Math.abs(a[0].x - b[0].x));
  const isolated = buildDependencyLayout(nodes(Array.from({length:100}, (_, index) => `isolated_${index}`)), []);
  const values = Object.values(isolated.nodes);
  const width = Math.max(...values.map(value => value.x)) - Math.min(...values.map(value => value.x));
  const height = Math.max(...values.map(value => value.y)) - Math.min(...values.map(value => value.y));
  assert.ok(width > 0 && height > 0 && Math.max(width, height) / Math.min(width, height) < 2);
  assert.ok(Math.max(width, height) < 2000, 'isolated nodes do not make a distant row of outliers');
  for (let first = 0; first < values.length; first++) for (let second = first + 1; second < values.length; second++) {
    assert.ok(Math.hypot(values[first].x - values[second].x, values[first].y - values[second].y, values[first].z - values[second].z) >= 72 - 1e-8);
  }
});

test('truth, labels and input ordering preserve exact coordinates without mutating inputs', () => {
  const data = nodes(['r', 'a', 'b', 'finish']);
  const links = edges([['r', 'a'], ['r', 'b'], ['a', 'finish'], ['b', 'finish']]);
  const before = structuredClone({data, links});
  freeze(data); freeze(links);
  const first = buildDependencyLayout(data, links);
  const reordered = data.toReversed().map(node => ({...node, label:'Changed label', resolved:true, actionable:false, selected:true}));
  const second = buildDependencyLayout(reordered, links.toReversed().map(link => ({source:{id:link.source}, target:{id:link.target}})));
  assert.deepEqual(second, first);
  assert.deepEqual({data, links}, before);
  assert.deepEqual(buildDependencyLayout(data, links, first), first);
});

test('saved topic geometry and malformed coordinates cannot override dependency ranks', () => {
  const data = nodes(['root', 'finish']), links = edges([['root', 'finish']]);
  const initial = buildDependencyLayout(data, links);
  for (const saved of [null, [], {nodes:{root:{x:Infinity, y:-9000, z:'bad', rank:50, topic:'old topic'}}}, {nodes:{root:{x:1000, y:-1000, z:90000}, finish:{x:0, y:1000, z:-90000}}}, {get nodes() { throw new Error('untrusted old storage'); }}]) {
    assert.deepEqual(buildDependencyLayout(data, links, saved), initial);
  }
  const changed = buildDependencyLayout(data, edges([['finish', 'root']]), initial);
  aboveDependencies(changed, [['finish', 'root']]);
  assert.notEqual(point(changed, 'root').rank, point(initial, 'root').rank);
});

test('empty, duplicate, isolated and missing edge inputs remain finite and deterministic', () => {
  assert.deepEqual(buildDependencyLayout([]).nodes, {});
  assert.deepEqual(buildDependencyLayout(null, null).nodes, {});
  const data = [{id:'only'}, {id:'only'}, null, {}, {id:42}];
  const links = [{source:'only', target:'missing'}, {source:'missing', target:'only'}, null, {}];
  const layout = buildDependencyLayout(data, links);
  assert.deepEqual(Object.keys(layout.nodes), ['only']);
  finite(layout);
  assert.deepEqual(layout, buildDependencyLayout([{id:'only'}], []));
  const duplicateEdges = buildDependencyLayout(nodes(['a', 'b']), [['a', 'b'], {source:'a', target:'b'}]);
  assert.deepEqual(duplicateEdges, buildDependencyLayout(nodes(['b', 'a']), [['a', 'b']]));
});

test('cycles are a finite layout fallback and do not hide downstream prerequisites', () => {
  const pairs = [['upstream', 'a'], ['a', 'b'], ['b', 'a'], ['b', 'finish'], ['self', 'self']];
  const layout = buildDependencyLayout(nodes(['upstream', 'a', 'b', 'finish', 'self']), edges(pairs));
  finite(layout);
  assert.equal(point(layout, 'a').rank, point(layout, 'b').rank);
  assert.equal(point(layout, 'a').cyclic, true);
  assert.equal(point(layout, 'b').cyclic, true);
  assert.equal(point(layout, 'self').cyclic, true);
  assert.equal(point(layout, 'finish').cyclic, false);
  aboveDependencies(layout, [['upstream', 'a'], ['b', 'finish']]);
  assert.deepEqual(layout, buildDependencyLayout(nodes(['self', 'finish', 'b', 'a', 'upstream']), edges(pairs.toReversed())));
});

test('long chains and wide layers avoid recursive traversal and unbounded settling', () => {
  const chain = Array.from({length:4000}, (_, index) => `n_${String(index).padStart(4, '0')}`);
  const chainEdges = chain.slice(1).map((id, index) => [chain[index], id]);
  const layout = buildDependencyLayout(nodes(chain), chainEdges);
  assert.equal(Object.keys(layout.nodes).length, chain.length);
  assert.equal(point(layout, chain.at(-1)).rank, chain.length - 1);
  aboveDependencies(layout, chainEdges);
  finite(layout);
  const children = Array.from({length:250}, (_, index) => `child_${index}`);
  const fork = buildDependencyLayout(nodes(['root', ...children]), children.map(id => ['root', id]));
  const ordered = children.map(id => point(fork, id)).sort((a, b) => a.x - b.x);
  for (let index = 1; index < ordered.length; index++) assert.ok(ordered[index].x - ordered[index - 1].x >= 72 - 1e-8);
  assert.equal(fork.settleIterations, 20);
});

for (const example of ['matters.example.json', 'creativity_matters_graph/creativity_graph.json']) {
  test(`repository example respects every dependency: ${example}`, () => {
    const graph = JSON.parse(fs.readFileSync(new URL(`../examples/${example}`, import.meta.url), 'utf8'));
    const layout = buildDependencyLayout(nodes(graph.matters), graph.dependencies);
    finite(layout);
    aboveDependencies(layout, graph.dependencies);
    assert.equal(Object.keys(layout.nodes).length, graph.matters.length);
  });
}
