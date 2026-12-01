const STOP_WORDS = new Set(`a an and as at be build bring capture clarify close co define develop do figure findings for general get global graph home in increase into issue launch make of on online out paid pipeline portfolio profitable proof public publish purpose realize recruit resolve secure seed set setup skill slide style system the to transformation turn validate vehicle verify web website with write again account ad builder catalogue communication composition concept contract deal feedback intention junior musicians offer paper proposal quality research revenue sponsorship`.split(/\s+/));

/** Display-only satellites; ownership never adds a prerequisite to the graph. */
export function projectConditionNodes(nodes, edges, positions={}, {showConditions=false,matterIds=[]}={}) {
  if(!showConditions)return {nodes,edges};
  const used=new Set([...nodes.map(node=>node.id),...matterIds]),conditions=[],ownership=[];
  const pointFor=id=>positions instanceof Map?positions.get(id):positions[id];
  const finite=point=>point&&['x','y','z'].every(axis=>Number.isFinite(point[axis]));
  const occupied=nodes.map(node=>pointFor(node.id)).filter(finite).map(point=>({...point,radius:8}));
  for(const parent of [...nodes].sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0)){
    const origin=pointFor(parent.id);
    if(!finite(origin))continue;
    (parent.conditions||[]).forEach((condition,index)=>{
      const base=`@condition:${JSON.stringify([parent.id,index])}`;
      let id=base,suffix=0;
      while(used.has(id))id=`${base}:${++suffix}`;
      used.add(id);
      const phase=hash(parent.id)*Math.PI*2;
      let point;
      for(let attempt=0;attempt<64;attempt++){
        const angle=phase+(index+attempt)*2.399963229728653;
        const radius=34+10*Math.sqrt(index)+attempt*4;
        point={x:origin.x+Math.cos(angle)*radius,y:origin.y+Math.sin(angle)*radius,z:origin.z+Math.sin(angle*0.7)*10};
        if(!occupied.some(other=>Math.hypot(point.x-other.x,point.y-other.y,point.z-other.z)<other.radius+7))break;
      }
      occupied.push({...point,radius:3.36});
      conditions.push({id,type:'condition',matterId:parent.id,conditionIndex:index,truth:condition.truth===true,label:condition.label,
        ...point,fx:point.x,fy:point.y,fz:point.z,position:{...point}});
      ownership.push({source:parent.id,target:id,type:'ownership',directed:false});
    });
  }
  return {nodes:[...nodes,...conditions],edges:[...edges,...ownership]};
}

function hash(text) {
  let value = 2166136261;
  for (const char of text) value = Math.imul(value ^ char.codePointAt(0), 16777619);
  return (value >>> 0) / 4294967296;
}

export function readableLabel(value) {
  const words = value.replaceAll('_', ' ');
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function validPoint(point) {
  return point && ['x', 'y', 'z'].every(axis => Number.isFinite(point[axis]) && Math.abs(point[axis]) < 100000);
}

function topicWords(node) {
  return [...new Set(node.id.toLowerCase().split(/[^\p{L}\p{N}]+/u)
    .filter(word => word.length > 3 && !STOP_WORDS.has(word)))];
}

function topicAssignments(nodes) {
  const counts = new Map();
  const words = new Map(nodes.map(node => [node.id, topicWords(node)]));
  for (const terms of words.values()) for (const term of terms) counts.set(term, (counts.get(term) || 0) + 1);
  const result = new Map();
  for (const node of nodes) {
    const candidates = words.get(node.id).filter(word => counts.get(word) > 1);
    candidates.sort((a, b) => counts.get(b) - counts.get(a) || a.localeCompare(b));
    if (candidates.length) result.set(node.id, candidates[0]);
  }
  // Unnamed branches can use a nearby named topic without adding a graph edge.
  for (let pass = 0; pass < nodes.length; pass++) {
    const additions = [];
    for (const node of nodes) {
      if (result.has(node.id)) continue;
      const adjacent = [...(node.dependents || []), ...(node.prerequisites || [])];
      const topic = adjacent.map(id => result.get(id)).find(Boolean);
      if (topic) additions.push([node.id, topic]);
    }
    if (!additions.length) break;
    for (const [id, topic] of additions) result.set(id, topic);
  }
  return result;
}

function centerFor(topic, existing) {
  let best, bestDistance = -1;
  for (let attempt = 0; attempt < 80; attempt++) {
    const azimuth = hash(`${topic}:a:${attempt}`) * Math.PI * 2;
    const elevation = (hash(`${topic}:e:${attempt}`) - 0.5) * 1.5;
    const radius = 250 + Math.sqrt(existing.length) * 32;
    const point = {
      x: Math.cos(azimuth) * Math.cos(elevation) * radius,
      y: Math.sin(elevation) * radius,
      z: Math.sin(azimuth) * Math.cos(elevation) * radius
    };
    const distance = Math.min(...existing.map(p => Math.hypot(p.x - point.x, p.y - point.y, p.z - point.z)));
    if (distance > bestDistance) { best = point; bestDistance = distance; }
    if (distance > 260) break;
  }
  return best;
}

export function buildCloudLayout(nodes, saved = {}) {
  const ordered = [...nodes].sort((a, b) => a.id.localeCompare(b.id));
  const inferred = topicAssignments(ordered);
  const points = new Map();
  const topics = new Map();
  for (const node of ordered) {
    const point = saved.nodes?.[node.id];
    if (validPoint(point) && typeof point.topic === 'string' && point.topic.length < 200) points.set(node.id, point);
  }
  const memberships = new Map(ordered.map(node => [node.id, points.get(node.id)?.topic || inferred.get(node.id) || 'other matters']));
  for (const topic of [...new Set(memberships.values())].sort()) {
    const savedCenter = saved.topics?.[topic];
    if (validPoint(savedCenter)) topics.set(topic, {x:savedCenter.x, y:savedCenter.y, z:savedCenter.z});
  }
  for (const topic of [...new Set(memberships.values())].sort()) {
    if (!topics.has(topic)) topics.set(topic, centerFor(topic, [...topics.values()]));
  }
  for (const node of ordered) {
    if (points.has(node.id)) continue;
    const topic = memberships.get(node.id), center = topics.get(topic);
    const angle = hash(`${node.id}:angle`) * Math.PI * 2;
    const radius = 42 + hash(`${node.id}:radius`) * 65;
    let point = {
      topic,
      x: center.x + Math.cos(angle) * radius,
      y: center.y + (hash(`${node.id}:height`) - 0.5) * 90 + Math.min(node.overview?.depth || 0, 5) * 12,
      z: center.z + Math.sin(angle) * radius
    };
    for (let attempt = 0; attempt < 30; attempt++) {
      if ([...points.values()].every(p => Math.hypot(p.x-point.x,p.y-point.y,p.z-point.z) > 28)) break;
      point = {...point, x:point.x+Math.cos(angle+attempt)*24, y:point.y+16, z:point.z+Math.sin(angle+attempt)*24};
    }
    points.set(node.id, point);
  }
  return {nodes:Object.fromEntries(points), topics:Object.fromEntries(topics)};
}

const DEPENDENCY_SLOT = 72;
const DEPENDENCY_LAYER = 88;
const DEPENDENCY_COMPONENT_GAP = 96;
const dependencyCompare = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const endpointId = endpoint => typeof endpoint === 'string' ? endpoint : endpoint?.id;

// Find strongly connected groups without recursion. Cycles cannot be layered
// strictly, but a damaged graph must not hang or overflow the browser stack.
// Graph validation remains in the engine; only the layout groups such nodes.
function dependencyRanks(ids, outgoing, incoming) {
  const visited = new Set(), finished = [];
  for (const id of ids) {
    if (visited.has(id)) continue;
    visited.add(id);
    const stack = [[id, 0]];
    while (stack.length) {
      const frame = stack[stack.length - 1], adjacent = outgoing.get(frame[0]);
      if (frame[1] < adjacent.length) {
        const next = adjacent[frame[1]++];
        if (!visited.has(next)) { visited.add(next); stack.push([next, 0]); }
      } else {
        finished.push(frame[0]); stack.pop();
      }
    }
  }
  const groupOf = new Map(), groups = [];
  for (let cursor = finished.length - 1; cursor >= 0; cursor--) {
    const id = finished[cursor];
    if (groupOf.has(id)) continue;
    const group = groups.length, members = [], pending = [id];
    groupOf.set(id, group);
    for (let index = 0; index < pending.length; index++) {
      const next = pending[index]; members.push(next);
      for (const previous of incoming.get(next)) {
        if (!groupOf.has(previous)) { groupOf.set(previous, group); pending.push(previous); }
      }
    }
    members.sort(dependencyCompare);
    groups.push({members, children:new Set(), indegree:0, rank:0});
  }
  for (const id of ids) for (const target of outgoing.get(id)) {
    const sourceGroup = groupOf.get(id), targetGroup = groupOf.get(target);
    if (sourceGroup === targetGroup || groups[sourceGroup].children.has(targetGroup)) continue;
    groups[sourceGroup].children.add(targetGroup); groups[targetGroup].indegree++;
  }
  const compareGroup = (a, b) => dependencyCompare(groups[a].members[0], groups[b].members[0]);
  const ready = groups.map((group, index) => group.indegree === 0 ? index : -1).filter(index => index >= 0).sort(compareGroup);
  for (let cursor = 0; cursor < ready.length; cursor++) {
    const group = groups[ready[cursor]];
    for (const target of [...group.children].sort(compareGroup)) {
      groups[target].rank = Math.max(groups[target].rank, group.rank + 1);
      if (--groups[target].indegree === 0) ready.push(target);
    }
  }
  const ranks = new Map(), cyclic = new Set();
  for (const id of ids) {
    const group = groups[groupOf.get(id)];
    ranks.set(id, group.rank);
    if (group.members.length > 1 || outgoing.get(id).includes(id)) cyclic.add(id);
  }
  return {ranks, cyclic};
}

// Move a fixed sibling order toward its connected nodes while keeping at least
// one slot between neighbors. Merging colliding runs avoids a left/right bias
// and takes linear time even for a very wide layer.
function separatedPositions(desired) {
  const blocks = [];
  for (let index = 0; index < desired.length; index++) {
    blocks.push({start:index, end:index, sum:desired[index] - index * DEPENDENCY_SLOT, count:1});
    while (blocks.length > 1) {
      const right = blocks[blocks.length - 1], left = blocks[blocks.length - 2];
      if (left.sum / left.count <= right.sum / right.count) break;
      blocks.splice(blocks.length - 2, 2, {start:left.start, end:right.end, sum:left.sum + right.sum, count:left.count + right.count});
    }
  }
  const result = [];
  for (const block of blocks) for (let index = block.start; index <= block.end; index++) {
    result[index] = block.sum / block.count + index * DEPENDENCY_SLOT;
  }
  return result;
}

function settleDependencyComponent(members, ranks, outgoing, incoming, neighbors) {
  const layers = new Map();
  for (const id of members) {
    const rank = ranks.get(id);
    if (!layers.has(rank)) layers.set(rank, []);
    layers.get(rank).push(id);
  }
  const orderedRanks = [...layers.keys()].sort((a, b) => a - b);
  let positions = new Map();
  const slots = layer => layer.forEach((id, index) => positions.set(id, (index - (layer.length - 1) / 2) * DEPENDENCY_SLOT));
  for (const layer of layers.values()) slots(layer);
  // Alternating parent/child barycenters reduce edge crossing. Nothing here
  // depends on matter names, truth, selection, filtering or input array order.
  for (let pass = 0; pass < 8; pass++) {
    const downward = pass % 2 === 0;
    for (const rank of downward ? orderedRanks : [...orderedRanks].reverse()) {
      const layer = layers.get(rank), adjacent = downward ? incoming : outgoing;
      const scores = new Map(layer.map(id => {
        const connected = adjacent.get(id).filter(other => downward ? ranks.get(other) < rank : ranks.get(other) > rank);
        return [id, connected.length ? connected.reduce((sum, other) => sum + positions.get(other), 0) / connected.length : positions.get(id)];
      }));
      layer.sort((a, b) => scores.get(a) - scores.get(b) || dependencyCompare(a, b));
      slots(layer);
    }
  }
  // Bounded offline springs with sibling repulsion. Only x settles; vertical
  // ranks are exact and depth stays small. The renderer receives fixed points.
  for (let pass = 0; pass < 20; pass++) {
    const next = new Map();
    for (const layer of layers.values()) {
      const desired = layer.map(id => {
        let sum = 0, weight = 0;
        for (const other of neighbors.get(id)) {
          const value = 1 / Math.max(1, Math.abs(ranks.get(id) - ranks.get(other)));
          sum += positions.get(other) * value; weight += value;
        }
        return weight ? positions.get(id) * 0.55 + (sum / weight) * 0.45 : positions.get(id);
      });
      separatedPositions(desired).forEach((value, index) => next.set(layer[index], value));
    }
    positions = next;
  }
  let minimum = Infinity, maximum = -Infinity;
  for (const value of positions.values()) { minimum = Math.min(minimum, value); maximum = Math.max(maximum, value); }
  const center = (minimum + maximum) / 2, depth = orderedRanks[orderedRanks.length - 1];
  return {id:members[0], members, layers, positions, center, depth, width:maximum - minimum + DEPENDENCY_SLOT, height:depth * DEPENDENCY_LAYER + DEPENDENCY_LAYER};
}

/** Fixed, shallow dependency geometry for hosted graphs.
 *
 * Edges are prerequisite source -> dependent target. Acyclic graphs use longest
 * path ranks, so every prerequisite is above its dependent. Invalid endpoints
 * are ignored; strongly connected groups receive a finite shared rank.
 * Saved topic/coordinate data is deliberately not reused: deterministic full
 * topology gives the same positions across truth/order changes, without old
 * storage overriding the dependency constraints. Camera persistence is separate.
 */
export function buildDependencyLayout(nodes, edges, saved = {}) {
  const ids = [...new Set((Array.isArray(nodes) ? nodes : []).map(endpointId).filter(id => typeof id === 'string' && id.length))].sort(dependencyCompare);
  const known = new Set(ids), uniqueEdges = new Map();
  for (const edge of Array.isArray(edges) ? edges : []) {
    const source = endpointId(Array.isArray(edge) ? edge[0] : edge?.source);
    const target = endpointId(Array.isArray(edge) ? edge[1] : edge?.target);
    if (known.has(source) && known.has(target)) uniqueEdges.set(JSON.stringify([source, target]), [source, target]);
  }
  const outgoing = new Map(ids.map(id => [id, []])), incoming = new Map(ids.map(id => [id, []]));
  for (const [source, target] of [...uniqueEdges.values()].sort((a, b) => dependencyCompare(a[0], b[0]) || dependencyCompare(a[1], b[1]))) {
    outgoing.get(source).push(target); incoming.get(target).push(source);
  }
  const neighbors = new Map(ids.map(id => [id, [...new Set([...outgoing.get(id), ...incoming.get(id)])].sort(dependencyCompare)]));
  const {ranks, cyclic} = dependencyRanks(ids, outgoing, incoming);
  const seen = new Set(), components = [];
  for (const id of ids) {
    if (seen.has(id)) continue;
    const members = [id]; seen.add(id);
    for (let cursor = 0; cursor < members.length; cursor++) for (const other of neighbors.get(members[cursor])) {
      if (!seen.has(other)) { seen.add(other); members.push(other); }
    }
    members.sort(dependencyCompare);
    components.push(settleDependencyComponent(members, ranks, outgoing, incoming, neighbors));
  }
  const result = new Map();
  if (components.length) {
    // Balanced columns keep small disconnected graphs near a long component,
    // rather than placing all isolated matters on one distant row.
    const count = Math.ceil(Math.sqrt(components.length));
    const columns = Array.from({length:count}, () => ({width:0, height:0, components:[]}));
    components.sort((a, b) => b.height - a.height || b.width - a.width || dependencyCompare(a.id, b.id));
    for (const component of components) {
      let column = columns[0];
      for (const candidate of columns) if (candidate.height < column.height) column = candidate;
      if (column.components.length) column.height += DEPENDENCY_COMPONENT_GAP;
      column.height += component.height;
      column.width = Math.max(column.width, component.width);
      column.components.push(component);
    }
    const totalWidth = columns.reduce((sum, column) => sum + column.width, 0) + (columns.length - 1) * DEPENDENCY_COMPONENT_GAP;
    let left = -totalWidth / 2;
    for (const column of columns) {
      const x = left + column.width / 2;
      let top = column.height / 2;
      for (const component of column.components) {
        const y = top - component.height / 2;
        for (const [rank, layer] of component.layers) layer.forEach((id, index) => result.set(id, {
          x:x + component.positions.get(id) - component.center,
          y:y + (component.depth / 2 - rank) * DEPENDENCY_LAYER,
          z:((rank + index) % 3 - 1) * 6,
          rank, component:component.id, cyclic:cyclic.has(id)
        }));
        top -= component.height + DEPENDENCY_COMPONENT_GAP;
      }
      left += column.width + DEPENDENCY_COMPONENT_GAP;
    }
  }
  return {nodes:Object.fromEntries(ids.map(id => [id, result.get(id)])), topics:{}, mode:'dependency', version:1, settleIterations:20};
}
