import { build } from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const destination = path.resolve(root, '../../src/matters/web_assets/vendor');
const styles = new Map();
const result = await build({
  absWorkingDir: root,
  stdin: { contents: "export { default } from '3d-force-graph';", resolveDir: root },
  bundle: true, format: 'esm', minify: true, target: 'es2020',
  legalComments: 'none', metafile: true, write: false,
  outfile: '3d-force-graph.js',
  banner: { js: '/*! 3d-force-graph 1.80.0; bundled dependencies and licenses: 3d-force-graph.LICENSES.txt */' },
  plugins: [{
    name: 'external-stylesheets',
    setup(builder) {
      builder.onLoad({ filter: /(?:3d-force-graph|three-render-objects|float-tooltip)\/dist\/[^/]+\.mjs$/ }, async args => {
        const contents = fs.readFileSync(args.path, 'utf8');
        // These pinned distributions inject a static CSS string on import.
        // Serve that exact string as CSS so the hosted CSP needs no exception.
        const match = contents.match(/var (css_\w+) = ("(?:[^"\\]|\\.)*");\s*styleInject\(\1\);/);
        if (!match) throw new Error(`Static stylesheet not found in ${args.path}`);
        styles.set(path.relative(root, args.path), JSON.parse(match[2]));
        return { contents: contents.replace(match[0], ''), loader: 'js' };
      });
    },
  }],
});
if (Object.values(result.metafile.outputs).some(output => output.imports.length)) {
  throw new Error('The browser bundle must not load external modules.');
}
if (styles.size !== 3) throw new Error('Expected all three pinned library stylesheets.');

const packages = new Map();
for (const name of Object.keys(result.metafile.inputs)) {
  if (!name.includes('node_modules/')) continue;
  let directory = path.dirname(path.resolve(root, name));
  while (directory !== path.dirname(directory)) {
    const manifest = path.join(directory, 'package.json');
    if (fs.existsSync(manifest)) {
      const metadata = JSON.parse(fs.readFileSync(manifest, 'utf8'));
      if (metadata.name && metadata.version) {
        packages.set(`${metadata.name}@${metadata.version}`, { directory, metadata });
        break;
      }
    }
    directory = path.dirname(directory);
  }
}
const notices = [];
for (const [name, { directory, metadata }] of [...packages].sort(([a], [b]) => a.localeCompare(b))) {
  const files = fs.readdirSync(directory).filter(name => /^(licen[sc]e|copying)(\.|$)/i.test(name));
  if (!files.length) throw new Error(`Missing license text for ${name}`);
  notices.push(`${name}\nLicense: ${metadata.license}\n${files.map(file => fs.readFileSync(path.join(directory, file), 'utf8').trim()).join('\n\n')}`);
}
fs.mkdirSync(destination, { recursive: true });
fs.writeFileSync(path.join(destination, '3d-force-graph.js'), result.outputFiles[0].contents);
fs.writeFileSync(path.join(destination, '3d-force-graph.css'), [...styles].sort(([a], [b]) => a.localeCompare(b)).map(([name, css]) => `/* ${name}; see 3d-force-graph.LICENSES.txt */\n${css}`).join('\n'));
fs.writeFileSync(path.join(destination, '3d-force-graph.LICENSES.txt'), notices.join('\n\n' + '='.repeat(72) + '\n\n') + '\n');
console.log(`Bundled 3d-force-graph with ${packages.size} packages; no external imports.`);
