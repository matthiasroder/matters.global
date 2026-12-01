# Shared 3D browser asset

The committed ES module bundles `3d-force-graph` 1.80.0 and its runtime
dependencies, including Three.js. Both hosted and local renderers load it from
Matters itself. The hosted site's same-origin script policy stays unchanged;
rendering requires no CDN request. End users do not need Node or npm.

To reproduce the asset, run from this directory:

```sh
npm ci
npm run build
```

The lockfile pins the complete dependency tree. The build extracts the three
libraries' static stylesheets into a CSS file instead of injecting inline styles,
and writes the runtime packages' license texts beside the module. Commit the generated files
when deliberately updating dependencies. Python wheels and the Cloud image
include those files; deployment does not run npm.
