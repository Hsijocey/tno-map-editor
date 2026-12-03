/* TNO 地图编辑器 — WebGL2 state map + canvas labels + editing panel */
'use strict';

const $ = (id) => document.getElementById(id);
const SAVE_KEY = 'tno-map-editor-v1';
const LUT_W = 128;           // state LUT width  (ids up to 128*64 = 8192)
const CLUT_W = 64;           // country LUT width (up to 4096 countries)
const GRID = 4;              // label grid downsample factor

// ------------------------------------------------------------------ state
const S = {
  W: 0, H: 0,
  sid: null,                 // Uint16Array W*H  state id per map pixel (0 = water)
  states: {},                // id -> {cn,en,flags,px,orig}
  ids: [],
  owner: new Map(),          // sid -> tag (current)
  dmz: new Set(),
  countries: new Map(),      // tag -> {cn,en,color,orig:bool,deleted:bool, idx}
  origCountries: {},         // tag -> {cn,en,color}
  tagIdx: new Map(), idxTag: [''],
  cur: null,                 // current country tag
  tool: 'browse',
  hover: 0,
  undo: [], redo: [],
  view: { x: 0, y: 0, tpp: 1 },   // map px at screen top-left, texels per device px
  showLabels: true, showStates: true, wrap: true,
  labels: [], labelsDirty: true,
};

// ------------------------------------------------------------------ helpers
const hex2rgb = (h) => { h = h.replace('#', ''); return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]; };
const rgb2hex = (r, g, b) => '#' + [r, g, b].map((v) => Math.max(0, Math.min(255, v | 0)).toString(16).padStart(2, '0')).join('');
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
function progress(msg, f) { $('ld-msg').textContent = msg; if (f != null) $('ld-fill').style.width = (f * 100) + '%'; }

function countryIdx(tag) {
  if (!S.tagIdx.has(tag)) { S.tagIdx.set(tag, S.idxTag.length); S.idxTag.push(tag); }
  return S.tagIdx.get(tag);
}
function cname(tag) { const c = S.countries.get(tag); return c ? (c.cn || tag) : tag; }

// ------------------------------------------------------------------ GL
let gl, prog, uni = {}, texStateLUT, texCountryLUT, stateLUT, countryLUT;

const VS = `#version 300 es
in vec2 a; void main(){ gl_Position = vec4(a,0.,1.); }`;

const FS = `#version 300 es
precision highp float; precision highp int;
uniform sampler2D uStates, uTerr, uSLUT, uCLUT, uAtlas, uCM, uNorm, uRiv, uCoast, uCity, uProv, uCityL;
uniform float uLights;
uniform vec2 uRes, uMap;           // canvas px, map size
uniform vec3 uView;                // x, y, tpp
uniform float uShowStates, uWrap;
out vec4 o;

int sidAt(ivec2 p){
  if (uWrap > .5) p.x = (p.x % int(uMap.x) + int(uMap.x)) % int(uMap.x);
  else if (p.x < 0 || p.x >= int(uMap.x)) return 0;
  p.y = clamp(p.y, 0, int(uMap.y) - 1);
  vec4 t = texelFetch(uStates, p, 0);
  return int(t.r * 255. + .5) * 256 + int(t.g * 255. + .5);
}
int pidAt(ivec2 p){
  p.x = (p.x % int(uMap.x) + int(uMap.x)) % int(uMap.x); p.y = clamp(p.y, 0, int(uMap.y) - 1);
  vec4 t = texelFetch(uProv, p, 0); return int(t.r * 255. + .5) * 256 + int(t.g * 255. + .5);
}
ivec4 slut(int s){ vec4 t = texelFetch(uSLUT, ivec2(s % ${LUT_W}, s / ${LUT_W}), 0); return ivec4(t * 255. + .5); }
int cidOf(int s){ if (s == 0) return 0; ivec4 l = slut(s); return l.r * 256 + l.g; }
vec3 ccol(int c){ return texelFetch(uCLUT, ivec2(c % ${CLUT_W}, c / ${CLUT_W}), 0).rgb; }

float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnoise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
float fbm(vec2 p){ float s = 0., a = .5; for (int i = 0; i < 4; i++){ s += a * vnoise(p); p *= 2.03; a *= .5; } return s; }

// ---- terrain, as gfx/FX/pdxmap.shader does it -------------------------------------------
// atlas0.dds is 4x4 tiles of 512; TERRAIN_TILE_FREQ = 128 repeats over the map height (2560) -> one tile per 20 px
int terrAt(ivec2 p){
  p.x = (p.x % int(uMap.x) + int(uMap.x)) % int(uMap.x); p.y = clamp(p.y, 0, int(uMap.y) - 1);
  int t = int(texelFetch(uTerr, p, 0).r * 255. + .5); return t > 15 ? 0 : t;
}
vec3 atlasTile(int id, vec2 rep, float lod){
  float texels = 2048. / exp2(lod), per = texels / 4.;
  vec2 f = fract(rep) * (per - 1.) / per;
  vec2 uv = (vec2(float(id % 4), float(id / 4)) + f) / 4. + .5 / texels;
  return textureLod(uAtlas, uv, lod).rgb;
}
vec3 overlay(vec3 c, vec3 o){ return mix(2. * o * c, 1. - 2. * (1. - o) * (1. - c), step(.5, o)); }
vec3 terrainDiffuse(vec2 p, float lod){
  vec2 rep = p / 20.;
  vec2 q = p - .5; ivec2 i0 = ivec2(floor(q)); vec2 f = fract(q);
  int a = terrAt(i0), b = terrAt(i0 + ivec2(1,0)), c = terrAt(i0 + ivec2(0,1)), d = terrAt(i0 + ivec2(1,1));
  vec3 ca = atlasTile(a, rep, lod), d0;
  if (a == b && a == c && a == d) d0 = ca;
  else d0 = mix(mix(ca, atlasTile(b, rep, lod), f.x), mix(atlasTile(c, rep, lod), atlasTile(d, rep, lod), f.x), f.y);
  vec3 cm = texture(uCM, p / uMap).rgb;
  return mix(d0, overlay(d0, cm), .65);           // COLORMAP_OVERLAY_STRENGTH
}
// Country colour -> on-screen colour. The game does lerp(terrain*0.45, C, 0.8)*0.75, 80% light removal,
// then TNO's blue night grade; this affine map was fitted on in-game screenshots (TNO 1.10, 14 countries,
// _ref/game/, mean err ~10/255 incl. terrain noise) and stands in for that whole chain at average terrain.
vec3 countryShade(vec3 c){
  // fitted in gamma-1.6 space on registered in-game pixels (14 countries, ~10^5 px each, err 7/255)
  // refit on 40 countries / 51 samples (p_close + p_mid): out = (A*c^g + b)^(1/h), mae 5.4/255
  c = pow(c, vec3(2.0604));
  vec3 o = vec3(.3644, .1439, .1584) * c.r + vec3(-.0371, .4019, .1207) * c.g + vec3(.05, .026, .5266) * c.b + vec3(.0156, .0984, .2343);
  return pow(clamp(o, 0., 1.), vec3(1. / 1.2189));
}

vec4 bspl(float t){ float s = 1. - t;
  return vec4(s*s*s, 4. - 6.*t*t + 3.*t*t*t, 4. - 6.*s*s + 3.*s*s*s, t*t*t) / 6.; }

// best-of-4 partition: returns (winner, margin) where margin = wBest - wSecond
void part4(int v0, int v1, int v2, int v3, vec4 w, out int best, out float margin){
  int vs[4] = int[4](v0, v1, v2, v3);
  float bw = -1., sw = 0.; best = v0;
  for (int i = 0; i < 4; i++){
    float s = 0.;
    for (int j = 0; j < 4; j++) if (vs[j] == vs[i]) s += w[j];
    if (vs[i] != best && s > bw) { if (bw >= 0.) sw = max(sw, bw); bw = s; best = vs[i]; }
    else if (vs[i] == best) { bw = max(bw, s); }
    else sw = max(sw, s);
  }
  // recompute second best robustly
  sw = 0.;
  for (int i = 0; i < 4; i++) if (vs[i] != best) { float s = 0.; for (int j = 0; j < 4; j++) if (vs[j] == vs[i]) s += w[j]; sw = max(sw, s); }
  margin = bw - sw;
}

void main(){
  vec2 fc = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);
  vec2 p = uView.xy + fc * uView.z;              // map texel coords (y down)
  if (p.y < 0. || p.y >= uMap.y || (uWrap < .5 && (p.x < 0. || p.x >= uMap.x))) { o = vec4(0., .035, .13, 1.); return; }
  float tpp = uView.z;
  int sid, cid; float sEdge = 0., cEdge = 0., cGrad = 0., pEdge = 0.;
  if (tpp < 1.0) {
    // 4x4 cubic B-spline weighted vote -> smooth curved borders/coasts instead of pixel stairs
    vec2 q = p - .5; ivec2 i0 = ivec2(floor(q)) - ivec2(1); vec2 f = fract(q);
    vec4 wx = bspl(f.x), wy = bspl(f.y);
    int S[16]; int C[16]; int P[16]; float W[16];
    for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
      int k = j * 4 + i; S[k] = sidAt(i0 + ivec2(i, j)); C[k] = cidOf(S[k]); P[k] = pidAt(i0 + ivec2(i, j)); W[k] = wx[i] * wy[j];
    }
    // vote among LAND cells only: water is decided by the heightmap contour below, so borders run right up to it
    float WS[16]; float WC[16]; float WP[16];
    float bs = 0., ss = 0., bc = 0., sc = 0., bp = 0., sp = 0.; sid = 0; cid = 0; int pid = 0;
    for (int k = 0; k < 16; k++) {
      float ws = 0., wc = 0., wp = 0.;
      if (S[k] != 0) for (int m = 0; m < 16; m++) { if (S[m] == S[k]) ws += W[m]; if (C[m] == C[k]) wc += W[m]; if (P[m] == P[k]) wp += W[m]; }
      WS[k] = ws; WC[k] = wc; WP[k] = wp;
      if (ws > bs) { bs = ws; sid = S[k]; }
      if (wc > bc) { bc = wc; cid = C[k]; }
      if (wp > bp) { bp = wp; pid = P[k]; }
    }
    bool pMixed = false;
    for (int k = 0; k < 16; k++) if (P[k] != 0 && P[k] != pid) { sp = max(sp, WP[k]); pMixed = true; }
    float mp = bp - sp;
    if (pMixed) { float dp = mp / max(fwidth(mp), 1e-4); pEdge = 1. - smoothstep(.2, 1., dp); }
    bool sMixed = false, cMixed = false;
    for (int k = 0; k < 16; k++) {
      if (S[k] != 0 && S[k] != sid) { ss = max(ss, WS[k]); sMixed = true; }
      if (C[k] != 0 && C[k] != cid) { sc = max(sc, WC[k]); cMixed = true; }
    }
    float ms = bs - ss, mc = bc - sc;            // 0 on the boundary
    float px = 1. / tpp;
    float ds = ms / max(fwidth(ms), 1e-4), dc = mc / max(fwidth(mc), 1e-4);   // ~ screen px to boundary
    if (sMixed) sEdge = 1. - smoothstep(.25, 1.1, ds);
    if (cMixed) { float lw = 1.6 + .9 * clamp(px * .06, 0., 2.); cEdge = 1. - smoothstep(lw * .5, lw * .5 + .9, dc);
                  cGrad = 1. - smoothstep(0., 4. + 8. * clamp(px * .06, 0., 2.), dc); }
  } else {
    ivec2 ip = ivec2(floor(p));
    sid = sidAt(ip);
    float d = max(tpp * .75, 1.);
    int a = sidAt(ivec2(floor(p + vec2(d, 0)))), b = sidAt(ivec2(floor(p + vec2(0, d)))),
        c = sidAt(ivec2(floor(p - vec2(d, 0)))), e = sidAt(ivec2(floor(p - vec2(0, d))));
    if (sid == 0) sid = a != 0 ? a : b != 0 ? b : c != 0 ? c : e;
    cid = cidOf(sid);
    if ((a != 0 && a != sid) || (b != 0 && b != sid) || (c != 0 && c != sid) || (e != 0 && e != sid)) sEdge = .7 * smoothstep(3., 1., tpp);
    int ca = cidOf(a), cb = cidOf(b), cc = cidOf(c), ce = cidOf(e);
    if ((ca != 0 && ca != cid) || (cb != 0 && cb != cid) || (cc != 0 && cc != cid) || (ce != 0 && ce != cid)) cEdge = .9;
  }
  // coastline = heightmap meets the water plane (pdxwater.shader); smooth contour of the baked coast field
  float cf = texture(uCoast, p / uMap).r;
  float aa = max(fwidth(cf), 1e-3) * .75;
  float landA = cid == 0 ? 0. : smoothstep(.5 - aa, .5 + aa, cf);
  float tpx = 1. / 20.;   // atlas lod from screen-space size of one tile (uniform control flow)
  float lod = clamp(log2(tpp * tpx * 512.) - .5, 0., 6.);
  float cloud = fbm(p / 60.) * .7 + fbm(p / 11.) * .3;
  // in-game sea: deep navy (0,14..21,57..68 /255), a touch lighter in shallows near the coast
  // in-game sea (registered captures): median (0,6..10,40..52), p10 (0,2,31), p90 (2,22,67)
  vec3 sea = vec3(0., .03, .175) * (.8 + .4 * cloud) * (1. + .3 * smoothstep(.1, .5, cf));
  // city lights (pdxmap.shader): tiled light pattern * CITY_LIGHTS_TILING .09103 * INTENSITY 5.5 * colormap alpha;
  // sampled outside the branch so mip selection stays defined
  vec3 cityL = texture(uCityL, p * .09103).rgb * .6 + texture(uCityL, p * .09103, 2.5).rgb * .8;   // + soft bloom (the game blooms CityLightsMask*.3)
  float cityM = texture(uCity, p / uMap).r;
  vec3 col = sea;
  if (landA > 0.) {
    vec3 base = ccol(cid);
    vec3 td = terrainDiffuse(p, lod);
    float tl = dot(td, vec3(.299, .587, .114)) / .518;            // terrain luminance / land mean
    vec3 nrm = normalize(texture(uNorm, p / uMap).rbg - .5);       // world_normal.bmp, y up
    float sun = max(dot(nrm, normalize(vec3(-.45, .75, .5))), 0.);
    float relief = sun / .66;
    col = countryShade(base);
    // terrain shows through ~20% of the fill (GB_STRENGTH 0.8) and 20% of the lighting survives (BORDER_LIGHT_REMOVAL 0.8)
    // terrain: the game adds ~9% of the (x0.45) atlas diffuse and keeps 20% of the sun/ambient light
    col *= mix(1., tl, .32) * mix(1., relief, .5);
    col += (td - .45) * .05;
    // rivers: TNO draws them as glowing light-blue ribbons; ~1.5 px core + soft halo at any zoom
    float rw = max(tpp * 1.1, .35);
    float riv = max(texture(uRiv, p / uMap).r, max(max(texture(uRiv, (p + vec2(rw * .5, 0.)) / uMap).r, texture(uRiv, (p - vec2(rw * .5, 0.)) / uMap).r),
                                                 max(texture(uRiv, (p + vec2(0., rw * .5)) / uMap).r, texture(uRiv, (p - vec2(0., rw * .5)) / uMap).r)) * .8);
    float gw = max(tpp * 2.5, .45);
    float glow = max(max(texture(uRiv, (p + vec2(gw, 0.)) / uMap).r, texture(uRiv, (p - vec2(gw, 0.)) / uMap).r),
                     max(texture(uRiv, (p + vec2(0., gw)) / uMap).r, texture(uRiv, (p - vec2(0., gw)) / uMap).r));
    float rvis = smoothstep(4.5, 1.5, tpp);
    vec3 rcol = vec3(.17, .5, .95);
    // intensity encodes river width class (narrow .5 .. wide 1): small streams stay thin and faint
    float wcls = smoothstep(.45, 1., texture(uRiv, p / uMap).g);
    float core = smoothstep(mix(.3, .15, smoothstep(.3, 1., tpp)) - .12 * wcls, .7 - .25 * wcls, riv);
    col = mix(col, rcol * mix(.8, 1.05, core), core * mix(.45, .9, wcls) * rvis);
    col += rcol * .025 * smoothstep(.1, .6, glow) * rvis;
    col += cityL * vec3(1., .92, .7) * 5.5 * cityM * uLights;
    ivec4 fl = slut(sid);
    if ((fl.b & 2) != 0) col *= .72;                       // impassable
    if ((fl.b & 1) != 0) {                                   // DMZ hatch
      float st = step(.55, fract((gl_FragCoord.x + gl_FragCoord.y) / 9.));
      col = mix(col, vec3(.72, .16, .13), st * .42);
    }
    if ((fl.b & 4) != 0) col = col * 1.18 + .05;           // hover
    if ((fl.b & 8) != 0) col = col * 1.06 + .018;          // current country
    col = mix(col, col * .9, pEdge * uShowStates * smoothstep(.45, .2, tpp) * .35);
    col = mix(col, col * .55, sEdge * uShowStates * .45);
    col *= 1. - .38 * cGrad * cGrad;                                // gradient_border darkening inside the line
    col = mix(col, vec3(.008, .012, .03), cEdge * .95);
    col = mix(sea, col, landA);
  }
  o = vec4(col, 1.);
}`;

function initGL(canvas) {
  gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true });
  if (!gl) throw new Error('浏览器不支持 WebGL2');
  const sh = (t, src) => { const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, 'a'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  for (const n of ['uStates', 'uTerr', 'uAtlas', 'uCM', 'uNorm', 'uRiv', 'uCoast', 'uCity', 'uProv', 'uCityL', 'uLights', 'uSLUT', 'uCLUT', 'uRes', 'uMap', 'uView', 'uShowStates', 'uWrap']) uni[n] = gl.getUniformLocation(prog, n);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
}

function mkTex(unit, w, h, data, filter, fmt = gl.RGBA) {
  const t = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t);
  if (data instanceof HTMLImageElement || data instanceof ImageBitmap) gl.texImage2D(gl.TEXTURE_2D, 0, fmt, fmt, gl.UNSIGNED_BYTE, data);
  else gl.texImage2D(gl.TEXTURE_2D, 0, fmt, w, h, 0, fmt, gl.UNSIGNED_BYTE, data);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter === gl.LINEAR_MIPMAP_LINEAR ? gl.LINEAR : filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  if (filter === gl.LINEAR_MIPMAP_LINEAR) gl.generateMipmap(gl.TEXTURE_2D);
  return t;
}

let lutDirty = true;
function writeStateLUT(s) {
  const tag = S.owner.get(s);
  const ci = tag ? countryIdx(tag) : 0;
  const o = s * 4;
  stateLUT[o] = ci >> 8; stateLUT[o + 1] = ci & 255;
  let f = 0;
  if (S.dmz.has(s)) f |= 1;
  if (S.states[s] && (S.states[s].flags & 1)) f |= 2;
  if (s === S.hover) f |= 4;
  if (S.cur && tag === S.cur && S.tool !== 'browse') f |= 8;
  stateLUT[o + 2] = f; stateLUT[o + 3] = 255;
  lutDirty = true;
}
function writeCountryLUT(tag) {
  const i = countryIdx(tag), c = S.countries.get(tag); if (!c) return;
  const [r, g, b] = hex2rgb(c.color);
  countryLUT.set([r, g, b, 255], i * 4); lutDirty = true;
}
function refreshAllLUT() { for (const s of S.ids) writeStateLUT(s); for (const t of S.countries.keys()) writeCountryLUT(t); }
function uploadLUT() {
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, texStateLUT);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, LUT_W, 64, gl.RGBA, gl.UNSIGNED_BYTE, stateLUT);
  gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, texCountryLUT);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, CLUT_W, 64, gl.RGBA, gl.UNSIGNED_BYTE, countryLUT);
  lutDirty = false;
}

// ------------------------------------------------------------------ render
const glc = $('gl'), lc = $('labels'), lx = lc.getContext('2d');
let dpr = 1, need = true;
function resize() {
  if (!S.W) return;
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(innerWidth * dpr), h = Math.round(innerHeight * dpr);
  const cx = S.view.x + glc.width * S.view.tpp / 2, cy = S.view.y + glc.height * S.view.tpp / 2;
  const scaleCss = S.view.tpp * dpr / (glc._dpr || dpr);
  glc.width = lc.width = w; glc.height = lc.height = h; glc._dpr = dpr;
  S.view.tpp = scaleCss; S.view.x = cx - w * S.view.tpp / 2; S.view.y = cy - h * S.view.tpp / 2;
  clampView(); need = true;
}
function fitView() {
  const w = glc.width, h = glc.height;
  S.view.tpp = Math.max(S.W / w, S.H / h) * 0.98;
  S.view.x = (S.W - w * S.view.tpp) / 2; S.view.y = (S.H - h * S.view.tpp) / 2;
}
function clampView() {
  const v = S.view, w = glc.width, h = glc.height;
  const maxT = Math.max(S.W / w, S.H / h) * 1.15;
  v.tpp = clamp(v.tpp, 0.06, maxT || 10);
  const vh = h * v.tpp;
  if (vh >= S.H) v.y = (S.H - vh) / 2; else v.y = clamp(v.y, -vh * 0.1, S.H - vh * 0.9);
  if (S.wrap) v.x = ((v.x % S.W) + S.W) % S.W; else { const vw = w * v.tpp; v.x = vw >= S.W ? (S.W - vw) / 2 : clamp(v.x, -vw * 0.3, S.W - vw * 0.7); }
}
function render() {
  if (lutDirty) uploadLUT();
  gl.viewport(0, 0, glc.width, glc.height);
  gl.uniform2f(uni.uRes, glc.width, glc.height);
  gl.uniform2f(uni.uMap, S.W, S.H);
  gl.uniform3f(uni.uView, S.view.x, S.view.y, S.view.tpp);
  gl.uniform1f(uni.uShowStates, S.showStates ? 1 : 0);
  gl.uniform1f(uni.uLights, S.lights === undefined ? .28 : S.lights);
  gl.uniform1f(uni.uWrap, S.wrap ? 1 : 0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  drawLabels();
}
function loop() { if (need) { need = false; render(); } requestAnimationFrame(loop); }

// ------------------------------------------------------------------ labels
let grid = null, GW = 0, GH = 0, stonePat = null;
function buildGrid() {
  GW = Math.floor(S.W / GRID); GH = Math.floor(S.H / GRID);
  grid = new Uint16Array(GW * GH);
  for (let y = 0; y < GH; y++) {
    const row = (y * GRID + (GRID >> 1)) * S.W;
    for (let x = 0; x < GW; x++) grid[y * GW + x] = S.sid[row + x * GRID + (GRID >> 1)];
  }
}
function computeLabels() {
  const n = GW * GH;
  const own = new Int32Array(n);
  for (let i = 0; i < n; i++) { const s = grid[i]; own[i] = s ? countryIdx(S.owner.get(s) || '') : 0; }
  const comp = new Int32Array(n).fill(-1);
  const comps = [];
  const stack = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    if (comp[i] !== -1 || own[i] === 0) continue;
    const c = own[i], id = comps.length; let sp = 0, cnt = 0;
    stack[sp++] = i; comp[i] = id;
    const pts = [];
    while (sp) {
      const j = stack[--sp]; cnt++; pts.push(j);
      const x = j % GW, y = (j / GW) | 0;
      if (x > 0 && comp[j - 1] === -1 && own[j - 1] === c) { comp[j - 1] = id; stack[sp++] = j - 1; }
      if (x < GW - 1 && comp[j + 1] === -1 && own[j + 1] === c) { comp[j + 1] = id; stack[sp++] = j + 1; }
      if (y > 0 && comp[j - GW] === -1 && own[j - GW] === c) { comp[j - GW] = id; stack[sp++] = j - GW; }
      if (y < GH - 1 && comp[j + GW] === -1 && own[j + GW] === c) { comp[j + GW] = id; stack[sp++] = j + GW; }
    }
    comps.push({ c, pts, n: cnt });
  }
  const byC = new Map();
  for (const cp of comps) { if (!byC.has(cp.c)) byC.set(cp.c, []); byC.get(cp.c).push(cp); }
  const labels = [];
  for (const [c, list] of byC) {
    const tag = S.idxTag[c]; const co = S.countries.get(tag); if (!co) continue;
    list.sort((a, b) => b.n - a.n);
    const big = list[0].n;
    for (const cp of list) {
      if (cp !== list[0] && (cp.n < big * 0.3 || cp.n < 120)) continue;
      if (cp.n < 4) continue;
      const L = fitLabel(cp.pts, co.cn || tag);
      if (L) { L.tag = tag; labels.push(L); }
    }
  }
  S.labels = labels; S.labelsDirty = false; need = true;
}
function fitLabel(pts, text) {
  const N = pts.length; let mx = 0, my = 0;
  for (const j of pts) { mx += j % GW; my += (j / GW) | 0; }
  mx /= N; my /= N;
  let sxx = 0, syy = 0, sxy = 0;
  for (const j of pts) { const dx = j % GW - mx, dy = ((j / GW) | 0) - my; sxx += dx * dx; syy += dy * dy; sxy += dx * dy; }
  let th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const ecc = Math.sqrt(((sxx - syy) ** 2) + 4 * sxy * sxy) / (sxx + syy + 1e-9);
  if (ecc < 0.25) th *= ecc / 0.25;                    // roundish blobs -> horizontal
  let ax = Math.cos(th), ay = Math.sin(th);
  const vertical = Math.abs(ay) > 0.82;
  if (vertical) { if (ay < 0) { ax = -ax; ay = -ay; } } else if (ax < 0) { ax = -ax; ay = -ay; }
  const nx = -ay, ny = ax;
  let tmin = 1e9, tmax = -1e9;
  const T = new Float32Array(N), U = new Float32Array(N);
  for (let k = 0; k < N; k++) { const j = pts[k], dx = j % GW - mx, dy = ((j / GW) | 0) - my; T[k] = dx * ax + dy * ay; U[k] = dx * nx + dy * ny; if (T[k] < tmin) tmin = T[k]; if (T[k] > tmax) tmax = T[k]; }
  const NB = clamp(Math.round((tmax - tmin) / 2), 3, 28);
  const bw = (tmax - tmin + 1e-6) / NB;
  const lo = new Float32Array(NB).fill(1e9), hi = new Float32Array(NB).fill(-1e9), cn = new Float32Array(NB);
  for (let k = 0; k < N; k++) { const b = Math.min(NB - 1, ((T[k] - tmin) / bw) | 0); cn[b]++; if (U[k] < lo[b]) lo[b] = U[k]; if (U[k] > hi[b]) hi[b] = U[k]; }
  const thick = new Float32Array(NB); let tk = 0;
  for (let b = 0; b < NB; b++) { thick[b] = cn[b] ? Math.min(hi[b] - lo[b] + 1, cn[b] * bw > 0 ? cn[b] / bw : 0) : 0; tk = Math.max(tk, thick[b]); }
  let b0 = 0, b1 = NB - 1;
  while (b0 < b1 && thick[b0] < tk * 0.4) b0++;
  while (b1 > b0 && thick[b1] < tk * 0.4) b1--;
  // weighted quadratic fit u = c0 + c1 t + c2 t^2 over bins b0..b1
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], R = [0, 0, 0]; const th2 = [];
  for (let b = b0; b <= b1; b++) {
    if (!cn[b]) continue;
    const t = tmin + (b + 0.5) * bw, u = (lo[b] + hi[b]) / 2, w = thick[b];
    const v = [1, t, t * t];
    for (let r = 0; r < 3; r++) { R[r] += w * v[r] * u; for (let q = 0; q < 3; q++) A[r][q] += w * v[r] * v[q]; }
    th2.push(thick[b]);
  }
  let co = solve3(A, R) || [0, 0, 0];
  const t0 = tmin + b0 * bw, t1 = tmin + (b1 + 1) * bw, len = t1 - t0;
  if (len < 2) return null;
  th2.sort((a, b) => a - b); const medT = th2[th2.length >> 1] || 1;
  // limit curvature: sagitta <= 0.18*len
  const sag = Math.abs(co[2]) * (len / 2) ** 2; const maxSag = Math.min(0.18 * len, medT * 0.35);
  if (sag > maxSag) co[2] *= maxSag / sag;
  if (vertical) co[2] *= 0.5;
  const chars = [...text];
  const nC = chars.length;
  const useLen = len * (nC > 1 ? 0.86 : 0.6);
  let fs = Math.min(medT * 0.46, useLen / Math.max(nC, 1) * 0.8);
  if (vertical) fs = Math.min(medT * 0.42, useLen / Math.max(nC, 1) * 0.62);
  fs = Math.max(fs, 0.6);
  const tm = (t0 + t1) / 2;
  const span = nC > 1 ? Math.min(useLen * .8, fs * nC * (nC <= 4 ? 1.7 : 1.25)) : 0;
  fs *= 0.86;   // in-game labels are ~60% of the band height, widely letter-spaced
  const glyphs = [];
  for (let i = 0; i < nC; i++) {
    const t = nC > 1 ? tm - span / 2 + (i + 0.5) * span / nC : tm;
    const u = co[0] + co[1] * t + co[2] * t * t, du = co[1] + 2 * co[2] * t;
    const gx = mx + ax * t + nx * u, gy = my + ay * t + ny * u;
    let ang = Math.atan2(ay + ny * du, ax + nx * du);
    if (vertical) ang -= Math.PI / 2;
    glyphs.push([(gx + 0.5) * GRID, (gy + 0.5) * GRID, ang, chars[i]]);
  }
  return { fs: fs * GRID, glyphs, cx: (mx + 0.5) * GRID, r: (len / 2 + medT) * GRID };
}
function solve3(A, b) {
  const m = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c; for (let r = c + 1; r < 3; r++) if (Math.abs(m[r][c]) > Math.abs(m[p][c])) p = r;
    if (Math.abs(m[p][c]) < 1e-9) return null;
    [m[c], m[p]] = [m[p], m[c]];
    for (let r = 0; r < 3; r++) if (r !== c) { const f = m[r][c] / m[c][c]; for (let q = c; q < 4; q++) m[r][q] -= f * m[c][q]; }
  }
  return [m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]];
}
function makeStone() {
  const c = document.createElement('canvas'); c.width = c.height = 192;
  const x = c.getContext('2d'); const im = x.createImageData(192, 192);
  for (let i = 0; i < 192 * 192; i++) {
    const px = i % 192, py = (i / 192) | 0;
    const n = (Math.sin(px * 0.21 + Math.sin(py * 0.13) * 2) + Math.sin(py * 0.17 + Math.cos(px * 0.09) * 2)) * 6;
    const v = 206 + n + (Math.random() - 0.5) * 22 - (Math.random() < 0.05 ? 36 : 0);
    im.data[i * 4] = v - 12; im.data[i * 4 + 1] = v - 2; im.data[i * 4 + 2] = v + 8; im.data[i * 4 + 3] = 255;
  }
  x.putImageData(im, 0, 0);
  stonePat = lx.createPattern(c, 'repeat');
}
// in-game map-label font (scripts/build_font.py): glyph atlas, tinted once to the game's pale blue-white
let mapFont = null;
async function loadMapFont() {
  try {
    const [meta, blob] = await Promise.all([fetch('data/mapfont.json').then(r => r.json()), fetch('data/mapfont.png').then(r => r.blob())]);
    const bmp = await createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    const c = document.createElement('canvas'); c.width = bmp.width; c.height = bmp.height;
    const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(bmp, 0, 0);
    const im = x.getImageData(0, 0, c.width, c.height), d = im.data;
    for (let i = 0; i < d.length; i += 4) {
      if (!d[i + 3]) continue;
      // R = textured fill (~175 max, 0 in the rim), A = fill + 2 px outline. In game the rim is only a faint shadow.
      const L = d[i] / 175, af = Math.min(1, L / .5), ar = d[i + 3] / 255 * .3;
      const br = .8 + .25 * Math.min(1, L / .85);                    // keep the stone grain
      const a = af + ar * (1 - af);
      if (a <= 0) { d[i + 3] = 0; continue; }
      const fr = 190 * br, fg = 211 * br, fb = 232 * br;
      d[i] = Math.min(255, (fr * af + 4 * ar * (1 - af)) / a);
      d[i + 1] = Math.min(255, (fg * af + 10 * ar * (1 - af)) / a);
      d[i + 2] = Math.min(255, (fb * af + 28 * ar * (1 - af)) / a);
      d[i + 3] = a * 255;
    }
    x.putImageData(im, 0, 0);
    mapFont = { img: c, glyphs: meta.glyphs };
    drawLabels();
  } catch (e) { console.warn('mapfont', e); }
}
let labelTimer = 0;
function scheduleLabels(ms = 120) { clearTimeout(labelTimer); labelTimer = setTimeout(computeLabels, ms); }
function drawLabels() {
  const w = lc.width, h = lc.height; lx.clearRect(0, 0, w, h);
  if (!S.showLabels) return;
  const v = S.view, inv = 1 / v.tpp;
  const shifts = S.wrap ? [-S.W, 0, S.W] : [0];
  lx.textAlign = 'center'; lx.textBaseline = 'middle'; lx.lineJoin = 'round';
  const fam = '"Noto Sans SC","Source Han Sans SC","Microsoft YaHei",sans-serif';
  for (const L of S.labels) {
    const fs = L.fs * inv;
    if (fs < 5 * dpr) continue;
    const alpha = clamp((fs - 5 * dpr) / (3 * dpr), 0, 1);
    for (const sh of shifts) {
      const cx = (L.cx + sh - v.x) * inv;
      const g0 = L.glyphs[0];
      const cy = (g0[1] - v.y) * inv, rr = L.r * inv;
      if (cx + rr < 0 || cx - rr > w || cy + rr * 2 < 0 || cy - rr * 2 > h) continue;
      lx.font = `400 ${fs.toFixed(1)}px ${fam}`;
      lx.lineWidth = Math.max(1, fs * 0.08);
      lx.globalAlpha = alpha * (mapFont ? .84 : .9);
      const s = fs / 60;
      for (const [gx, gy, a, ch] of L.glyphs) {
        const sx = (gx + sh - v.x) * inv, sy = (gy - v.y) * inv;
        lx.setTransform(Math.cos(a), Math.sin(a), -Math.sin(a), Math.cos(a), sx, sy);
        const g = mapFont && mapFont.glyphs[ch];
        if (g) {   // in-game bitmap glyph (CN mod mapfont): textured fill + 2 px dark rim baked in
          lx.drawImage(mapFont.img, g[0], g[1], g[2], g[3], (g[4] - g[6] / 2) * s, (g[5] - 41) * s, g[2] * s, g[3] * s);
        } else {
          lx.strokeStyle = 'rgba(4,10,28,.5)'; lx.strokeText(ch, 0, 0);
          lx.fillStyle = stonePat || '#c8d2de'; lx.fillText(ch, 0, 0);
        }
      }
      lx.setTransform(1, 0, 0, 1, 0, 0);
    }
  }
  lx.globalAlpha = 1;
}

// ------------------------------------------------------------------ editing
function setOwners(changes, record = true) {        // changes: [[sid, before, after]]
  if (!changes.length) return;
  for (const [s, , a] of changes) { S.owner.set(s, a); writeStateLUT(s); }
  if (record) { S.undo.push({ t: 'own', ch: changes }); S.redo = []; }
  afterEdit();
}
function setDmz(changes, record = true) {
  if (!changes.length) return;
  for (const [s, , a] of changes) { a ? S.dmz.add(s) : S.dmz.delete(s); writeStateLUT(s); }
  if (record) { S.undo.push({ t: 'dmz', ch: changes }); S.redo = []; }
  afterEdit(false);
}
function applyAct(act, dir) {    // dir: 1 redo, -1 undo
  if (act.t === 'own') for (const c of act.ch) { S.owner.set(c[0], dir > 0 ? c[2] : c[1]); writeStateLUT(c[0]); }
  else if (act.t === 'dmz') for (const c of act.ch) { (dir > 0 ? c[2] : c[1]) ? S.dmz.add(c[0]) : S.dmz.delete(c[0]); writeStateLUT(c[0]); }
  else if (act.t === 'cty') {
    const v = dir > 0 ? act.after : act.before;
    if (v === null) S.countries.get(act.tag).deleted = true;
    else { const cur = S.countries.get(act.tag); if (cur) Object.assign(cur, v, { deleted: false }); else S.countries.set(act.tag, { ...v, deleted: false, orig: false }); writeCountryLUT(act.tag); }
  } else if (act.t === 'multi') { const l = dir > 0 ? act.acts : [...act.acts].reverse(); for (const a of l) applyAct(a, dir); }
}
function undo() { const a = S.undo.pop(); if (!a) return; applyAct(a, -1); S.redo.push(a); afterEdit(); }
function redo() { const a = S.redo.pop(); if (!a) return; applyAct(a, 1); S.undo.push(a); afterEdit(); }
let saveTimer = 0;
function afterEdit(labels = true) {
  if (labels) scheduleLabels(200);
  need = true; updateCard(); updateList(); updateStats();
  clearTimeout(saveTimer); saveTimer = setTimeout(save, 400);
}
function countryStates(tag) { const r = []; for (const s of S.ids) if (S.owner.get(s) === tag) r.push(s); return r; }
function stateCount() { const m = new Map(); for (const s of S.ids) { const t = S.owner.get(s); m.set(t, (m.get(t) || 0) + 1); } return m; }

// stroke state
let stroke = null;
function strokeStart(s, ev) {
  if (!s) return;
  const tool = ev.altKey ? 'pick' : S.tool;
  if (tool === 'pick' || tool === 'browse') { selectCountry(S.owner.get(s)); if (tool === 'pick' && S.tool === 'pick') setTool('paint'); return; }
  const whole = ev.shiftKey || $('whole').checked;
  if (tool === 'dmz') { stroke = { tool, val: !S.dmz.has(s), done: new Set(), ch: [] }; strokeAdd(s, whole); return; }
  if (tool === 'paint' && !S.cur) return;
  stroke = { tool, done: new Set(), ch: [] };
  strokeAdd(s, whole);
}
function strokeAdd(s, whole) {
  if (!stroke || !s || stroke.done.has(s)) return;
  const list = whole ? countryStates(S.owner.get(s)) : [s];
  const ch = [];
  for (const x of list) {
    if (stroke.done.has(x)) continue; stroke.done.add(x);
    if (stroke.tool === 'dmz') { const b = S.dmz.has(x); if (b !== stroke.val) ch.push([x, b, stroke.val]); continue; }
    const b = S.owner.get(x), a = stroke.tool === 'paint' ? S.cur : S.states[x].orig;
    if (b !== a) ch.push([x, b, a]);
  }
  if (!ch.length) return;
  stroke.ch.push(...ch);
  if (stroke.tool === 'dmz') setDmz(ch, false); else setOwners(ch, false);
}
function strokeEnd() {
  if (!stroke) return;
  if (stroke.ch.length) { S.undo.push({ t: stroke.tool === 'dmz' ? 'dmz' : 'own', ch: stroke.ch }); S.redo = []; }
  stroke = null; updateStats();
}

// ------------------------------------------------------------------ input
function mapAt(ev) {
  const r = glc.getBoundingClientRect();
  return [S.view.x + (ev.clientX - r.left) * dpr * S.view.tpp, S.view.y + (ev.clientY - r.top) * dpr * S.view.tpp];
}
function sidAtMap(x, y) {
  if (y < 0 || y >= S.H) return 0;
  if (S.wrap) x = ((x % S.W) + S.W) % S.W; else if (x < 0 || x >= S.W) return 0;
  return S.sid[(y | 0) * S.W + (x | 0)];
}
let pan = null, lastMove = null;
// touch: two fingers = pinch zoom + pan (cancels a one-finger stroke that just started)
const touches = new Map(); let pinch = null;
function pinchState() {
  const [a, b] = [...touches.values()];
  const r = glc.getBoundingClientRect();
  const cx = ((a.x + b.x) / 2 - r.left) * dpr, cy = ((a.y + b.y) / 2 - r.top) * dpr;
  return { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, cx, cy };
}
function cancelStroke() {
  if (!stroke) return;
  const rev = stroke.ch.map(([s, b, a]) => [s, a, b]).reverse();
  if (rev.length) { if (stroke.tool === 'dmz') setDmz(rev, false); else setOwners(rev, false); }
  stroke = null; updateStats();
}
glc.addEventListener('pointerdown', (e) => {
  if (e.pointerType !== 'touch') return;
  touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (touches.size === 2) {
    cancelStroke(); pan = null; glc.classList.remove('panning');
    const p = pinchState(); pinch = { ...p, tpp: S.view.tpp, mx: S.view.x + p.cx * S.view.tpp, my: S.view.y + p.cy * S.view.tpp };
  }
}, true);
glc.addEventListener('pointermove', (e) => {
  if (!touches.has(e.pointerId)) return;
  touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pinch && touches.size >= 2) {
    e.stopImmediatePropagation();
    const p = pinchState();
    S.view.tpp = pinch.tpp * pinch.d / p.d; clampView();
    S.view.x = pinch.mx - p.cx * S.view.tpp; S.view.y = pinch.my - p.cy * S.view.tpp; clampView(); need = true;
  }
}, true);
const touchEnd = (e) => {
  if (!touches.has(e.pointerId)) return;
  touches.delete(e.pointerId);
  if (pinch) { e.stopImmediatePropagation(); if (touches.size < 2) pinch = null; pan = null; }
};
glc.addEventListener('pointerup', touchEnd, true);
glc.addEventListener('pointercancel', touchEnd, true);
glc.addEventListener('contextmenu', (e) => e.preventDefault());
glc.addEventListener('pointerdown', (e) => {
  if (pinch) return;
  try { glc.setPointerCapture(e.pointerId); } catch (_) {}
  const [mx, my] = mapAt(e); const s = sidAtMap(mx, my);
  if (e.button === 1 || e.button === 2 || (e.button === 0 && S.tool === 'browse' && !e.altKey)) {
    pan = { x: e.clientX, y: e.clientY, vx: S.view.x, vy: S.view.y, moved: false, click: e.button === 0, s };
    glc.classList.add('panning'); return;
  }
  if (e.button === 0) strokeStart(s, e);
});
glc.addEventListener('pointermove', (e) => {
  lastMove = e;
  if (pan) {
    const dx = (e.clientX - pan.x), dy = (e.clientY - pan.y);
    if (Math.abs(dx) + Math.abs(dy) > 3) pan.moved = true;
    S.view.x = pan.vx - dx * dpr * S.view.tpp; S.view.y = pan.vy - dy * dpr * S.view.tpp; clampView(); need = true;
  }
  const [mx, my] = mapAt(e); const s = sidAtMap(mx, my);
  if (stroke) strokeAdd(s, e.shiftKey || $('whole').checked);
  setHover(s);
});
glc.addEventListener('pointerup', (e) => {
  if (pan) { if (pan.click && !pan.moved && pan.s) selectCountry(S.owner.get(pan.s)); pan = null; glc.classList.remove('panning'); }
  strokeEnd();
});
glc.addEventListener('pointerleave', () => setHover(0));
glc.addEventListener('wheel', (e) => {
  e.preventDefault();
  const r = glc.getBoundingClientRect(); const sx = (e.clientX - r.left) * dpr, sy = (e.clientY - r.top) * dpr;
  const mx = S.view.x + sx * S.view.tpp, my = S.view.y + sy * S.view.tpp;
  const k = Math.exp((e.deltaMode ? e.deltaY * 33 : e.deltaY) * 0.0016);
  S.view.tpp *= k; clampView();
  S.view.x = mx - sx * S.view.tpp; S.view.y = my - sy * S.view.tpp; clampView(); need = true;
}, { passive: false });

function setHover(s) {
  if (s === S.hover) return;
  const old = S.hover; S.hover = s;
  if (old) writeStateLUT(old); if (s) writeStateLUT(s);
  need = true; updateInfo();
}
function updateInfo() {
  const names = { browse: '浏览', paint: '涂色', restore: '还原', pick: '吸取', dmz: '非军事区（点击切换）' };
  let m = names[S.tool];
  if (S.cur && (S.tool === 'paint' || S.tool === 'pick')) { const c = S.countries.get(S.cur); m += ` · <span class="sw" style="background:${c.color}"></span>${esc(c.cn)} (${S.cur})`; }
  $('info-mode').innerHTML = m;
  const s = S.hover;
  if (!s) { $('info-hover').innerHTML = '&nbsp;'; return; }
  const st = S.states[s], tag = S.owner.get(s);
  let t = `州 #${s} ${esc(st.en)}${st.cn ? ' · ' + esc(st.cn) : ''} · ${esc(cname(tag))} (${tag})`;
  if (tag !== st.orig) t += ` <span class="dim">· 原属</span> ${esc(cname(st.orig))}`;
  if (S.dmz.has(s)) t += ' <span class="dim">·</span> <span style="color:#e0473c">非军事区</span>';
  $('info-hover').innerHTML = t;
}
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function setTool(t) {
  S.tool = t;
  for (const b of $('tabs').children) b.classList.toggle('on', b.dataset.tool === t);
  glc.className = 'tool-' + t;
  for (const s of S.ids) if (S.owner.get(s) === S.cur) writeStateLUT(s);
  need = true; updateInfo();
}
$('tabs').addEventListener('click', (e) => { const t = e.target.dataset.tool; if (t) setTool(t); });
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') { if (e.key === 'Escape') e.target.blur(); return; }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') { e.preventDefault(); redo(); return; }
  const k = { b: 'browse', e: 'paint', h: 'restore', i: 'pick', d: 'dmz' }[e.key.toLowerCase()];
  if (k && !e.ctrlKey && !e.metaKey) setTool(k);
  if (e.key === 'Escape') setTool('browse');
});

// ------------------------------------------------------------------ panel
function selectCountry(tag) {
  if (!tag || !S.countries.has(tag)) return;
  const prev = S.cur; S.cur = tag;
  for (const s of S.ids) { const o = S.owner.get(s); if (o === prev || o === tag) writeStateLUT(s); }
  need = true; updateCard(); updateList(true); updateInfo();
}
function updateCard() {
  const c = S.countries.get(S.cur);
  const dis = !c || c.deleted;
  for (const id of ['f-cn', 'f-en', 'f-color', 'f-hex', 'f-r', 'f-g', 'f-b']) $(id).disabled = dis;
  $('del-country').disabled = dis;
  if (dis) { $('cur-name').textContent = '— 未选择国家 —'; $('cur-tag').textContent = ''; $('cur-cnt').textContent = ''; $('cur-sw').style.background = 'transparent'; return; }
  const n = countryStates(S.cur).length;
  $('cur-sw').style.background = c.color; $('cur-name').textContent = c.cn; $('cur-tag').textContent = S.cur; $('cur-cnt').textContent = n + ' 个州';
  if (document.activeElement !== $('f-cn')) $('f-cn').value = c.cn;
  if (document.activeElement !== $('f-en')) $('f-en').value = c.en;
  const [r, g, b] = hex2rgb(c.color);
  $('f-color').value = c.color; $('f-sw').style.background = c.color;
  if (document.activeElement !== $('f-hex')) $('f-hex').value = c.color;
  if (document.activeElement !== $('f-r')) $('f-r').value = r;
  if (document.activeElement !== $('f-g')) $('f-g').value = g;
  if (document.activeElement !== $('f-b')) $('f-b').value = b;
}
// country edits coalesce while typing: one undo entry per focus session
let ctyEdit = null;
function editCountry(patch) {
  const c = S.countries.get(S.cur); if (!c) return;
  if (!ctyEdit || ctyEdit.tag !== S.cur) { ctyEdit = { tag: S.cur, before: { cn: c.cn, en: c.en, color: c.color } }; S.undo.push(ctyEdit.act = { t: 'cty', tag: S.cur, before: ctyEdit.before, after: null }); S.redo = []; }
  Object.assign(c, patch);
  ctyEdit.act.after = { cn: c.cn, en: c.en, color: c.color };
  writeCountryLUT(S.cur);
  if (patch.cn !== undefined) scheduleLabels(300);
  need = true; updateCard(); updateList(); updateStats(); updateInfo();
  clearTimeout(saveTimer); saveTimer = setTimeout(save, 400);
}
const endCtyEdit = () => { ctyEdit = null; };
$('f-cn').addEventListener('input', (e) => editCountry({ cn: e.target.value }));
$('f-en').addEventListener('input', (e) => editCountry({ en: e.target.value }));
$('f-color').addEventListener('input', (e) => editCountry({ color: e.target.value }));
$('f-hex').addEventListener('input', (e) => { const v = e.target.value.trim(); if (/^#?[0-9a-f]{6}$/i.test(v)) editCountry({ color: (v[0] === '#' ? v : '#' + v).toLowerCase() }); });
for (const id of ['f-r', 'f-g', 'f-b']) $(id).addEventListener('input', () => editCountry({ color: rgb2hex(+$('f-r').value, +$('f-g').value, +$('f-b').value) }));
for (const id of ['f-cn', 'f-en', 'f-color', 'f-hex', 'f-r', 'f-g', 'f-b']) { $(id).addEventListener('blur', endCtyEdit); $(id).addEventListener('change', endCtyEdit); }

let listCache = '';
function updateList(scroll) {
  const q = $('search').value.trim().toLowerCase();
  const cnt = stateCount();
  const rows = [];
  for (const [tag, c] of S.countries) {
    if (c.deleted) continue;
    if (q && !(tag.toLowerCase().includes(q) || (c.cn || '').toLowerCase().includes(q) || (c.en || '').toLowerCase().includes(q))) continue;
    rows.push([tag, c, cnt.get(tag) || 0]);
  }
  rows.sort((a, b) => b[2] - a[2] || a[0].localeCompare(b[0]));
  const html = rows.map(([t, c, n]) => `<div class="it${t === S.cur ? ' on' : ''}${c.orig ? '' : ' new'}" data-tag="${t}"><span class="sw" style="background:${c.color}"></span><span class="n">${esc(c.cn)}</span><span class="t">${t}</span><span class="c">${n}</span></div>`).join('');
  if (html !== listCache) { $('list').innerHTML = html; listCache = html; }
  if (scroll) { const el = $('list').querySelector('.it.on'); if (el) { const L = $('list'); if (el.offsetTop < L.scrollTop || el.offsetTop > L.scrollTop + L.clientHeight - 20) L.scrollTop = el.offsetTop - L.clientHeight / 2; } }
}
$('list').addEventListener('click', (e) => { const it = e.target.closest('.it'); if (it) { selectCountry(it.dataset.tag); if (S.tool === 'browse' || S.tool === 'pick') setTool('paint'); } });
$('search').addEventListener('input', () => updateList());

function updateStats() {
  let ch = 0; for (const s of S.ids) if (S.owner.get(s) !== S.states[s].orig) ch++;
  let nw = 0, del = 0, mod = 0;
  for (const [t, c] of S.countries) {
    if (!c.orig) { if (!c.deleted) nw++; continue; }
    if (c.deleted) { del++; continue; }
    const o = S.origCountries[t]; if (o && (o.cn !== c.cn || o.en !== c.en || o.color !== c.color)) mod++;
  }
  $('stats').textContent = `改了 ${ch} 州 · 新建 ${nw} · 删除 ${del} · 改名/色 ${mod} · 非军事区 ${S.dmz.size}`;
  $('undo').disabled = !S.undo.length; $('redo').disabled = !S.redo.length;
}
$('undo').onclick = undo; $('redo').onclick = redo;

const MUTED = ['#7a6a55', '#5f7064', '#6d5a6e', '#58687a', '#7d5c52', '#6e7450', '#4f6a6a', '#80705a', '#6a4f58', '#5a6450'];
$('new-country').onclick = () => {
  let i = 1, tag; do { tag = 'X' + String(i++).padStart(2, '0'); } while (S.countries.has(tag));
  const v = { cn: '新国家 ' + tag, en: 'New Country ' + tag, color: MUTED[(i - 2) % MUTED.length] };
  const act = { t: 'cty', tag, before: null, after: v };
  S.countries.set(tag, { ...v, orig: false, deleted: false }); writeCountryLUT(tag);
  S.undo.push(act); S.redo = [];
  // undo of a new country = mark deleted
  selectCountry(tag); setTool('paint'); afterEdit(false);
  $('f-cn').focus(); $('f-cn').select();
};
$('del-country').onclick = () => {
  const tag = S.cur, c = S.countries.get(tag); if (!c) return;
  const sts = countryStates(tag);
  modal('删除国家', `删除「${c.cn}」(${tag})？\n它的 ${sts.length} 个州会还给原属国；原本就属于它的州变为无主之地。可以撤销。`, [['取消'], ['删除', () => {
    const ch = [];
    for (const s of sts) { let o = S.states[s].orig; if (o === tag || !S.countries.has(o) || S.countries.get(o).deleted) o = ensureNul(); ch.push([s, tag, o]); }
    const act = { t: 'multi', acts: [{ t: 'own', ch }, { t: 'cty', tag, before: { cn: c.cn, en: c.en, color: c.color }, after: null }] };
    applyAct(act, 1); S.undo.push(act); S.redo = [];
    S.cur = null; afterEdit(); updateInfo();
  }]]);
};
function ensureNul() {
  if (!S.countries.has('NUL')) { S.countries.set('NUL', { cn: '无主之地', en: 'Unclaimed', color: '#5a5a5a', orig: false, deleted: false }); writeCountryLUT('NUL'); }
  S.countries.get('NUL').deleted = false; return 'NUL';
}
$('reset-all').onclick = () => modal('全部重置', '清除所有修改（领土、国家、非军事区）并清空撤销记录？', [['取消'], ['重置', () => { localStorage.removeItem(SAVE_KEY); resetToOriginal(); }]]);

// panel drag / min / close
(() => {
  const p = $('panel'); let d = null;
  const narrow = () => matchMedia('(max-width: 700px)').matches;
  if (narrow()) p.classList.add('min');
  $('p-head').addEventListener('click', (e) => { if (narrow() && e.target.tagName !== 'BUTTON') p.classList.toggle('min'); });
  $('p-head').addEventListener('pointerdown', (e) => { if (e.target.tagName === 'BUTTON' || narrow()) return; d = { x: e.clientX - p.offsetLeft, y: e.clientY - p.offsetTop }; $('p-head').setPointerCapture(e.pointerId); });
  $('p-head').addEventListener('pointermove', (e) => { if (!d) return; p.style.left = clamp(e.clientX - d.x, 0, innerWidth - 60) + 'px'; p.style.top = clamp(e.clientY - d.y, 0, innerHeight - 26) + 'px'; });
  $('p-head').addEventListener('pointerup', () => { d = null; });
  $('p-min').onclick = () => p.classList.toggle('min');
  $('p-close').onclick = () => { p.classList.add('hidden'); $('reopen').classList.remove('hidden'); };
  $('reopen').onclick = () => { p.classList.remove('hidden'); $('reopen').classList.add('hidden'); };
})();
$('t-labels').onchange = (e) => { S.showLabels = e.target.checked; need = true; };
$('t-states').onchange = (e) => { S.showStates = e.target.checked; need = true; };
$('t-lights').onchange = (e) => { S.lights = e.target.checked ? .28 : 0; need = true; };
$('t-wrap').onchange = (e) => { S.wrap = e.target.checked; clampView(); need = true; };

function modal(title, text, btns, html) {
  $('m-title').textContent = title;
  if (html) $('m-text').innerHTML = html; else $('m-text').textContent = text;
  const b = $('m-btns'); b.innerHTML = '';
  for (const [label, fn] of btns) { const e = document.createElement('button'); e.className = 'btn'; e.textContent = label; e.onclick = () => { $('modal').classList.add('hidden'); fn && fn(); }; b.appendChild(e); }
  $('modal').classList.remove('hidden');
}

// ------------------------------------------------------------------ save / load / export
function snapshot() {
  const owners = {}; for (const s of S.ids) if (S.owner.get(s) !== S.states[s].orig) owners[s] = S.owner.get(s);
  const countries = {}, deleted = [];
  for (const [t, c] of S.countries) {
    if (c.deleted) { if (c.orig) deleted.push(t); continue; }
    const o = S.origCountries[t];
    if (!c.orig || !o || o.cn !== c.cn || o.en !== c.en || o.color !== c.color) countries[t] = { cn: c.cn, en: c.en, color: c.color };
  }
  return { format: 'tno-map-editor', version: 1, base: 'TNO 1.10.0c · 1962.1.1', owners, dmz: [...S.dmz], countries, deleted };
}
function save() { try { localStorage.setItem(SAVE_KEY, JSON.stringify(snapshot())); } catch (e) { console.warn(e); } }
function loadSnapshot(d) {
  resetToOriginal(true);
  for (const [t, v] of Object.entries(d.countries || {})) {
    const c = S.countries.get(t);
    if (c) Object.assign(c, v); else S.countries.set(t, { ...v, orig: false, deleted: false });
    writeCountryLUT(t);
  }
  for (const t of d.deleted || []) if (S.countries.has(t)) S.countries.get(t).deleted = true;
  for (const [s, t] of Object.entries(d.owners || {})) if (S.states[s] && S.countries.has(t)) { S.owner.set(+s, t); }
  for (const s of d.dmz || []) if (S.states[s]) S.dmz.add(+s);
  refreshAllLUT(); afterEdit();
}
function resetToOriginal(silent) {
  S.countries.clear();
  for (const [t, o] of Object.entries(S.origCountries)) S.countries.set(t, { ...o, orig: true, deleted: false });
  for (const s of S.ids) S.owner.set(s, S.states[s].orig);
  S.dmz.clear(); S.undo = []; S.redo = [];
  refreshAllLUT();
  if (!silent) { afterEdit(); }
}
function download(name, data, type) {
  const url = typeof data === 'string' ? URL.createObjectURL(new Blob([data], { type })) : URL.createObjectURL(data);
  const a = document.createElement('a'); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 2000);
}
$('exp-json').onclick = () => download('tno_map_edit.json', JSON.stringify(snapshot(), null, 1), 'application/json');
$('imp-json').onclick = () => $('imp-file').click();
$('imp-file').onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  try { const d = JSON.parse(await f.text()); if (d.format !== 'tno-map-editor') throw new Error('不是本编辑器的存档'); loadSnapshot(d); save(); }
  catch (err) { modal('导入失败', String(err.message || err), [['好']]); }
  e.target.value = '';
};
$('exp-png').onclick = () => {
  render();
  const c = document.createElement('canvas'); c.width = glc.width; c.height = glc.height;
  const x = c.getContext('2d'); x.drawImage(glc, 0, 0); x.drawImage(lc, 0, 0);
  c.toBlob((b) => download('tno_map.png', b), 'image/png');
};
$('exp-hoi').onclick = () => {
  const snap = snapshot();
  const by = new Map();
  for (const [s, t] of Object.entries(snap.owners)) { if (!by.has(t)) by.set(t, []); by.get(t).push(s); }
  let out = '# TNO 地图编辑器导出 —— 放进 effect（例如 on_startup / 事件 option）里执行\n# 基于 ' + snap.base + '\n\n';
  const newTags = Object.keys(snap.countries).filter((t) => !S.origCountries[t]);
  if (newTags.length) out += '# 注意：新建国家 ' + newTags.join(', ') + ' 需要你在 common/country_tags 等处自行定义\n\n';
  for (const [t, list] of by) { out += `${t} = {\n`; for (const s of list.sort((a, b) => a - b)) out += `\ttransfer_state = ${s}\t# ${S.states[s].en}\n`; out += '}\n'; }
  if (snap.dmz.length) { out += '\n# 非军事区\n'; for (const s of snap.dmz.sort((a, b) => a - b)) out += `${s} = { set_demilitarized_zone = yes }\n`; }
  const ren = Object.entries(snap.countries);
  if (ren.length) {
    out += '\n# ---- localisation（l_simp_chinese）----\n#l_simp_chinese:\n'; for (const [t, c] of ren) out += `# ${t}:0 "${c.cn}"\n# ${t}_DEF:0 "${c.cn}"\n`;
    out += '\n# ---- localisation（l_english）----\n#l_english:\n'; for (const [t, c] of ren) out += `# ${t}:0 "${c.en}"\n`;
    out += '\n# ---- common/countries/colors.txt ----\n'; for (const [t, c] of ren) { const [r, g, b] = hex2rgb(c.color); out += `# ${t} = { color = rgb { ${r} ${g} ${b} } color_ui = rgb { ${r} ${g} ${b} } }\n`; }
  }
  download('tno_map_edit.txt', out, 'text/plain');
};

// ------------------------------------------------------------------ boot
async function fetchProgress(url, label, base, part) {
  const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status);
  const len = +r.headers.get('content-length') || 0;
  if (!r.body || !len) { const b = await r.blob(); progress(label, base + part); return b; }
  const rd = r.body.getReader(); const chunks = []; let got = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; chunks.push(value); got += value.length; progress(label, base + part * got / len); }
  return new Blob(chunks);
}
async function boot() {
  try {
    initGL(glc);
    progress('载入州与国家…', 0.02);
    const meta = await (await fetch('data/map.json')).json();
    S.W = meta.w; S.H = meta.h;
    for (const [id, [owner, cn, en, flags, px]] of Object.entries(meta.states)) { S.states[id] = { cn, en, flags, px, orig: owner }; S.ids.push(+id); }
    for (const [t, [cn, en, color]] of Object.entries(meta.countries)) S.origCountries[t] = { cn, en, color };
    const [bs, bt, ba, bc, bn, br, bco, bci, bpv, bcl] = await Promise.all([
      fetchProgress('data/states.png', '载入地图…', 0.05, 0.12),
      fetchProgress('data/terrain.png', '载入地形…', 0.17, 0.1),
      fetchProgress('data/atlas.jpg', '载入地表贴图…', 0.27, 0.3),
      fetchProgress('data/colormap.jpg', '载入颜色图…', 0.57, 0.08),
      fetchProgress('data/normal.jpg', '载入法线…', 0.65, 0.07),
      fetchProgress('data/rivers.png', '载入河流…', 0.72, 0.04),
      fetchProgress('data/coast.png', '载入海岸…', 0.76, 0.03),
      fetchProgress('data/cities.png', '载入城市灯光…', 0.79, 0.01),
      fetchProgress('data/provinces.png', '载入省份…', 0.8, 0.04),
      fetchProgress('data/citylights.jpg', '载入城市灯光…', 0.84, 0.01),
    ]);
    progress('解码…', 0.8);
    const ib = await createImageBitmap(bs, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const oc = new OffscreenCanvas(S.W, S.H); const ox = oc.getContext('2d', { willReadFrequently: true, colorSpace: 'srgb' });
    ox.drawImage(ib, 0, 0); const px = ox.getImageData(0, 0, S.W, S.H).data;
    S.sid = new Uint16Array(S.W * S.H);
    for (let i = 0, j = 0; i < S.sid.length; i++, j += 4) S.sid[i] = (px[j] << 8) | px[j + 1];
    mkTex(0, S.W, S.H, px, gl.NEAREST);
    const bmp = (b) => createImageBitmap(b, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const [it, ia, ic, inm, ir, ico, ici, ipv, icl] = await Promise.all([bmp(bt), bmp(ba), bmp(bc), bmp(bn), bmp(br), bmp(bco), bmp(bci), bmp(bpv), bmp(bcl)]);
    mkTex(1, 0, 0, it, gl.NEAREST, gl.RGB);
    stateLUT = new Uint8Array(LUT_W * 64 * 4); countryLUT = new Uint8Array(CLUT_W * 64 * 4);
    texStateLUT = mkTex(2, LUT_W, 64, stateLUT, gl.NEAREST); texCountryLUT = mkTex(3, CLUT_W, 64, countryLUT, gl.NEAREST);
    mkTex(4, 0, 0, ia, gl.LINEAR_MIPMAP_LINEAR, gl.RGB);
    mkTex(5, 0, 0, ic, gl.LINEAR, gl.RGB);
    mkTex(6, 0, 0, inm, gl.LINEAR, gl.RGB);
    mkTex(7, 0, 0, ir, gl.LINEAR_MIPMAP_LINEAR, gl.RGB);
    mkTex(8, 0, 0, ico, gl.LINEAR, gl.RGB);
    mkTex(9, 0, 0, ici, gl.LINEAR, gl.RGB);
    mkTex(10, 0, 0, ipv, gl.NEAREST, gl.RGB);
    mkTex(11, 0, 0, icl, gl.LINEAR_MIPMAP_LINEAR, gl.RGB); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.useProgram(prog);
    [['uStates', 0], ['uTerr', 1], ['uSLUT', 2], ['uCLUT', 3], ['uAtlas', 4], ['uCM', 5], ['uNorm', 6], ['uRiv', 7], ['uCoast', 8], ['uCity', 9], ['uProv', 10], ['uCityL', 11]].forEach(([n, u]) => gl.uniform1i(uni[n], u));
    countryIdx(''); // idx 0 = water
    resetToOriginal(true);
    try { const d = JSON.parse(localStorage.getItem(SAVE_KEY) || 'null'); if (d) loadSnapshot(d); } catch (e) { console.warn(e); }
    progress('排版国名…', 0.92);
    buildGrid(); makeStone(); loadMapFont();
    resize(); fitView();
    if (matchMedia('(max-width: 700px)').matches) {   // phones: start on Europe instead of a thin world strip
      S.view.tpp = 900 / glc.width; S.view.x = 2700 - glc.width * S.view.tpp / 2; S.view.y = 470 - glc.height * S.view.tpp / 2;
    }
    clampView();
    if (document.fonts) { document.fonts.load('500 20px "Noto Sans SC"', '国').then(() => { need = true; }).catch(() => {}); }
    computeLabels();
    updateCard(); updateList(); updateStats(); updateInfo();
    $('loading').classList.add('done'); setTimeout(() => { $('loading').style.display = 'none'; }, 600);
    loop();
  } catch (e) {
    console.error(e); progress('出错：' + (e.message || e));
  }
}
window.addEventListener('resize', resize);
boot();
// debug hook
window.TNO = S;
window.TNO_bench = (n = 10) => { const t = performance.now(); for (let i = 0; i < n; i++) { render(); gl.finish(); } return (performance.now() - t) / n; };
window.TNO_lights = (k) => { S.lights = k; need = true; };
window.TNO_go =(x, y, tpp) => { S.view.x = x; S.view.y = y; if (tpp) S.view.tpp = tpp; clampView(); need = true; };
