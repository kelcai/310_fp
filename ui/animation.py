"""Animated wind-tunnel diagram.

Python sends the SOLVED flow field (wall profile, V(x), T, P at stations)
to a small self-contained HTML5-canvas script. The script only *displays*
the solution: particles are advected with the solver's local velocity
V(x), and their lateral position follows the walls (quasi-1-D streamlines).
No physics is computed in JavaScript, so the visuals cannot drift from the
numbers. The start/pause/reset buttons control the animation clock; the
fan spin-up/coast-down ramp is a visual effect only (the solution shown is
the steady state).
"""
import json
import numpy as np


def _downsample(sol, n=240):
    xs = np.linspace(0.0, sol.geom.length, n)
    return dict(
        x=xs.round(4).tolist(),
        s=np.interp(xs, sol.x, sol.s).round(4).tolist(),
        V=np.interp(xs, sol.x, sol.V).round(4).tolist(),
    )


def tunnel_payload(sol, perf, label="", color="#338ced"):
    """Everything the canvas needs for one tunnel."""
    g = sol.geom
    st = []
    names = ["Inlet", "Nozzle in", "Test section", "Diffuser in", "Exit"]
    for k in range(5):
        d = sol.at(k)
        st.append(dict(name=names[k], x=round(float(d["x"]), 4), V=round(float(d["V"]), 2),
                       T=round(float(d["T"]) - 273.15, 2), P=round(float(d["P"]) / 1e3, 3),
                       v=round(float(d["v"]), 4)))
    th = g.diffuser_equiv_cone_half_angle_deg
    return dict(
        label=label, color=color, profile=_downsample(sol), stations=st,
        bounds=[round(b, 4) for b in g.stations], fan_on=bool(sol.mdot > 0),
        separated=bool(th > 5.0), sep_strength=float(min(1.0, max(0.0, (th - 5.0) / 5.0))),
        quintic=g.contraction_profile == "quintic",
    )


def render(tunnels, height=360, key="tunnel"):
    """Return HTML for one or more stacked animated tunnels sharing one scale."""
    data = json.dumps(tunnels)
    total_h = height * len(tunnels)
    return f"""
<div id="{key}-wrap" style="font-family:Inter,Segoe UI,Helvetica,Arial,sans-serif;color:#efefef;">
  <div style="display:flex;gap:8px;align-items:center;margin-bottom:6px;">
    <button id="{key}-start" class="b">&#9654; Start</button>
    <button id="{key}-pause" class="b">&#10074;&#10074; Pause</button>
    <button id="{key}-reset" class="b">&#8634; Reset</button>
    <span id="{key}-status" style="margin-left:8px;font-size:13px;color:#9c9c9c"></span>
  </div>
  <canvas id="{key}-cv" style="width:100%;height:{total_h}px;background:#11151c;border-radius:10px;"></canvas>
</div>
<style>
 .b{{background:#232a35;color:#efefef;border:1px solid #3a4452;border-radius:6px;
     padding:5px 12px;font-size:13px;cursor:pointer}}
 .b:hover{{background:#2d3644}}
</style>
<script>
(function(){{
const T = {data};
const cv = document.getElementById("{key}-cv");
const ctx = cv.getContext("2d");
const status = document.getElementById("{key}-status");
const PANEL_H = {height};
let running = true, ramp = 0, last = performance.now();
const Lmax = Math.max(...T.map(t => t.profile.x[t.profile.x.length-1]));
const Smax = Math.max(...T.map(t => Math.max(...t.profile.s)));
const Vmax = Math.max(1, ...T.map(t => Math.max(...t.profile.V)));

function resize(){{
  const r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  cv.width = r.width * d; cv.height = r.height * d; ctx.setTransform(d,0,0,d,0,0);
}}
window.addEventListener("resize", resize); resize();

// sequential velocity colour ramp (one hue, dark -> light on a dark surface)
const RAMP = ["#0e3d7e","#1757ac","#1b64be","#257de0","#338ced","#519ced","#84b9f3","#b6d5f8","#e6f1fe"];
function vcol(v){{
  const f = Math.max(0, Math.min(0.999, v / Vmax)) * (RAMP.length - 1);
  return RAMP[Math.floor(f + 0.5)];
}}
function interp(xs, ys, x){{
  if (x <= xs[0]) return ys[0];
  const n = xs.length - 1; if (x >= xs[n]) return ys[n];
  const dx = xs[1] - xs[0]; const i = Math.floor((x - xs[0]) / dx);
  const f = (x - xs[i]) / dx; return ys[i] * (1 - f) + ys[i+1] * f;
}}

// particles: (x along tunnel [m], eta in [-1,1] fraction of local half-height)
T.forEach(t => {{
  t.parts = [];
  for (let i = 0; i < 260; i++) t.parts.push({{x: Math.random() * t.profile.x[t.profile.x.length-1],
                                                 e: Math.random() * 1.9 - 0.95, ph: Math.random() * 6.28}});
  t.fanAngle = 0;
}});
function reseed(){{ T.forEach(t => t.parts.forEach(p => {{ p.x = Math.random() * Lmax * 0.98; p.e = Math.random()*1.9-0.95; }})); }}

function geom(panel){{
  const W = cv.getBoundingClientRect().width;
  const padL = 18, padR = 70, top = panel * PANEL_H;
  const sx = (W - padL - padR) / Lmax;
  const sy = (PANEL_H - 120) / Smax;
  const cy = top + 40 + (PANEL_H - 120) / 2;
  return {{W, padL, padR, sx, sy, cy, top}};
}}

function drawTunnel(t, panel, dt){{
  const G = geom(panel), P = t.profile, L = P.x[P.x.length-1];
  const X = x => G.padL + x * G.sx;
  const H = x => interp(P.x, P.s, x) / 2 * G.sy;

  // velocity heat map inside the duct
  for (let i = 0; i < P.x.length - 1; i++){{
    const x0 = X(P.x[i]), x1 = X(P.x[i+1]) + 1.5, h = P.s[i] / 2 * G.sy;
    ctx.fillStyle = vcol(P.V[i] * ramp); ctx.globalAlpha = 0.28;
    ctx.fillRect(x0, G.cy - h, x1 - x0, 2 * h);
  }}
  ctx.globalAlpha = 1;

  // walls
  ctx.lineWidth = 3; ctx.strokeStyle = "#c9d1dc";
  [1, -1].forEach(sg => {{
    ctx.beginPath();
    P.x.forEach((x, i) => {{ const y = G.cy - sg * P.s[i] / 2 * G.sy; i ? ctx.lineTo(X(x), y) : ctx.moveTo(X(x), y); }});
    ctx.stroke();
  }});

  // honeycomb + screens in the settling section
  const b = t.bounds;
  ctx.strokeStyle = "#6b7685"; ctx.lineWidth = 1;
  for (let k = 0; k < 3; k++){{
    const xx = X(b[0] + (k + 0.5) * (b[1] - b[0]) / 3), h = H(b[0]);
    ctx.setLineDash(k === 0 ? [] : [2, 3]);
    ctx.beginPath(); ctx.moveTo(xx, G.cy - h); ctx.lineTo(xx, G.cy + h); ctx.stroke();
  }}
  ctx.setLineDash([]);

  // section labels + dividers
  const names = ["Settling", t.quintic ? "Contraction (nozzle, 5th-order)" : "Contraction (nozzle, conical)",
                 "Test section", "Diffuser"];
  ctx.font = "12px Inter, sans-serif"; ctx.fillStyle = "#9c9c9c"; ctx.textAlign = "center";
  for (let k = 0; k < 4; k++){{
    const xm = X((b[k] + b[k+1]) / 2);
    let nm = names[k];
    const wsec = X(b[k+1]) - X(b[k]);
    if (ctx.measureText(nm).width > wsec - 4) nm = k === 1 ? "Nozzle" : (k === 0 ? "" : nm);
    ctx.fillText(nm, xm, G.top + 36);
    if (k) {{ ctx.strokeStyle = "#3a4452"; ctx.setLineDash([3,4]);
      ctx.beginPath(); ctx.moveTo(X(b[k]), G.top + 36); ctx.lineTo(X(b[k]), G.top + PANEL_H - 74); ctx.stroke(); ctx.setLineDash([]); }}
  }}
  ctx.textAlign = "left"; ctx.font = "bold 13px Inter, sans-serif"; ctx.fillStyle = "#efefef";
  ctx.fillText(t.label, G.padL, G.top + 14);

  // fan at the exit
  const fx = X(L) + 22, fh = H(L);
  t.fanAngle += dt * 0.025 * ramp * (Math.max(...P.V) / 4);
  ctx.fillStyle = "#232a35"; ctx.fillRect(X(L), G.cy - fh, 44, 2 * fh);
  ctx.strokeStyle = "#c9d1dc"; ctx.lineWidth = 2;
  for (let k = 0; k < 5; k++){{
    const a = t.fanAngle + k * 2 * Math.PI / 5;
    ctx.beginPath(); ctx.moveTo(fx, G.cy); ctx.lineTo(fx + 8 * Math.cos(a), G.cy + fh * 0.9 * Math.sin(a)); ctx.stroke();
  }}
  ctx.fillStyle = "#9c9c9c"; ctx.font = "11px Inter, sans-serif"; ctx.textAlign = "center";
  ctx.fillText("FAN", fx, G.cy + fh + 14);

  // particles
  const vscale = 2.2 * Lmax / Vmax;           // test-section crossing in ~ a few seconds
  const xs = b[3], sepX = xs + 0.25 * (b[4] - b[3]);
  t.parts.forEach(p => {{
    let u = interp(P.x, P.V, p.x) * ramp;
    let e = p.e;
    const sep = t.separated && p.x > sepX && Math.abs(p.e) > 1 - 0.55 * t.sep_strength - 0.25;
    if (sep){{ p.ph += dt * 0.004; u = u * (-0.25) ; e = p.e + 0.08 * Math.sin(p.ph); }}
    const x0 = p.x;
    p.x += u * vscale * dt / 1000 / Math.max(Lmax, 1) * 3;
    if (p.x > L || p.x < 0){{ p.x = 0; p.e = Math.random() * 1.9 - 0.95; }}
    if (sep && p.x < sepX) p.e *= 0.6;
    const y = G.cy - e * H(p.x);
    const len = Math.max(1.5, (p.x - x0) * G.sx * 3);
    ctx.strokeStyle = sep ? "#f47230" : vcol(u); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(X(p.x) - len, y); ctx.lineTo(X(p.x), y); ctx.stroke();
  }});
  if (t.separated){{
    ctx.fillStyle = "#f47230"; ctx.font = "12px Inter, sans-serif"; ctx.textAlign = "center";
    ctx.fillText("separated flow / backflow", X((xs + b[4]) / 2), G.cy - H(b[4]) - 8);
  }}

  // station readouts (pushed apart so labels never overlap)
  ctx.font = "11px Inter, sans-serif"; ctx.textAlign = "center";
  const shown = t.stations.filter((s, k) => k !== 1);
  const xsL = shown.map(s => Math.min(Math.max(X(s.x), 80), G.W - 110));
  for (let k = xsL.length - 2; k >= 0; k--) xsL[k] = Math.min(xsL[k], xsL[k+1] - 140);
  for (let k = 1; k < xsL.length; k++) xsL[k] = Math.max(xsL[k], xsL[k-1] + 140);
  shown.forEach((s, k) => {{
    const xx = xsL[k], y0 = G.top + PANEL_H - 66;
    ctx.fillStyle = "#efefef"; ctx.fillText(s.name, xx, y0);
    ctx.fillStyle = "#9c9c9c";
    ctx.fillText("V " + (s.V * (t.fan_on ? 1 : 0)).toFixed(1) + " m/s", xx, y0 + 14);
    ctx.fillText("T " + s.T.toFixed(2) + " C   P " + s.P.toFixed(2) + " kPa", xx, y0 + 28);
    ctx.fillText("v " + s.v.toFixed(4) + " m3/kg", xx, y0 + 42);
  }});
}}

function legend(){{
  const W = cv.getBoundingClientRect().width;
  const x0 = W - 250, y0 = 6;
  ctx.fillStyle = "#9c9c9c"; ctx.font = "11px Inter, sans-serif"; ctx.textAlign = "right";
  ctx.fillText("speed  0", x0 - 4, y0 + 9);
  for (let i = 0; i < RAMP.length; i++){{ ctx.fillStyle = RAMP[i]; ctx.fillRect(x0 + i * 14, y0, 14, 10); }}
  ctx.fillStyle = "#9c9c9c"; ctx.textAlign = "left";
  ctx.fillText(Vmax.toFixed(0) + " m/s", x0 + RAMP.length * 14 + 4, y0 + 9);
}}

function frame(now){{
  const dt = Math.min(50, now - last); last = now;
  const anyFan = T.some(t => t.fan_on);
  const target = running && anyFan ? 1 : 0;
  ramp += (target - ramp) * Math.min(1, dt / 600);     // visual spin-up / coast-down
  const r = cv.getBoundingClientRect();
  ctx.clearRect(0, 0, r.width, r.height);
  T.forEach((t, k) => drawTunnel(t, k, running ? dt : 0));
  legend();
  status.textContent = !anyFan ? "Fan OFF - use the Fan switch in the control panel"
                     : running ? (ramp < 0.98 ? "Fan spinning up..." : "Running (steady state)") : "Paused";
  requestAnimationFrame(frame);
}}
document.getElementById("{key}-start").onclick = () => {{ running = true; }};
document.getElementById("{key}-pause").onclick = () => {{ running = false; }};
document.getElementById("{key}-reset").onclick = () => {{ ramp = 0; reseed(); running = true; }};
requestAnimationFrame(frame);
}})();
</script>
"""
