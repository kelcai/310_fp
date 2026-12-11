# Wind Tunnel Nozzle + Diffuser Virtual Lab (AME 310 Final Project)

An interactive thermodynamics "virtual laboratory" for **SSSF option 2 - a combination
of two steady-flow devices: a nozzle and a diffuser**. The nozzle is modeled as the **contraction
section** and the diffuser is the **diffuser section** of the low-speed wind tunnel from
the Wind Tunnel PDR dimensions (12×12 ft settling chamber → 4×4 ft test section → 5 ft diameter circular diffuser exit).

Players operate the tunnel (fan start/stop, speed set-point), change the intake
**temperature**, **specific volume**, the **areas** and the nozzle/diffuser lengths, and see the
flow respond in an animated tunnel, live plots and engineering metrics.

![Home](docs/screenshots/home.png)

## Run it

### Option 0 - from the ZIP, no GitHub needed
1. Install Python 3.10 or newer from <https://www.python.org/downloads/> (on Windows tick
   **"Add python.exe to PATH"** in the installer).
2. Unzip the folder anywhere.
3. **Windows:** double-click `run_windows.bat`. **Mac/Linux:** run `bash run_mac_linux.sh`.
   The first run installs the packages (needs internet once, ~1 minute); after that it starts
   straight away and opens `http://localhost:8501` in your browser.

### Option 1 - locally (easiest)
```bash
git clone https://github.com/kelcai/310_fp.git
cd 310_fp
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Streamlit opens `http://localhost:8501`. It also prints a **Network URL**
(`http://<your-ip>:8501`): anyone on the same Wi-Fi (e.g. classmates during the demo) can open it.

### Option 2 - free public link (Streamlit Community Cloud)
1. Push this repo to GitHub (done).
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app**.
3. Pick repo `kelcai/310_fp`, branch `main`, main file `app.py`, then **Deploy**.
4. You get a shareable `https://<name>.streamlit.app` URL. Private repos work too once the
   Streamlit GitHub app is granted access.

### Tests
```bash
python -m pytest -q
```

## Features vs. rubric

| Rubric item | Where |
|---|---|
| Main menu | Sidebar **Main menu**: Home, Free Play, Mission Mode, Comparison, Validation, Theory |
| Equipment operation | Fan on/off, speed set-point (test-section or inlet), intake T and v, three areas, contraction/diffuser lengths, wall heat Q̇, fan efficiency; animation Start / Pause / Reset; control-panel Reset |
| Changes reflected visually | Animated tunnel: particles move at the solved V(x), wall shape follows A(x), colour = speed, separated-flow backflow shown in the diffuser, station readouts of V, T, P, v |
| Tunnel geometry | PDR design: smooth 5th-order contraction (12×12 → 4×4 ft) + 11.45 ft, 2.5° diffuser (4×4 ft square → 5 ft diameter circle); areas and lengths adjustable |
| Inlet/outlet conditions of each device | "Nozzle & diffuser states" tab: P, T, v, ρ, V, M, P0, h, KE at 5 stations + device performance tables |
| Mass flow & energy transfer | ṁ, Δh, ΔKE per device, energy-exchange chart, loss breakdown, fan power, entropy generation / exergy destroyed |
| Mission mode | 5 missions (design point, hot day, shortened diffuser, fix the inefficient tunnel, energy champion) with live objectives, locked controls, submit + feedback |
| Free-play mode | No restrictions; save runs to a run log |
| Comparison (≥ 2 cases) | Two operating cases of the PDR tunnel (default: PDR design vs a larger 5.64 ft outlet); side-by-side animations, difference table (P, T, v, ṁ, energy transfer, fan work, efficiency, score), overlaid profiles, loss and T–s comparisons |
| Engineering scoring + warnings | Score from energy ratio, diffuser efficiency, flow quality, limit compliance and conservation accuracy; warnings for diffuser separation, structural flow limit (41 m³/s), fan overload, compressibility, CR window, envelope, invalid inputs, choking |
| Assumptions | Theory page and below |
| Validation | Validation page + `tests/`: mass/energy residuals, ideal-gas law, 2nd law, isentropic and Bernoulli limits, grid convergence (observed 2nd order), solver-tolerance independence |
| Model separate from UI | `physics/` has no Streamlit imports |

## Code layout
```
app.py                 page layout + navigation only
physics/properties.py  ideal-gas air, constant cp, Sutherland viscosity
physics/geometry.py    section layout from the PDR, A(x)
physics/losses.py      friction, honeycomb/screens, diffuser expansion loss
physics/solver.py      SSSF marching solver (Newton Mach solve, Heun march, Illinois root find)
physics/performance.py engineering metrics + operating-limit warnings
physics/validation.py  conservation and numerical checks
game/scoring.py        engineering score
game/missions.py       mission definitions and objective checks
ui/controls.py         sidebar equipment controls
ui/animation.py        animated canvas (displays the solved field only)
ui/plots.py            Plotly figures
tests/                 pytest validation suite
```

## Model summary
* Steady, quasi-1-D, compressible flow of ideal-gas air with constant cp (= γR/(γ−1)).
* Mass: ṁ = ρAV. Energy (SFEE, no shaft work, ΔPE = 0): h + V²/2 = h0,in + Q(x)/ṁ.
* Irreversibilities as total-pressure losses: Darcy friction (Prandtl smooth-wall law),
  honeycomb + 2 screens, diffuser expansion loss k_e(θ) (Eckert, Mort & Jope, NASA TN D-8243;
  1.5-5° range blended with a cubic so the curve is continuous), Rayleigh heating term.
* Fan (outside the CV) supplies the losses plus the exit kinetic-energy dump.

**Assumed values not given in the PDR:** contraction length 12 ft, fan rating 25 kW,
fan efficiency 0.75, screen wire diameter 0.035 in, honeycomb K = 0.30.

## Credits
Visual idea (animated flow particles) inspired by
[caspar-11-code/wind-tunnel](https://github.com/caspar-11-code/wind-tunnel). No code was copied:
that project uses a Lattice-Boltzmann solver under the PolyForm Noncommercial licence; this
app is an independent thermodynamic SSSF model.
