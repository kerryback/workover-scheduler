"""
FastAPI app for workover rig scheduling.

Upload a CSV of wells (well_id, lat, lon, daily_loss, service_days)
and a CSV of rig starting locations (rig_id, lat, lon).
Uses greedy assignment by loss rate plus simulated annealing to minimize
total production loss, assuming rigs travel 30 mph on lease roads.
Displays the optimized schedule, total cost, and a histogram comparing
the result against 10,000 random feasible schedules.

Run with:
    uvicorn workover_app:app --reload
"""

import io
import math
import copy
import random
import base64
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, Response

app = FastAPI(title="Workover Rig Scheduler")

# 16x16 spinning-gear favicon (SVG served as ICO-compatible image)
_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
    '<text y=".9em" font-size="90">&#9881;</text></svg>'
)


@app.get("/favicon.ico")
async def favicon():
    return Response(content=_FAVICON_SVG.encode(), media_type="image/svg+xml")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RIG_SPEED_MPH = 30.0
SA_ITERATIONS = int(os.environ.get("SA_ITERATIONS", "200000"))


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in miles between two lat/lon points."""
    R = 3958.8  # Earth radius in miles
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def travel_hours(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return haversine_miles(lat1, lon1, lat2, lon2) / RIG_SPEED_MPH


def evaluate_schedule(
    wells: pd.DataFrame,
    rig_starts: List[Tuple[str, float, float]],
    assignments: List[List[int]],
) -> Tuple[float, pd.DataFrame]:
    """
    Given well data and per-rig ordered lists of well indices, compute total
    production loss and return a detailed schedule DataFrame.

    Production loss for each well =
        daily_loss * (time until rig arrives + service_days)
    where arrival time accounts for travel from the rig's previous location
    plus service time at all preceding wells.
    """
    records = []
    total_loss = 0.0

    for rig_idx, well_indices in enumerate(assignments):
        rig_id, current_lat, current_lon = rig_starts[rig_idx]
        elapsed = 0.0  # hours elapsed for this rig

        for idx in well_indices:
            w = wells.iloc[idx]
            t_travel = travel_hours(current_lat, current_lon, w["lat"], w["lon"])
            arrival = elapsed + t_travel
            service_hrs = w["service_days"] * 24.0
            # Production lost while waiting + while being serviced
            well_loss = w["daily_loss"] * (arrival + service_hrs) / 24.0
            total_loss += well_loss

            records.append(
                {
                    "rig": rig_id,
                    "well_id": w["well_id"],
                    "lat": w["lat"],
                    "lon": w["lon"],
                    "daily_loss": w["daily_loss"],
                    "service_days": w["service_days"],
                    "travel_hrs": round(t_travel, 2),
                    "arrival_hr": round(arrival, 2),
                    "well_loss": round(well_loss, 2),
                }
            )

            elapsed = arrival + service_hrs
            current_lat, current_lon = w["lat"], w["lon"]

    schedule_df = pd.DataFrame(records)
    return total_loss, schedule_df


# ---------------------------------------------------------------------------
# Greedy initial solution (assign by highest daily_loss first)
# ---------------------------------------------------------------------------


def greedy_schedule(
    wells: pd.DataFrame,
    rig_starts: List[Tuple[str, float, float]],
) -> List[List[int]]:
    n_rigs = len(rig_starts)
    assignments: List[List[int]] = [[] for _ in range(n_rigs)]
    rig_time = [0.0] * n_rigs  # elapsed time per rig
    rig_pos = [(r[1], r[2]) for r in rig_starts]  # current position per rig

    # Sort wells by daily_loss descending (greedy by loss rate)
    order = wells["daily_loss"].values.argsort()[::-1]

    for idx in order:
        w = wells.iloc[idx]
        # Assign to rig that can reach this well soonest
        best_rig = -1
        best_arrival = float("inf")
        for r in range(n_rigs):
            t = rig_time[r] + travel_hours(rig_pos[r][0], rig_pos[r][1], w["lat"], w["lon"])
            if t < best_arrival:
                best_arrival = t
                best_rig = r

        assignments[best_rig].append(int(idx))
        service_hrs = w["service_days"] * 24.0
        rig_time[best_rig] = best_arrival + service_hrs
        rig_pos[best_rig] = (w["lat"], w["lon"])

    return assignments


# ---------------------------------------------------------------------------
# Simulated annealing
# ---------------------------------------------------------------------------


def simulated_annealing(
    wells: pd.DataFrame,
    rig_starts: List[Tuple[str, float, float]],
    initial: List[List[int]],
    n_iter: int = SA_ITERATIONS,
    t_start: float = 500.0,
    t_end: float = 0.1,
) -> List[List[int]]:
    best = copy.deepcopy(initial)
    best_cost, _ = evaluate_schedule(wells, rig_starts, best)
    current = copy.deepcopy(best)
    current_cost = best_cost

    rng = random.Random(42)
    n_rigs = len(rig_starts)
    cooling = (t_end / t_start) ** (1.0 / n_iter)
    temp = t_start

    for _ in range(n_iter):
        neighbor = copy.deepcopy(current)

        # Choose a random move: swap within a rig, or move a well between rigs
        move = rng.random()
        if move < 0.5:
            # Swap two wells within a random rig
            r = rng.randrange(n_rigs)
            if len(neighbor[r]) >= 2:
                i, j = rng.sample(range(len(neighbor[r])), 2)
                neighbor[r][i], neighbor[r][j] = neighbor[r][j], neighbor[r][i]
            else:
                continue
        else:
            # Move a well from one rig to another
            non_empty = [r for r in range(n_rigs) if len(neighbor[r]) > 0]
            if not non_empty:
                continue
            src = rng.choice(non_empty)
            dst = rng.choice([r for r in range(n_rigs) if r != src])
            idx_pos = rng.randrange(len(neighbor[src]))
            well_idx = neighbor[src].pop(idx_pos)
            insert_pos = rng.randint(0, len(neighbor[dst]))
            neighbor[dst].insert(insert_pos, well_idx)

        neighbor_cost, _ = evaluate_schedule(wells, rig_starts, neighbor)
        delta = neighbor_cost - current_cost

        if delta < 0 or rng.random() < math.exp(-delta / temp):
            current = neighbor
            current_cost = neighbor_cost
            if current_cost < best_cost:
                best = copy.deepcopy(current)
                best_cost = current_cost

        temp *= cooling

    return best


# ---------------------------------------------------------------------------
# Random feasible schedules for histogram
# ---------------------------------------------------------------------------


def random_schedule(
    n_wells: int,
    n_rigs: int,
    rng: random.Random,
) -> List[List[int]]:
    indices = list(range(n_wells))
    rng.shuffle(indices)
    assignments: List[List[int]] = [[] for _ in range(n_rigs)]
    for i, idx in enumerate(indices):
        assignments[i % n_rigs].append(idx)
    # Shuffle order within each rig
    for a in assignments:
        rng.shuffle(a)
    return assignments


def generate_histogram(optimized_cost: float, random_costs: List[float]) -> str:
    """Return a base64-encoded PNG histogram."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(random_costs, bins=60, color="#4a90d9", edgecolor="white", alpha=0.8, label="Random schedules")
    ax.axvline(optimized_cost, color="#d94a4a", linewidth=2.5, linestyle="--", label=f"Optimized: {optimized_cost:,.0f}")
    ax.set_xlabel("Total Production Loss ($)")
    ax.set_ylabel("Frequency")
    ax.set_title("Optimized vs. 10,000 Random Feasible Schedules")
    ax.legend()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def generate_route_map(
    wells: pd.DataFrame,
    rig_starts: List[Tuple[str, float, float]],
    assignments: List[List[int]],
) -> str:
    """Return a base64-encoded PNG map of wells, rig starts, and optimal paths."""
    rig_colors = ["#2563eb", "#d97706", "#059669", "#dc2626", "#7c3aed", "#db2777"]
    fig, ax = plt.subplots(figsize=(8, 7))

    # Plot all wells as gray dots first (background)
    ax.scatter(
        wells["lon"], wells["lat"],
        c="#cbd5e1", s=60, zorder=2, edgecolors="white", linewidths=0.5,
    )

    # Plot each rig's path
    for rig_idx, well_indices in enumerate(assignments):
        color = rig_colors[rig_idx % len(rig_colors)]
        rig_id, start_lat, start_lon = rig_starts[rig_idx]

        # Build path: start -> well1 -> well2 -> ...
        path_lats = [start_lat] + [wells.iloc[i]["lat"] for i in well_indices]
        path_lons = [start_lon] + [wells.iloc[i]["lon"] for i in well_indices]

        # Draw path lines
        ax.plot(path_lons, path_lats, color=color, linewidth=1.8, alpha=0.7, zorder=3)

        # Draw arrows along the path
        for k in range(len(path_lats) - 1):
            ax.annotate(
                "", xy=(path_lons[k + 1], path_lats[k + 1]),
                xytext=(path_lons[k], path_lats[k]),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5),
                zorder=4,
            )

        # Plot wells served by this rig
        wlats = [wells.iloc[i]["lat"] for i in well_indices]
        wlons = [wells.iloc[i]["lon"] for i in well_indices]
        ax.scatter(wlons, wlats, c=color, s=70, zorder=5, edgecolors="white", linewidths=0.8, label=rig_id)

        # Label wells with their IDs
        for i in well_indices:
            ax.annotate(
                wells.iloc[i]["well_id"], (wells.iloc[i]["lon"], wells.iloc[i]["lat"]),
                textcoords="offset points", xytext=(5, 5), fontsize=7, color=color, fontweight="bold",
                zorder=6,
            )

    # Plot rig starting locations
    start_lons = [r[2] for r in rig_starts]
    start_lats = [r[1] for r in rig_starts]
    ax.scatter(start_lons, start_lats, c="black", s=120, marker="*", zorder=7, label="Rig start")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Optimized Rig Routes")
    ax.legend(loc="best", fontsize=9)
    ax.set_aspect("equal")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------

LANDING_HTML = """\
<!DOCTYPE html>
<html>
<head>
<title>Workover Rig Scheduler</title>
<style>
  body { font-family: 'Segoe UI', Arial, sans-serif; max-width: 800px; margin: 40px auto; padding: 0 20px; background: #f5f5f5; }
  h1 { color: #2c3e50; }
  .card { background: white; border-radius: 8px; padding: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-bottom: 20px; }
  label { display: block; margin: 12px 0 4px; font-weight: 600; color: #34495e; }
  button { background: #2980b9; color: white; border: none; padding: 12px 32px; border-radius: 4px; cursor: pointer; font-size: 16px; margin-top: 16px; }
  button:hover { background: #1a6da0; }
  .hint { font-size: 13px; color: #888; margin-top: 2px; }

  .drop-zone {
    border: 2px dashed #b0bec5;
    border-radius: 8px;
    padding: 28px 16px;
    text-align: center;
    color: #78909c;
    cursor: pointer;
    transition: border-color 0.2s, background 0.2s;
    position: relative;
  }
  .drop-zone:hover, .drop-zone.dragover {
    border-color: #2980b9;
    background: #e3f2fd;
  }
  .drop-zone input[type="file"] {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
  }
  .drop-zone .file-name {
    margin-top: 6px;
    font-size: 13px;
    color: #2980b9;
    font-weight: 600;
  }
</style>
</head>
<body>
<h1>Workover Rig Scheduler</h1>
<div class="card">
<form action="/optimize" method="post" enctype="multipart/form-data">

  <label>Well Data CSV</label>
  <div class="drop-zone" id="wells-zone">
    Browse or drag &amp; drop a CSV file
    <div class="file-name" id="wells-name"></div>
    <input type="file" name="wells_file" accept=".csv" required id="wells-input">
  </div>
  <p class="hint">Columns: well_id, lat, lon, daily_loss, service_days</p>

  <label>Rig Locations CSV</label>
  <div class="drop-zone" id="rigs-zone">
    Browse or drag &amp; drop a CSV file
    <div class="file-name" id="rigs-name"></div>
    <input type="file" name="rigs_file" accept=".csv" required id="rigs-input">
  </div>
  <p class="hint">Columns: rig_id, lat, lon</p>

  <button type="submit" id="submit-btn">Optimize Schedule</button>
</form>
</div>

<div id="spinner-overlay" style="display:none; position:fixed; inset:0; background:rgba(255,255,255,0.85); z-index:9999; justify-content:center; align-items:center; flex-direction:column;">
  <div style="width:48px; height:48px; border:5px solid #e0e0e0; border-top-color:#2980b9; border-radius:50%; animation:spin 0.8s linear infinite;"></div>
  <p style="margin-top:16px; font-size:18px; color:#2c3e50; font-weight:600;">Optimizing schedule (%%ITERATIONS%% iterations)&hellip;</p>
</div>
<style>@keyframes spin { to { transform: rotate(360deg); } }</style>

<script>
function setupDropZone(zoneId, inputId, nameId) {
  const zone = document.getElementById(zoneId);
  const input = document.getElementById(inputId);
  const nameEl = document.getElementById(nameId);

  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      nameEl.textContent = e.dataTransfer.files[0].name;
    }
  });
  input.addEventListener('change', () => {
    nameEl.textContent = input.files.length ? input.files[0].name : '';
  });
}
setupDropZone('wells-zone', 'wells-input', 'wells-name');
setupDropZone('rigs-zone', 'rigs-input', 'rigs-name');

document.querySelector('form').addEventListener('submit', function() {
  document.getElementById('spinner-overlay').style.display = 'flex';
  document.getElementById('submit-btn').disabled = true;
});
</script>
</body>
</html>
"""


def results_html(
    total_cost: float,
    schedule_df: pd.DataFrame,
    histogram_b64: str,
    route_map_b64: str,
    n_random: int,
    random_beat_pct: float,
) -> str:
    table_rows = ""
    for _, row in schedule_df.iterrows():
        table_rows += (
            f"<tr><td>{row['rig']}</td><td>{row['well_id']}</td>"
            f"<td>{row['lat']:.4f}</td><td>{row['lon']:.4f}</td>"
            f"<td>${row['daily_loss']:,.0f}</td><td>{row['service_days']}</td>"
            f"<td>{row['travel_hrs']:.2f}</td><td>{row['arrival_hr']:.2f}</td>"
            f"<td>${row['well_loss']:,.2f}</td></tr>\n"
        )

    return f"""\
<!DOCTYPE html>
<html>
<head>
<title>Optimization Results</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 1100px; margin: 40px auto; padding: 0 20px; background: #f5f5f5; }}
  h1 {{ color: #2c3e50; }}
  h2 {{ color: #34495e; }}
  .card {{ background: white; border-radius: 8px; padding: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-bottom: 20px; }}
  .stat {{ font-size: 28px; color: #2980b9; font-weight: bold; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
  th {{ background: #2c3e50; color: white; padding: 10px 8px; text-align: left; }}
  td {{ padding: 8px; border-bottom: 1px solid #eee; }}
  tr:hover {{ background: #f0f6fb; }}
  img {{ max-width: 100%; border-radius: 4px; }}
  a {{ color: #2980b9; }}
</style>
</head>
<body>
<h1>Optimization Results</h1>

<div class="card">
  <h2>Total Production Loss</h2>
  <p class="stat">${total_cost:,.2f}</p>
  <p>The optimized schedule beats <strong>{random_beat_pct:.1f}%</strong> of {n_random:,} random feasible schedules.</p>
</div>

<div class="card">
  <h2>Optimized Schedule</h2>
  <table>
    <tr><th>Rig</th><th>Well ID</th><th>Lat</th><th>Lon</th><th>Daily Loss</th><th>Service Days</th><th>Travel Hrs</th><th>Arrival Hr</th><th>Well Loss</th></tr>
    {table_rows}
  </table>
</div>

<div class="card">
  <h2>Optimized Rig Routes</h2>
  <img src="data:image/png;base64,{route_map_b64}" alt="Route Map">
</div>

<div class="card">
  <h2>Histogram: Optimized vs. Random Schedules</h2>
  <img src="data:image/png;base64,{histogram_b64}" alt="Histogram">
</div>

<p><a href="/">Back to input</a></p>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def landing():
    return LANDING_HTML.replace("%%ITERATIONS%%", f"{SA_ITERATIONS:,}")


@app.post("/optimize", response_class=HTMLResponse)
async def optimize(
    wells_file: UploadFile = File(...),
    rigs_file: UploadFile = File(...),
):
    # Parse wells CSV
    wells_bytes = await wells_file.read()
    wells = pd.read_csv(io.BytesIO(wells_bytes))
    required_wells = {"well_id", "lat", "lon", "daily_loss", "service_days"}
    if not required_wells.issubset(set(wells.columns)):
        return HTMLResponse(
            f"<h2>Error</h2><p>Wells CSV must contain columns: {', '.join(sorted(required_wells))}</p>"
            f"<p>Found: {', '.join(wells.columns.tolist())}</p><p><a href='/'>Back</a></p>",
            status_code=400,
        )

    # Parse rigs CSV
    rigs_bytes = await rigs_file.read()
    rigs = pd.read_csv(io.BytesIO(rigs_bytes))
    required_rigs = {"rig_id", "lat", "lon"}
    if not required_rigs.issubset(set(rigs.columns)):
        return HTMLResponse(
            f"<h2>Error</h2><p>Rigs CSV must contain columns: {', '.join(sorted(required_rigs))}</p>"
            f"<p>Found: {', '.join(rigs.columns.tolist())}</p><p><a href='/'>Back</a></p>",
            status_code=400,
        )

    n_rigs = len(rigs)
    rig_starts: List[Tuple[str, float, float]] = [
        (str(row["rig_id"]), float(row["lat"]), float(row["lon"]))
        for _, row in rigs.iterrows()
    ]

    # Greedy initial solution
    initial = greedy_schedule(wells, rig_starts)

    # Simulated annealing
    optimized = simulated_annealing(wells, rig_starts, initial)
    total_cost, schedule_df = evaluate_schedule(wells, rig_starts, optimized)

    # Generate 10,000 random feasible schedules
    n_random = 10_000
    rng = random.Random(123)
    random_costs = []
    for _ in range(n_random):
        rand_assign = random_schedule(len(wells), n_rigs, rng)
        rc, _ = evaluate_schedule(wells, rig_starts, rand_assign)
        random_costs.append(rc)

    random_beat_pct = 100.0 * sum(1 for c in random_costs if c > total_cost) / n_random
    histogram_b64 = generate_histogram(total_cost, random_costs)
    route_map_b64 = generate_route_map(wells, rig_starts, optimized)

    return results_html(total_cost, schedule_df, histogram_b64, route_map_b64, n_random, random_beat_pct)
