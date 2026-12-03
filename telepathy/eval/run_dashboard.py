"""Serve a read-only view of the archive training traces on loopback."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from statistics import mean
from urllib.parse import urlsplit


TRACE_NAME = re.compile(r"([0-9]+)-.+\.json")


def read_json(path: Path) -> dict | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def average(values) -> float | None:
    measured = [value for value in values if isinstance(value, (int, float))]
    return mean(measured) if measured else None


def summarize(record: dict, step: int) -> dict:
    trials = [trial for round_ in record["rounds"] for trial in round_["trials"]]
    scored = [trial for trial in trials if isinstance(trial.get("net_reward"), (int, float))]
    archive = record.get("archive")
    batch_losses = record.get("batch_losses", [])
    return {
        "step": step,
        "problem": record.get("problem"),
        "statement": record.get("statement"),
        "trials": len(trials),
        "verified": sum(trial["result"].get("passed") is True for trial in trials),
        "archived": len(archive) if archive is not None else None,
        "robust_families": record.get("robust_families"),
        "robustness_checks": record.get("robustness_checks"),
        "batch_losses": batch_losses,
        "mean_loss": average(batch_losses),
        "mean_net": average(trial["net_reward"] for trial in scored),
        "mean_dense": average(trial["rewards"][0] for trial in scored),
        "mean_solve": average(trial["rewards"][1] for trial in scored),
        "mean_new_approach": average(trial["rewards"][2] for trial in scored),
        "mean_robust_reward": average(trial.get("robust_reward", 0) for trial in scored),
        "mean_revision_reward": average(trial.get("revision_reward", 0) for trial in scored),
        "mean_noop_deduction": average(-trial["noop_penalty"] for trial in scored),
        "mean_displacement": average(trial.get("displacement") for trial in trials),
        "noop_rate": average(trial["noop_penalty"] > 0 for trial in trials if "noop_penalty" in trial),
    }


def snapshot(directory: Path) -> dict:
    state_before = read_json(directory / "state.json") or {}
    episodes = []
    skipped = 0
    for path in directory.glob("*.json"):
        match = TRACE_NAME.fullmatch(path.name)
        if not match:
            continue
        record = read_json(path)
        try:
            if record is None:
                raise ValueError("Expected a trace object")
            episodes.append(summarize(record, int(match[1])))
        except (AttributeError, KeyError, TypeError, ValueError):
            skipped += 1
    episodes.sort(key=lambda episode: (episode["step"], episode["problem"] or ""))
    manifest = read_json(directory / "manifest.json") or {}
    archive_config = manifest.get("behavior_training", {}).get("archive", {})
    theorem_panel = state_before.get("panel") or archive_config.get("archive_panel") or []
    k = archive_config.get("archive_cases") or len(theorem_panel)
    checkpoint = state_before.get("step", 0)
    by_step = {episode["step"]: episode for episode in episodes}

    def mean_loss(first, last):
        return average(loss for step in range(first, last + 1)
                       for loss in by_step.get(step, {}).get("batch_losses", []))

    passes = []
    current_pass = None
    if k:
        for end in range(k, checkpoint + 1, k):
            rewards = [by_step.get(step, {}).get("mean_net") for step in range(end - k + 1, end + 1)]
            if any(reward is None for reward in rewards):
                continue
            value = mean(rewards)
            previous = passes[-1] if passes else None
            change = value - previous["mean_reward"] if previous and previous["epoch"] == end // k - 1 else None
            passes.append({"epoch": end // k, "mean_reward": value, "change": change,
                           "mean_loss": mean_loss(end - k + 1, end)})
        complete, saved = divmod(checkpoint, k)
        if complete < archive_config.get("archive_epochs", complete + 1):
            first = complete * k + 1
            rewards = [by_step.get(step, {}).get("mean_net") for step in range(first, checkpoint + 1)]
            current_pass = {"epoch": complete + 1, "saved": saved, "mean_reward": average(rewards),
                            "mean_loss": mean_loss(first, checkpoint)}
    return {
        "run": directory.name,
        "checkpoint": state_before.get("step"),
        "epoch": state_before.get("epoch"),
        "episodes_per_pass": k or None,
        "theorem_panel": theorem_panel,
        "planned_episodes": k * archive_config.get("archive_epochs", 0) or None,
        "passes": passes,
        "current_pass": current_pass,
        "episodes": episodes,
        "skipped_traces": skipped,
    }


PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Telepathy RL</title>
  <style>
    :root {
      color-scheme: dark; --bg: #111618; --panel: #181f22; --line: #2e3a3d;
      --text: #eaf0ee; --muted: #a5b6b3; --green: #70e0b6; --gold: #f4bd6a; --blue: #a9c6ff;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.45 system-ui, sans-serif; }
    main { width: min(1080px, calc(100% - 36px)); margin: 36px auto 54px; }
    header { display: flex; align-items: start; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
    h1, h2, p { margin: 0; }
    h1 { font-size: 32px; letter-spacing: -.035em; }
    h2 { font-size: 17px; }
    small, .muted, th { color: var(--muted); }
    small { font-size: 13px; }
    #poll { padding-top: 10px; }
    .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 16px; }
    #theorem { font: 14px/1.5 ui-monospace, monospace; overflow-wrap: anywhere; margin-top: 6px; }
    #statement { overflow-wrap: anywhere; white-space: pre-wrap; }
    .stats, .charts { display: grid; gap: 12px; }
    .stats { grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); margin-top: 20px; }
    .stats p { font-size: 24px; margin-top: 4px; font-variant-numeric: tabular-nums; }
    .training-units { display: flex; flex-wrap: wrap; gap: 8px 24px; margin: 12px 0; }
    .training-units strong { color: var(--text); }
    .charts { grid-template-columns: repeat(auto-fit, minmax(min(100%, 380px), 1fr)); margin: 12px 0; }
    canvas { display: block; width: 100%; height: 180px; margin-top: 10px; }
    .training-metrics { grid-template-columns: 1fr; }
    .chart-grain { display: flex; justify-content: flex-end; gap: 4px; margin-bottom: 6px; }
    .chart-grain button {
      font: inherit; color: var(--muted); background: transparent; border: 1px solid transparent;
      border-radius: 6px; padding: 4px 12px; cursor: pointer;
    }
    .chart-grain button:hover { color: var(--text); }
    .chart-grain button[aria-pressed="true"] {
      color: var(--text); background: var(--bg); border-color: var(--line);
    }
    .aligned-chart + .aligned-chart { margin-top: 12px; }
    .aligned-chart canvas { height: 130px; }
    #reward { height: 225px; }
    .key { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 5px; }
    .key span::before { content: ''; display: inline-block; width: 13px; height: 2px; margin: 0 5px 4px 0; background: var(--key); }
    .key .bar::before { width: 9px; height: 9px; margin-bottom: 0; border-radius: 2px; }
    summary { cursor: pointer; }
    .table-scroll { overflow-x: auto; }
    table { border-collapse: collapse; width: 100%; margin-top: 9px; font-variant-numeric: tabular-nums; }
    td, th { padding: 8px 9px; text-align: right; border-top: 1px solid var(--line); white-space: nowrap; }
    th { font-size: 12px; font-weight: 500; }
    td:nth-child(3), th:nth-child(3) { text-align: left; }
    td:nth-child(3) { font-family: ui-monospace, monospace; font-size: 12px; }
    #theorem-comparison th:first-child { text-align: left; }
    #theorem-comparison tbody th { font-family: ui-monospace, monospace; }
    #theorem-comparison td { font: inherit; }
    #theorem-comparison td small { display: block; font-size: 11px; }
    #theorem-comparison .table-scroll { max-height: 340px; }
    .waiting { padding-top: 8px; }
  </style>
</head>
<body>
  <main>
    <header>
      <div><h1>Telepathy RL</h1><p class="muted" id="run">Loading run…</p></div>
      <small id="poll" role="status">Connecting…</small>
    </header>
    <section class="stats" aria-label="Run status">
      <article class="panel"><small>Saved checkpoint</small><p id="checkpoint">—</p></article>
      <article class="panel"><small>Edits checked</small><p id="trials">—</p></article>
      <article class="panel"><small>Verified passes</small><p id="verified">—</p></article>
      <article class="panel"><small>Robust families</small><p id="families" title="Count for the latest episode">—</p></article>
    </section>
    <section class="panel training-units" aria-label="Training units, from largest to smallest">
      <small><strong>Epoch</strong> · <span id="epoch-definition">One pass over the theorem panel</span></small>
      <small><strong>Episode</strong> · One theorem, one policy update</small>
      <small><strong>Batch</strong> · One backward pass within an episode</small>
    </section>
    <section class="charts training-metrics" aria-label="Training metrics">
      <article class="panel">
        <div class="chart-grain" role="group" aria-label="Reward and loss chart interval">
          <button type="button" data-chart-grain="Epoch" aria-pressed="true">Epoch</button>
          <button type="button" data-chart-grain="Episode" aria-pressed="false">Episode</button>
        </div>
        <section class="aligned-chart">
          <h2 id="reward-heading">Mean reward per epoch</h2>
          <small id="pass-summary">Waiting for episodes</small>
          <canvas id="passes" role="img" aria-labelledby="reward-heading"></canvas>
        </section>
        <section class="aligned-chart">
          <h2 id="loss-heading">Mean policy loss per epoch</h2>
          <small>Average of signed batch losses</small>
          <canvas id="loss" role="img" aria-labelledby="loss-heading"></canvas>
        </section>
      </article>
      <article class="panel" id="theorem-comparison" hidden>
        <h2>Reward by theorem</h2>
        <div class="table-scroll">
          <table aria-label="Same theorems compared across epochs">
            <thead><tr id="theorem-columns"></tr></thead>
            <tbody id="theorem-comparison-rows"></tbody>
          </table>
        </div>
      </article>
    </section>
    <details class="panel" id="episode-details">
      <summary>Episode details</summary>
      <p id="theorem">Waiting for the first trace</p>
      <small id="statement"></small>
      <section class="charts" aria-label="Episode charts">
      <article class="panel">
        <h2>Reward per edit</h2>
        <canvas id="reward" role="img" aria-label="Episode mean rewards. Stacked bars show contributions and no-op penalties. The white line shows Net."></canvas>
        <small class="key" id="reward-key"></small>
      </article>
      <article class="panel">
        <h2>Proof outcomes</h2>
        <canvas id="outcomes" role="img" aria-label="Verified pass rate, no-op rate, and mean displacement by episode"></canvas>
        <small class="key"><span style="--key: var(--green)">Verified pass rate</span><span style="--key: var(--gold)">No-op rate</span><span style="--key: var(--blue)">Mean displacement</span></small>
      </article>
      </section>
      <p id="empty" class="waiting muted">Waiting for the first trace</p>
      <div class="table-scroll">
        <table id="history" hidden>
          <thead><tr><th scope="col">Epoch</th><th scope="col">Episode</th><th scope="col">Theorem</th><th scope="col">Batches</th><th scope="col">Edits</th><th scope="col">Verified</th><th scope="col">Archived</th><th scope="col">Robust families</th><th scope="col">Rechecks</th><th scope="col">Displacement</th><th scope="col">No-ops</th></tr></thead>
          <tbody id="rows"></tbody>
        </table>
      </div>
    </details>
  </main>
  <script>
    const get = id => document.getElementById(id);
    const show = (id, value) => { get(id).textContent = value ?? "—"; };
    const number = value => value == null ? "—" : value.toFixed(2);
    const percent = value => value == null ? "—" : Math.round(value * 100) + "%";
    const colors = ["#70e0b6", "#f4bd6a", "#a9c6ff"];
    const rewardParts = [
      ["mean_solve", "Verified solve", "#41b8a0"],
      ["mean_new_approach", "New approach", "#6498ec"],
      ["mean_dense", "Displacement", "#efbd64"],
      ["mean_robust_reward", "Robustness", "#b795f3"],
      ["mean_revision_reward", "Revision novelty", "#68b8d6"],
      ["mean_noop_deduction", "No-op penalty", "#f07f89"],
    ];
    const netColor = "#ffffff";
    for (const [label, color, className] of [
      ["Net", netColor, ""], ...rewardParts.map(([, label, color]) => [label, color, "bar"]),
    ]) {
      const item = document.createElement("span");
      item.textContent = label;
      item.className = className;
      item.style.setProperty("--key", color);
      get("reward-key").append(item);
    }
    let episodes = [];
    let passes = [];
    let currentPass = null;
    let checkpoint = 0;
    let episodesPerPass = 0;
    let plannedEpisodes = 0;
    let chartGrain = "Epoch";
    const grainButtons = document.querySelectorAll("[data-chart-grain]");
    for (const button of grainButtons) {
      button.addEventListener("click", () => {
        chartGrain = button.dataset.chartGrain;
        for (const choice of grainButtons) {
          choice.setAttribute("aria-pressed", choice === button ? "true" : "false");
        }
        show("reward-heading", "Mean reward per " + chartGrain.toLowerCase());
        show("loss-heading", "Mean policy loss per " + chartGrain.toLowerCase());
        redraw();
      });
    }

    function draw(id, series, format, {stacks = null, labels = [], percentScale = false, partial = -1,
      positions = [], axisTitle = ""} = {}) {
      const canvas = get(id);
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (!width || !height) return;
      const ratio = window.devicePixelRatio || 1;
      canvas.width = width * ratio;
      canvas.height = height * ratio;
      const ctx = canvas.getContext("2d");
      ctx.scale(ratio, ratio);
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillStyle = "#a5b6b3";
      const values = series.flat().filter(Number.isFinite);
      const totals = stacks?.flatMap(parts => [
        parts.reduce((sum, value) => sum + Math.max(0, value), 0),
        parts.reduce((sum, value) => sum + Math.min(0, value), 0),
      ]) ?? [];
      const extent = values.concat(totals);
      if (!values.length) {
        ctx.fillText("Waiting for data", 0, 20);
        return;
      }

      const low = percentScale ? 0 : Math.min(0, ...extent);
      const high = percentScale ? 1 : Math.max(low + 1e-9, ...extent);
      const left = 60, right = width - 8, top = 10, bottom = height - 22;
      const slot = (right - left) / labels.length;
      const x = index => left + (index + 0.5) * slot;
      const y = value => bottom - (value - low) * (bottom - top) / (high - low);
      ctx.strokeStyle = "#344144";
      ctx.textBaseline = "middle";
      for (let i = 0; i <= 4; i++) {
        const value = low + (high - low) * i / 4;
        ctx.beginPath();
        ctx.moveTo(left, y(value));
        ctx.lineTo(right, y(value));
        ctx.stroke();
        ctx.fillText(format(value), 0, y(value));
      }
      ctx.strokeStyle = "#667578";
      ctx.beginPath();
      ctx.moveTo(left, y(0));
      ctx.lineTo(right, y(0));
      ctx.stroke();
      ctx.textAlign = "center";
      const tickEvery = Math.max(1, Math.ceil(32 / slot));
      labels.forEach((label, index) => {
        if (index % tickEvery === 0) ctx.fillText(label, x(index), height - 7);
      });
      ctx.textAlign = "left";
      if (axisTitle) ctx.fillText(axisTitle, 0, height - 7);

      if (stacks) {
        const barWidth = Math.min(44, slot * 0.64);
        stacks.forEach((parts, index) => {
          let positive = 0, negative = 0;
          parts.forEach((value, part) => {
            if (!Number.isFinite(value) || value === 0) return;
            const start = value > 0 ? positive : negative;
            const end = start + value;
            if (value > 0) positive = end;
            else negative = end;
            ctx.fillStyle = rewardParts[part][2];
            ctx.fillRect(x(index) - barWidth / 2, Math.min(y(start), y(end)),
              barWidth, Math.abs(y(end) - y(start)));
          });
        });
      }

      series.forEach((points, i) => {
        ctx.strokeStyle = ctx.fillStyle = stacks ? netColor : colors[i];
        ctx.lineWidth = 2;
        let previous = null;
        points.forEach((value, index) => {
          if (value != null) {
            const px = x(positions[index] ?? index), py = y(value);
            ctx.beginPath();
            if (previous) {
              if (index === partial) ctx.setLineDash([4, 4]);
              ctx.moveTo(...previous);
              ctx.lineTo(px, py);
              ctx.stroke();
              ctx.setLineDash([]);
            }
            ctx.beginPath();
            ctx.arc(px, py, 2.5, 0, Math.PI * 2);
            if (index === partial) ctx.stroke();
            else ctx.fill();
            previous = [px, py];
          } else {
            previous = null;
          }
        });
      });
    }

    function redraw() {
      const series = field => episodes.map(episode => episode[field]);
      const labels = episodes.map(episode => episode.step);
      const significant = value => value === 0 ? "0" : value.toPrecision(2);
      if (chartGrain === "Episode") {
        const count = Math.max(plannedEpisodes, labels.at(-1) ?? 0);
        const timeline = {
          labels: Array.from({length: count}, (_, index) => index + 1),
          positions: labels.map(step => step - 1),
          partial: episodes.findIndex(episode => episode.step > checkpoint),
          axisTitle: "Episode",
        };
        draw("passes", [series("mean_net")], number, timeline);
        draw("loss", [series("mean_loss")], significant, timeline);
      } else {
        drawEpochMetrics(significant);
      }
      draw("reward", [series("mean_net")], number,
        {labels, stacks: episodes.map(episode => rewardParts.map(([field]) => episode[field]))});
      const passRate = episodes.map(episode => episode.trials ? episode.verified / episode.trials : null);
      draw("outcomes", [passRate, series("noop_rate"), series("mean_displacement")], percent,
        {labels, percentScale: true});
    }

    function drawEpochMetrics(lossFormat) {
      const latestEpoch = currentPass?.epoch ?? passes.at(-1)?.epoch ?? 0;
      const epochCount = Math.max(episodesPerPass ? plannedEpisodes / episodesPerPass : 0, latestEpoch);
      const timeline = {labels: Array.from({length: epochCount}, (_, index) => index + 1), axisTitle: "Epoch"};
      function drawEpochMetric(id, field, format) {
        const points = passes.map(pass => pass[field]);
        const positions = passes.map(pass => pass.epoch - 1);
        const partial = currentPass?.[field] == null ? -1 : points.length;
        if (partial >= 0) {
          points.push(currentPass[field]);
          positions.push(currentPass.epoch - 1);
        }
        draw(id, [points], format, {...timeline, positions, partial});
      }
      drawEpochMetric("passes", "mean_reward", number);
      drawEpochMetric("loss", "mean_loss", lossFormat);
    }

    function renderTheoremComparison(panel) {
      get("theorem-comparison").hidden = !panel.length;
      if (!panel.length) return;
      const epochCount = Math.max(plannedEpisodes / episodesPerPass,
        Math.ceil((episodes.at(-1)?.step ?? 0) / episodesPerPass), 1);
      const epochs = Array.from({length: epochCount}, (_, index) => index + 1);
      const headers = ["Theorem", ...epochs.map(epoch => "Epoch " + epoch)].map(label => {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = label;
        return th;
      });
      get("theorem-columns").replaceChildren(...headers);
      const byStep = new Map(episodes.map(episode => [episode.step, episode]));
      const rows = panel.map((theorem, index) => {
        const row = document.createElement("tr");
        const name = document.createElement("th");
        name.scope = "row";
        name.textContent = theorem;
        row.append(name);
        for (const epoch of epochs) {
          const step = (epoch - 1) * episodesPerPass + index + 1;
          const episode = byStep.get(step);
          const cell = row.insertCell();
          cell.textContent = episode?.problem === theorem && step <= checkpoint && episode.mean_net != null
            ? episode.mean_net.toFixed(3) : "—";
          const label = document.createElement("small");
          label.textContent = "Episode " + step;
          cell.append(label);
        }
        return row;
      });
      get("theorem-comparison-rows").replaceChildren(...rows);
    }

    function render(data) {
      episodes = data.episodes;
      passes = data.passes;
      currentPass = data.current_pass;
      checkpoint = data.checkpoint ?? 0;
      episodesPerPass = data.episodes_per_pass ?? 0;
      plannedEpisodes = data.planned_episodes ?? 0;
      const panel = data.theorem_panel;
      show("epoch-definition", episodesPerPass
        ? "Same " + episodesPerPass + (episodesPerPass === 1 ? " theorem" : " theorems in the same order")
        : "One pass over the theorem panel");
      renderTheoremComparison(panel);
      const lastPass = passes.at(-1);
      const passStatus = [];
      if (lastPass) {
        const change = lastPass.change;
        passStatus.push("Epoch " + lastPass.epoch + " · " + lastPass.mean_reward.toFixed(3) +
          (change == null ? "" : " (Δ " + (change >= 0 ? "+" : "") + change.toFixed(3) + ")"));
      }
      if (currentPass) {
        passStatus.push("Epoch " + currentPass.epoch + " · " + currentPass.saved + "/" + data.episodes_per_pass +
          " episodes" + (currentPass.mean_reward == null ? "" : " · provisional"));
      }
      show("pass-summary", passStatus.join(" | ") || "Waiting for episodes");
      const latest = episodes[episodes.length - 1];
      show("run", data.run);
      show("poll", "Updated " + new Date().toLocaleTimeString() +
        (data.skipped_traces ? " · " + data.skipped_traces + " unreadable traces" : ""));
      show("checkpoint", data.checkpoint == null ? "—" :
        data.checkpoint + (data.epoch == null ? "" : " · epoch " + data.epoch));
      show("theorem", latest ? "Episode " + latest.step + " · " + latest.problem : "Waiting for the first trace");
      show("statement", latest?.statement ?? "");
      show("trials", latest && episodes.reduce((count, episode) => count + episode.trials, 0));
      show("verified", latest && episodes.reduce((count, episode) => count + episode.verified, 0));
      show("families", latest?.robust_families);
      get("empty").hidden = Boolean(latest);
      get("history").hidden = !latest;
      const rows = episodes.slice(-12).reverse().map(episode => {
        const row = document.createElement("tr");
        const epoch = episodesPerPass ? Math.ceil(episode.step / episodesPerPass) : null;
        const cells = [epoch, episode.step, episode.problem, episode.batch_losses.length,
          episode.trials, episode.verified, episode.archived,
          episode.robust_families, episode.robustness_checks,
          percent(episode.mean_displacement), percent(episode.noop_rate)];
        cells.forEach(value => { row.insertCell().textContent = value ?? "—"; });
        return row;
      });
      get("rows").replaceChildren(...rows);
      redraw();
    }

    async function refresh() {
      try {
        const response = await fetch("/api/run", {cache: "no-store"});
        if (!response.ok) throw new Error("Request failed");
        render(await response.json());
      } catch {
        show("poll", "Could not refresh. Retrying…");
      } finally {
        setTimeout(refresh, 3000);
      }
    }

    window.addEventListener("resize", redraw);
    get("episode-details").addEventListener("toggle", redraw);
    redraw();
    refresh();
  </script>
</body>
</html>
"""


def serve(directory: Path, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Reject arbitrary Host headers so a remote site cannot rebind to this service.
            valid_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if self.headers.get("Host") not in valid_hosts:
                self.send_error(403)
                return

            path = urlsplit(self.path).path
            if path == "/":
                body = PAGE.encode("utf-8")
                content_type = "text/html; charset=utf-8"
            elif path == "/api/run":
                body = json.dumps(snapshot(directory)).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Telepathy RL · http://127.0.0.1:{server.server_port} · {directory}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing the episode JSON traces")
    parser.add_argument("--port", type=int, default=8765, help="Local port (default: 8765)")
    args = parser.parse_args()
    serve(args.run_dir.resolve(), args.port)


if __name__ == "__main__":
    main()
