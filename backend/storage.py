"""Experiment storage: SQLite metadata + per-run telemetry arrays (NumPy .npz) on disk.
The SQL layer is plain DB-API so it can be moved to PostgreSQL later."""
import json, os, sqlite3, time, uuid, csv, io
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, created REAL, scenario TEXT, n_agents INTEGER, config TEXT,
  status TEXT, sim_duration REAL, n_frames INTEGER);
CREATE TABLE IF NOT EXISTS events (
  run_id TEXT, t REAL, agent INTEGER, type TEXT, other INTEGER, x REAL, y REAL, z REAL);
"""


class Storage:
    def __init__(self, root):
        self.root = root
        os.makedirs(os.path.join(root, "runs"), exist_ok=True)
        self.db_path = os.path.join(root, "aquamarl.db")
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def start_run(self, scenario, n_agents, config):
        rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        with self._conn() as c:
            c.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
                      (rid, time.time(), scenario, n_agents, json.dumps(config, default=str), "running", 0.0, 0))
        return rid

    def finish_run(self, rid, frames, events, status="stopped"):
        if not frames:
            arrays = {}
        else:
            arrays = {k: np.array([f[k] for f in frames]) for k in frames[0]}
        np.savez_compressed(os.path.join(self.root, "runs", rid + ".npz"), **arrays)
        with self._conn() as c:
            c.execute("UPDATE runs SET status=?, sim_duration=?, n_frames=? WHERE id=?",
                      (status, float(frames[-1]["t"]) if frames else 0.0, len(frames), rid))
            c.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?,?)",
                          [(rid, e["t"], e["agent"], e["type"], e["other"], *e["position"]) for e in events])

    def list_runs(self):
        with self._conn() as c:
            rows = c.execute("SELECT id, created, scenario, n_agents, status, sim_duration, n_frames FROM runs ORDER BY created DESC").fetchall()
        return [dict(zip(["id", "created", "scenario", "n_agents", "status", "sim_duration", "n_frames"], r)) for r in rows]

    def get_run(self, rid):
        with self._conn() as c:
            r = c.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
            ev = c.execute("SELECT t, agent, type, other, x, y, z FROM events WHERE run_id=? ORDER BY t", (rid,)).fetchall()
        if not r:
            return None
        keys = ["id", "created", "scenario", "n_agents", "config", "status", "sim_duration", "n_frames"]
        d = dict(zip(keys, r)); d["config"] = json.loads(d["config"])
        d["events"] = [dict(zip(["t", "agent", "type", "other", "x", "y", "z"], e)) for e in ev]
        return d

    def npz_path(self, rid):
        return os.path.join(self.root, "runs", rid + ".npz")

    def export(self, rid, fmt):
        data = np.load(self.npz_path(rid))
        if fmt == "npz":
            return open(self.npz_path(rid), "rb").read(), "application/octet-stream"
        t = data["t"]; pos = data["position"]; eul = data["euler"]; vel = data["nu"]; u = data["thrusters"]
        rows = []
        for k in range(len(t)):
            for i in range(pos.shape[1]):
                rows.append({"t": float(t[k]), "agent": i, "x": pos[k, i, 0], "y": pos[k, i, 1], "z": pos[k, i, 2],
                             "roll": eul[k, i, 0], "pitch": eul[k, i, 1], "yaw": eul[k, i, 2],
                             **{n: vel[k, i, j] for j, n in enumerate(["u", "v", "w", "p", "q", "r"])},
                             **{f"thr{j}": u[k, i, j] for j in range(5)}})
        if fmt == "json":
            return json.dumps({"run": self.get_run(rid), "telemetry": rows}, default=float).encode(), "application/json"
        buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=list(rows[0]) if rows else ["t"]); w.writeheader(); w.writerows(rows)
        return buf.getvalue().encode(), "text/csv"
