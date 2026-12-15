"""Interactive Human-vs-AI SUMO workspace for FlowMind AI."""
import os
import csv
import tkinter as tk
from tkinter import messagebox, ttk
import xml.etree.ElementTree as ET
import traci

from ai_vs_ai_dashboard import AIvsAIWorkspace, RESULTS_DIR, TLS


class HumanVsAIWorkspace(AIvsAIWorkspace):
    """Two simultaneous intersections; the human clicks signal heads on side A."""

    def _build(self):
        # Slower real-time pacing gives the human a practical window to react.
        self.tick_interval_ms = 100
        a = self.app
        a.clear_page()
        a.build_page_header("HUMAN VS AI / SIGNAL CHALLENGE")
        body = tk.Frame(self.root, bg=self.bg)
        body.pack(fill="both", expand=True, padx=24, pady=16)

        config = tk.Frame(body, bg=self.panel, highlightthickness=1,
                          highlightbackground=self.border, padx=14, pady=10)
        config.pack(fill="x", pady=(0, 12))
        tk.Label(config, text="HUMAN CONTROLLER", bg=self.panel, fg=self.muted,
                 font=("Segoe UI", 8, "bold")).pack(side="left")
        tk.Label(config, text="OPPONENT", bg=self.panel, fg=self.muted,
                 font=("Segoe UI", 8, "bold")).pack(side="left", padx=(18, 0))
        self.opponent_var = tk.StringVar(value="PPO")
        self.opponent_combo = ttk.Combobox(config, textvariable=self.opponent_var,
            values=("Fixed-time", "Rule-based", "DQN", "PPO"), state="readonly", width=12)
        self.opponent_combo.pack(side="left", padx=(8, 16))
        self.opponent_combo.bind("<<ComboboxSelected>>", self._update_opponent_title)
        tk.Label(config, text="VEHICLES", bg=self.panel, fg=self.muted,
                 font=("Segoe UI", 8, "bold")).pack(side="left")
        self.count_var = tk.StringVar(value="40")
        tk.Entry(config, textvariable=self.count_var, width=7, bg="#0b1728", fg=self.text,
                 insertbackground=self.text, relief="flat", font=("Segoe UI", 10)).pack(side="left", padx=(8, 18), ipady=5)
        tk.Label(config, text="SEED", bg=self.panel, fg=self.muted,
                 font=("Segoe UI", 8, "bold")).pack(side="left")
        self.seed_var = tk.StringVar(value="1")
        tk.Entry(config, textvariable=self.seed_var, width=5, bg="#0b1728", fg=self.text,
                 insertbackground=self.text, relief="flat", font=("Segoe UI", 10)).pack(side="left", padx=(8, 18), ipady=5)
        tk.Label(config, text="ZOOM", bg=self.panel, fg=self.muted,
                 font=("Segoe UI", 8, "bold")).pack(side="left", padx=(0, 5))
        a._button(config, "−", lambda: self.change_zoom(0.8), compact=True).pack(side="left", padx=2)
        self.zoom_label = tk.Label(config, text="100%", bg=self.panel, fg=self.text,
                                   font=("Segoe UI", 8, "bold"), width=5)
        self.zoom_label.pack(side="left", padx=2)
        a._button(config, "+", lambda: self.change_zoom(1.25), compact=True).pack(side="left", padx=2)
        a._button(config, "RESET", self.reset_zoom, compact=True).pack(side="left", padx=(3, 8))
        self.start_btn = a._button(config, "▶  START CHALLENGE", self.start, accent=True, compact=True)
        self.start_btn.pack(side="left", padx=4)
        self.stop_btn = a._button(config, "■  STOP", self.stop, compact=True)
        self.stop_btn.pack(side="left", padx=4)
        self.stop_btn.config(state="disabled")
        self.status = tk.Label(config, text="● READY", bg=self.panel, fg=self.teal,
                               font=("Segoe UI", 8, "bold"))
        self.status.pack(side="right", padx=8)

        panels = tk.Frame(body, bg=self.bg)
        panels.pack(fill="both", expand=True)
        self.views = []
        for idx, heading in enumerate(("HUMAN CONTROL", "PPO AGENT")):
            card = tk.Frame(panels, bg=self.panel, highlightthickness=1,
                            highlightbackground=self.border)
            card.pack(side="left", fill="both", expand=True,
                      padx=(0, 7) if idx == 0 else (7, 0))
            head = tk.Frame(card, bg=self.panel)
            head.pack(fill="x", padx=12, pady=(10, 5))
            title = tk.Label(head, text=heading, bg=self.panel, fg=self.text,
                             font=("Segoe UI", 10, "bold"))
            title.pack(side="left")
            signal = tk.Label(head, text="SIGNAL: —", bg=self.panel, fg=self.teal,
                              font=("Segoe UI", 8, "bold"))
            signal.pack(side="right")
            canvas = tk.Canvas(card, bg="#0c1728", highlightthickness=0, height=390,
                               cursor="hand2" if idx == 0 else "arrow")
            canvas.pack(fill="both", expand=True, padx=10, pady=8)
            canvas.bind("<Configure>", lambda e, i=idx: self._draw_roads(i))
            canvas.bind("<MouseWheel>", self.on_mousewheel_zoom)
            canvas.bind("<Button-4>", lambda e: self.change_zoom(1.15))
            canvas.bind("<Button-5>", lambda e: self.change_zoom(1 / 1.15))
            if idx == 0:
                canvas.tag_bind("human_signal_ns", "<Button-1>", lambda e: self._human_request(0))
                canvas.tag_bind("human_signal_ew", "<Button-1>", lambda e: self._human_request(1))
                canvas.tag_bind("human_signal_ns", "<Enter>", lambda e: canvas.config(cursor="hand2"))
                canvas.tag_bind("human_signal_ew", "<Enter>", lambda e: canvas.config(cursor="hand2"))
            tiles = tk.Frame(card, bg=self.panel)
            tiles.pack(fill="x", padx=9, pady=(0, 10))
            labels = {}
            for key, caption in (("time", "TIME"), ("vehicles", "ON ROAD"),
                                 ("queue", "QUEUE"), ("wait", "AVG WAIT")):
                tile = tk.Frame(tiles, bg="#132238", padx=8, pady=7)
                tile.pack(side="left", fill="x", expand=True, padx=2)
                tk.Label(tile, text=caption, bg="#132238", fg=self.muted,
                         font=("Segoe UI", 7, "bold")).pack(anchor="w")
                value = tk.Label(tile, text="—", bg="#132238", fg=self.text,
                                 font=("Segoe UI", 14, "bold"))
                value.pack(anchor="w")
                labels[key] = value
            self.views.append({"canvas": canvas, "title": title,
                                "signal": signal, "metrics": labels})

        footer = tk.Frame(body, bg=self.panel, highlightthickness=1,
                          highlightbackground=self.border, padx=14, pady=10)
        footer.pack(fill="x", pady=(12, 0))
        self.result = tk.Label(
            footer,
            text="Ready · Choose an AI opponent and start the challenge.",
            bg=self.panel, fg=self.muted, anchor="w", justify="left",
            font=("Segoe UI", 9), wraplength=1100)
        self.result.pack(fill="x")

    def _update_opponent_title(self, _event=None):
        if len(getattr(self, "views", [])) > 1:
            self.views[1]["title"].config(text=f"{self.opponent_var.get().upper()} AGENT")

    def change_zoom(self, factor):
        self.zoom = min(3.5, max(0.5, self.zoom * factor))
        if hasattr(self, "zoom_label"):
            self.zoom_label.config(text=f"{self.zoom * 100:.0f}%")
        for i in range(len(getattr(self, "views", []))):
            self._draw_roads(i)
            if self.running and i < len(self.sessions):
                self._render(i, self.sessions[i])

    def reset_zoom(self):
        self.zoom = 1.0
        if hasattr(self, "zoom_label"):
            self.zoom_label.config(text="100%")
        for i in range(len(getattr(self, "views", []))):
            self._draw_roads(i)
            if self.running and i < len(self.sessions):
                self._render(i, self.sessions[i])

    def on_mousewheel_zoom(self, event):
        self.change_zoom(1.15 if event.delta > 0 else 1 / 1.15)

    def _route_file(self, count):
        path = os.path.join(RESULTS_DIR, "human_vs_ai_dashboard_demand.rou.xml")
        root = ET.Element("routes")
        ET.SubElement(root, "vType", {"id": "car", "vClass": "passenger", "accel": "2.6",
            "decel": "4.5", "maxSpeed": "13.89", "length": "5", "minGap": "2.5"})
        routes = [("northSouth", "top0A0 A0bottom0"), ("southNorth", "bottom0A0 A0top0"),
                  ("eastWest", "right0A0 A0left0"), ("westEast", "left0A0 A0right0")]
        for rid, edges in routes:
            ET.SubElement(root, "route", {"id": rid, "edges": edges})
        for n in range(count):
            rid = routes[n % 4][0]
            depart = n * (600.0 / max(count, 1))
            ET.SubElement(root, "vehicle", {"id": f"car{n}", "type": "car",
                "route": rid, "depart": f"{depart:.2f}"})
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
        return path

    def start(self):
        if self.running:
            return
        try:
            count, seed = int(self.count_var.get()), int(self.seed_var.get())
            if count < 1 or count > 5000:
                raise ValueError("Vehicle count must be between 1 and 5000.")
            if seed < 0:
                raise ValueError("Seed must be zero or greater.")
            os.makedirs(RESULTS_DIR, exist_ok=True)
            route = self._route_file(count)
            self.sessions = []
            opponent = self.opponent_var.get()
            for i, name in enumerate(("Human", opponent)):
                agent = self._load_agent(name)
                label = f"flowmind_human_vs_ai_{i}"
                trip = os.path.join(RESULTS_DIR, f"human_vs_ai_dashboard_{i}_tripinfo.xml")
                command = ["sumo", "-n", "simulation/intersection.net.xml", "-r", route,
                           "--seed", str(seed), "--step-length", "1", "--no-step-log", "true",
                           "--tripinfo-output", trip]
                traci.start(command, label=label)
                conn = traci.getConnection(label)
                conn.trafficlight.setPhase(TLS, 0)
                self.sessions.append({"name": name, "conn": conn, "agent": agent, "trip": trip,
                    "direction": 0, "green_start": 0.0, "yellow_left": 0, "next_direction": None,
                    "queue_sum": 0, "steps": 0, "arrived": 0, "done": False, "time": 0})
            self.running = True
            self.start_btn.config(state="disabled")
            self.opponent_combo.config(state="disabled")
            self.stop_btn.config(state="normal")
            self.status.config(text="● RUNNING", fg="#22c55e")
            self.result.config(text=f"Human vs {opponent} · {count:,} vehicles · seed {seed} · identical demand on both sides.", fg=self.text)
            self.views[1]["title"].config(text=f"{opponent.upper()} AGENT")
            for i in range(2):
                self._draw_roads(i)
            self._tick()
        except Exception as exc:
            self.stop()
            messagebox.showerror("Could not start Human vs AI", str(exc))

    def _human_request(self, direction):
        if not self.running or not self.sessions:
            return
        s = self.sessions[0]
        if s["done"] or s["yellow_left"]:
            return
        if direction == s["direction"]:
            return
        elapsed = s["conn"].simulation.getTime() - s["green_start"]
        if elapsed < 10:
            return
        self._switch(s)
        self.result.config(text="Signal change requested.", fg=self.teal)

    def _control(self, s):
        if s["name"] == "Human":
            if s["yellow_left"]:
                return
            elapsed = s["conn"].simulation.getTime() - s["green_start"]
            if elapsed >= 42:
                self._switch(s)
            return
        super()._control(s)

    def _render(self, i, s):
        super()._render(i, s)
        if i != 0:
            return
        canvas = self.views[0]["canvas"]
        canvas.delete("human_signal")
        canvas.delete("signal")
        w = max(canvas.winfo_width(), 400)
        h = max(canvas.winfo_height(), 300)
        scale = min((w - 24) / 600, (h - 24) / 600) * self.zoom
        left = (w - 600 * scale) / 2
        top = (h - 600 * scale) / 2
        cx, cy = left + 300 * scale, top + 300 * scale
        phase = s["conn"].trafficlight.getPhase(TLS)
        elapsed = s["conn"].simulation.getTime() - s["green_start"]
        # Compact, road-scale signal heads. The whole housing is clickable.
        heads = (("ns", 0, cx - 18 * scale, cy - 22 * scale),
                 ("ew", 1, cx + 18 * scale, cy - 22 * scale))
        housing_w = max(4.5, 8.5 * scale)
        housing_h = max(9.0, 17.0 * scale)
        lamp_r = max(1.2, 2.0 * scale)
        for key, direction, x, y in heads:
            active = (phase == 0 and direction == 0) or (phase == 2 and direction == 1)
            yellow = (phase == 1 and direction == 0) or (phase == 3 and direction == 1)
            colors = ["#ef4444", "#eab308", "#22c55e"]
            lit = 2 if active else (1 if yellow else 0)
            tag = f"human_signal_{key}"
            # A generous invisible hit area keeps the tiny, realistic lamp easy to click.
            canvas.create_rectangle(x - 10 * scale, y - 15 * scale,
                x + 10 * scale, y + 15 * scale, fill="#0c1728", outline="",
                tags=("human_signal", tag))
            canvas.create_rectangle(x - housing_w/2, y - housing_h/2,
                x + housing_w/2, y + housing_h/2, fill="#17283e",
                outline="#8ba2bd", width=0.8, tags=("human_signal", tag))
            spacing = housing_h / 3.0
            for lamp_index, color in enumerate(colors):
                lamp_y = y - housing_h/2 + spacing * (lamp_index + 0.5)
                canvas.create_oval(x-lamp_r, lamp_y-lamp_r, x+lamp_r, lamp_y+lamp_r,
                    fill=color if lamp_index == lit else "#34445b",
                    outline="", tags=("human_signal", tag))

    def _finish(self):
        self.running = False
        for s in self.sessions:
            try:
                s["conn"].close()
            except Exception:
                pass
        rows = []
        for s in self.sessions:
            waiting = []
            try:
                root = ET.parse(s["trip"]).getroot()
                waiting = [float(v.get("waitingTime", 0)) for v in root.findall("tripinfo")]
            except Exception:
                pass
            rows.append({"Controller": s["name"],
                "Average Waiting Time": round(sum(waiting) / len(waiting), 4) if waiting else 0.0,
                "Average Queue Length": round(s["queue_sum"] / s["steps"], 4) if s["steps"] else 0.0,
                "Vehicles Arrived": len(waiting), "Simulation Seconds": s["time"]})
        if rows:
            out = os.path.join(RESULTS_DIR, "human_vs_ai_dashboard_runs.csv")
            write_header = not os.path.exists(out)
            with open(out, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                if write_header:
                    writer.writeheader()
                writer.writerows(rows)
        self.start_btn.config(state="normal")
        self.opponent_combo.config(state="readonly")
        self.stop_btn.config(state="disabled")
        self.status.config(text="● COMPLETED", fg="#22c55e")
        if len(rows) == 2:
            human, ai = rows
            if human["Average Waiting Time"] < ai["Average Waiting Time"]:
                winner = "HUMAN"
            elif ai["Average Waiting Time"] < human["Average Waiting Time"]:
                winner = ai["Controller"]
            else:
                winner = "TIE"
            self.result.config(text=(f"CHALLENGE COMPLETE  ·  WINNER: {winner}\n"
                f"Human: wait {human['Average Waiting Time']:.2f}s  |  queue {human['Average Queue Length']:.2f}  |  arrived {human['Vehicles Arrived']}     "
                f"{ai['Controller']}: wait {ai['Average Waiting Time']:.2f}s  |  queue {ai['Average Queue Length']:.2f}  |  arrived {ai['Vehicles Arrived']}\n"
                "Saved to results/human_vs_ai_dashboard_runs.csv"), fg=self.text)

    def stop(self):
        self.running = False
        for s in getattr(self, "sessions", []):
            try:
                s["conn"].close()
            except Exception:
                pass
        self.sessions = []
        if hasattr(self, "start_btn"):
            try:
                self.start_btn.config(state="normal")
                self.opponent_combo.config(state="readonly")
                self.stop_btn.config(state="disabled")
                self.status.config(text="● STOPPED", fg=self.muted)
            except tk.TclError:
                pass
