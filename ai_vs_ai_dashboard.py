"""Side-by-side, simultaneous AI-vs-AI SUMO workspace for FlowMind AI."""
import os
import csv
import tkinter as tk
from tkinter import ttk, messagebox
import xml.etree.ElementTree as ET
import numpy as np
import torch
import traci
from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

TLS = "A0"
LANES = {"North": "top0A0_0", "South": "bottom0A0_0", "East": "right0A0_0", "West": "left0A0_0"}
CONTROLLERS = ("Fixed-time", "Rule-based", "DQN", "PPO")


def _draw_car(canvas, cx, cy, angle, color, tag="vehicle", scale=1.0):
    """Draw a small top-down car aligned to SUMO's clockwise-from-north angle."""
    import math
    length = max(9.0, min(14.0, 12.0 * max(0.75, scale)))
    width = length * 0.52
    theta = math.radians(angle)

    def point(side, forward):
        return (cx + side * math.cos(theta) + forward * math.sin(theta),
                cy + side * math.sin(theta) - forward * math.cos(theta))

    outline = [(-width*.43,-length*.50),(width*.43,-length*.50),
               (width*.50,-length*.24),(width*.50,length*.30),
               (width*.30,length*.50),(-width*.30,length*.50),
               (-width*.50,length*.30),(-width*.50,-length*.24)]
    coords = [v for side, forward in outline for v in point(side, forward)]
    canvas.create_polygon(*coords, fill=color, outline="#07111f", width=1, tags=tag)

    # Cabin and front/rear glass give the vehicle a recognizable top-down profile.
    cabin = [(-width*.34,-length*.19),(width*.34,-length*.19),
             (width*.31,length*.25),(-width*.31,length*.25)]
    coords = [v for side, forward in cabin for v in point(side, forward)]
    canvas.create_polygon(*coords, fill="#172b40", outline="#c5d5e6", width=.55, tags=tag)
    windshield = [(-width*.29,-length*.14),(width*.29,-length*.14),
                  (width*.27,-length*.01),(-width*.27,-length*.01)]
    coords = [v for side, forward in windshield for v in point(side, forward)]
    canvas.create_polygon(*coords, fill="#9bd8e8", outline="", tags=tag)
    rear_glass = [(-width*.27,length*.12),(width*.27,length*.12),
                  (width*.25,length*.22),(-width*.25,length*.22)]
    coords = [v for side, forward in rear_glass for v in point(side, forward)]
    canvas.create_polygon(*coords, fill="#6f9fb7", outline="", tags=tag)

    # Four dark tyres, rotated with the body.
    for side in (-1, 1):
        for forward in (-length*.30, length*.29):
            wheel = [point(side*(width*.49), forward-length*.10),
                     point(side*(width*.49), forward+length*.10),
                     point(side*(width*.37), forward+length*.10),
                     point(side*(width*.37), forward-length*.10)]
            canvas.create_polygon(*[v for xy in wheel for v in xy],
                                  fill="#050b13", outline="", tags=tag)


class AIvsAIWorkspace:
    def __init__(self, app):
        self.app = app
        self.root = app.root
        self.bg, self.panel, self.border = app.BG, app.PANEL, app.BORDER
        self.text, self.muted, self.teal = app.TEXT, app.MUTED, app.TEAL
        self.sessions = []
        self.running = False
        self.zoom = 1.0
        self._build()

    def _build(self):
        a = self.app
        a.clear_page()
        a.build_page_header("AI VS AI / LIVE BENCHMARK")
        body = tk.Frame(self.root, bg=self.bg)
        body.pack(fill="both", expand=True, padx=24, pady=16)
        config = tk.Frame(body, bg=self.panel, highlightthickness=1, highlightbackground=self.border, padx=14, pady=10)
        config.pack(fill="x", pady=(0, 12))
        tk.Label(config, text="CONTROLLER A", bg=self.panel, fg=self.muted, font=("Segoe UI", 8, "bold")).pack(side="left")
        self.a_var = tk.StringVar(value="DQN")
        ttk.Combobox(config, textvariable=self.a_var, values=CONTROLLERS, state="readonly", width=13).pack(side="left", padx=(8, 20))
        tk.Label(config, text="CONTROLLER B", bg=self.panel, fg=self.muted, font=("Segoe UI", 8, "bold")).pack(side="left")
        self.b_var = tk.StringVar(value="PPO")
        ttk.Combobox(config, textvariable=self.b_var, values=CONTROLLERS, state="readonly", width=13).pack(side="left", padx=(8, 20))
        tk.Label(config, text="VEHICLES", bg=self.panel, fg=self.muted, font=("Segoe UI", 8, "bold")).pack(side="left")
        self.count_var = tk.StringVar(value="200")
        tk.Entry(config, textvariable=self.count_var, width=7, bg="#0b1728", fg=self.text, insertbackground=self.text, relief="flat", font=("Segoe UI", 10)).pack(side="left", padx=(8, 18), ipady=5)
        tk.Label(config, text="SEED", bg=self.panel, fg=self.muted, font=("Segoe UI", 8, "bold")).pack(side="left")
        self.seed_var = tk.StringVar(value="1")
        tk.Entry(config, textvariable=self.seed_var, width=5, bg="#0b1728", fg=self.text, insertbackground=self.text, relief="flat", font=("Segoe UI", 10)).pack(side="left", padx=(8, 18), ipady=5)
        self.start_btn = a._button(config, "▶  START MATCH", self.start, accent=True, compact=True); self.start_btn.pack(side="left", padx=4)
        self.stop_btn = a._button(config, "■  STOP", self.stop, compact=True); self.stop_btn.pack(side="left", padx=4); self.stop_btn.config(state="disabled")
        self.status = tk.Label(config, text="● READY", bg=self.panel, fg=self.teal, font=("Segoe UI", 8, "bold")); self.status.pack(side="right", padx=8)

        zoom_bar = tk.Frame(body, bg=self.bg)
        zoom_bar.pack(fill="x", pady=(0, 9))
        tk.Label(zoom_bar, text="INTERSECTION VIEW", bg=self.bg, fg=self.muted,
                 font=("Segoe UI", 8, "bold")).pack(side="left")
        zoom_tools = tk.Frame(zoom_bar, bg=self.bg)
        zoom_tools.pack(side="right")
        a._button(zoom_tools, "−", lambda: self.change_zoom(1 / 1.2), compact=True).pack(side="left", padx=2)
        self.zoom_label = tk.Label(zoom_tools, text="100%", bg=self.bg, fg=self.text,
                                   font=("Segoe UI", 8, "bold"), width=6)
        self.zoom_label.pack(side="left", padx=4)
        a._button(zoom_tools, "+", lambda: self.change_zoom(1.2), compact=True).pack(side="left", padx=2)
        a._button(zoom_tools, "RESET", self.reset_zoom, compact=True).pack(side="left", padx=(5, 2))

        panels = tk.Frame(body, bg=self.bg); panels.pack(fill="both", expand=True)
        self.views = []
        for idx, side in enumerate(("A", "B")):
            card = tk.Frame(panels, bg=self.panel, highlightthickness=1, highlightbackground=self.border)
            card.pack(side="left", fill="both", expand=True, padx=(0, 7) if idx == 0 else (7, 0))
            head = tk.Frame(card, bg=self.panel); head.pack(fill="x", padx=12, pady=(10, 5))
            name = self.a_var.get() if idx == 0 else self.b_var.get()
            title = tk.Label(head, text=f"CONTROLLER {side}  ·  {name}", bg=self.panel, fg=self.text, font=("Segoe UI", 10, "bold")); title.pack(side="left")
            signal = tk.Label(head, text="SIGNAL: —", bg=self.panel, fg=self.teal, font=("Segoe UI", 8, "bold")); signal.pack(side="right")
            canvas = tk.Canvas(card, bg="#0c1728", highlightthickness=0, height=390)
            canvas.pack(fill="both", expand=True, padx=10, pady=8)
            canvas.bind("<Configure>", lambda e, i=idx: self._redraw_view(i))
            canvas.bind("<MouseWheel>", self.on_mousewheel_zoom)
            canvas.bind("<Button-4>", lambda e: self.change_zoom(1.2))
            canvas.bind("<Button-5>", lambda e: self.change_zoom(1 / 1.2))
            tiles = tk.Frame(card, bg=self.panel); tiles.pack(fill="x", padx=9, pady=(0, 10))
            labels = {}
            for key, caption in (("time", "TIME"), ("vehicles", "ON ROAD"), ("queue", "QUEUE"), ("wait", "AVG WAIT")):
                tile = tk.Frame(tiles, bg="#132238", padx=8, pady=7); tile.pack(side="left", fill="x", expand=True, padx=2)
                tk.Label(tile, text=caption, bg="#132238", fg=self.muted, font=("Segoe UI", 7, "bold")).pack(anchor="w")
                value = tk.Label(tile, text="—", bg="#132238", fg=self.text, font=("Segoe UI", 14, "bold")); value.pack(anchor="w")
                labels[key] = value
            self.views.append({"canvas":canvas,"title":title,"signal":signal,"metrics":labels})
        footer = tk.Frame(body, bg=self.panel, highlightthickness=1, highlightbackground=self.border, padx=14, pady=10); footer.pack(fill="x", pady=(12, 0))
        self.result = tk.Label(footer, text="Configure both controllers and start the benchmark. Both sides receive identical traffic demand.", bg=self.panel, fg=self.muted, anchor="w", justify="left", font=("Segoe UI", 9)); self.result.pack(fill="x")

    def _route_file(self, count):
        path = os.path.join(RESULTS_DIR, "ai_vs_ai_dashboard_demand.rou.xml")
        root = ET.Element("routes")
        ET.SubElement(root, "vType", {"id":"car", "vClass":"passenger", "accel":"2.6", "decel":"4.5", "maxSpeed":"13.89", "length":"5", "minGap":"2.5"})
        routes = [("northSouth", "top0A0 A0bottom0"), ("southNorth", "bottom0A0 A0top0"), ("eastWest", "right0A0 A0left0"), ("westEast", "left0A0 A0right0")]
        for rid, edges in routes: ET.SubElement(root, "route", {"id":rid,"edges":edges})
        # Interleave directions so the requested demand is balanced throughout the run.
        for n in range(count):
            rid = routes[n % 4][0]
            depart = n * (600.0 / max(count, 1))
            ET.SubElement(root, "vehicle", {"id":f"car{n}","type":"car","route":rid,"depart":f"{depart:.2f}"})
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
        return path

    def _load_agent(self, name):
        if name == "DQN":
            model = DQNAgent(state_size=6, action_size=2)
            model.policy_network.load_state_dict(torch.load(os.path.join(RESULTS_DIR,"dqn_model.pth"), map_location=model.device))
            model.policy_network.eval(); model.epsilon = 0.0
            return model
        if name == "PPO":
            model = PPOAgent(state_size=6, action_size=2)
            model.actor.load_state_dict(torch.load(os.path.join(RESULTS_DIR,"ppo_actor.pth"), map_location=model.device))
            model.actor.eval()
            return model
        return None

    def start(self):
        if self.running: return
        first, second = self.a_var.get(), self.b_var.get()
        if first == second:
            messagebox.showwarning("Choose two controllers", "Select two different controllers for the comparison."); return
        try:
            count, seed = int(self.count_var.get()), int(self.seed_var.get())
            if count < 1 or count > 5000: raise ValueError("Vehicle count must be between 1 and 5000.")
            if seed < 0: raise ValueError("Seed must be zero or greater.")
            os.makedirs(RESULTS_DIR, exist_ok=True)
            route = self._route_file(count)
            self.sessions = []
            for i, name in enumerate((first, second)):
                agent = self._load_agent(name)
                label = f"flowmind_ai_vs_ai_{i}"
                trip = os.path.join(RESULTS_DIR, f"ai_vs_ai_dashboard_{i}_tripinfo.xml")
                command = ["sumo", "-n", "simulation/intersection.net.xml", "-r", route, "--seed", str(seed), "--step-length", "1", "--no-step-log", "true", "--tripinfo-output", trip]
                traci.start(command, label=label)
                conn = traci.getConnection(label)
                conn.trafficlight.setPhase(TLS, 0)
                self.sessions.append({"name":name,"conn":conn,"agent":agent,"trip":trip,"direction":0,"green_start":0.0,"yellow_left":0,"next_direction":None,"queue_sum":0,"steps":0,"arrived":0,"done":False,"time":0})
            self.running = True
            self.start_btn.config(state="disabled"); self.stop_btn.config(state="normal")
            self.status.config(text="● RUNNING", fg="#22c55e")
            self.result.config(text=f"Running {first} vs {second} · {count:,} vehicles · seed {seed}. Both simulations started with identical routes and timing.", fg=self.text)
            for i, s in enumerate(self.sessions): self.views[i]["title"].config(text=f"CONTROLLER {'A' if i==0 else 'B'}  ·  {s['name']}")
            for i in range(2): self._draw_roads(i)
            self._tick()
        except Exception as exc:
            self.stop()
            messagebox.showerror("Could not start AI vs AI", str(exc))

    def _queues(self, conn):
        return {k: conn.lane.getLastStepHaltingNumber(v) for k,v in LANES.items()}

    def _switch(self, s):
        c=s["conn"]; phase=1 if s["direction"]==0 else 3
        c.trafficlight.setPhase(TLS, phase); c.trafficlight.setPhaseDuration(TLS, 3)
        s["yellow_left"]=3; s["next_direction"]=1-s["direction"]

    def _control(self, s):
        c=s["conn"]; name=s["name"]
        if s["yellow_left"]: return
        now=c.simulation.getTime(); elapsed=now-s["green_start"]
        if name=="Fixed-time": return
        q=self._queues(c); ns=q["North"]+q["South"]; ew=q["East"]+q["West"]
        if name=="Rule-based":
            switch=elapsed>=42 or (elapsed>=10 and ((s["direction"]==0 and ew>ns+2) or (s["direction"]==1 and ns>ew+2)))
        else:
            state=np.array([q["North"]/(q["North"]+50),q["South"]/(q["South"]+50),q["East"]/(q["East"]+50),q["West"]/(q["West"]+50),s["direction"],min(elapsed/42,1.0)],dtype=np.float32)
            if name=="DQN": action=int(s["agent"].choose_action(state))
            else:
                if elapsed<10: action=0
                elif elapsed>=42: action=1
                else:
                    tensor=torch.as_tensor(state,dtype=torch.float32,device=s["agent"].device)
                    with torch.no_grad(): action=int(torch.argmax(s["agent"].actor(tensor)).item())
            switch=(action==1)
            if elapsed<10: switch=False
            if elapsed>=42: switch=True
        if switch: self._switch(s)

    def _tick(self):
        if not self.running: return
        try:
            all_done=True
            for i,s in enumerate(self.sessions):
                if s["done"]: continue
                c=s["conn"]
                if c.simulation.getMinExpectedNumber()<=0:
                    s["done"]=True; continue
                all_done=False
                self._control(s)
                c.simulationStep(); s["time"]+=1
                q=self._queues(c); s["queue_sum"]+=sum(q.values()); s["steps"]+=1
                s["arrived"]+=c.simulation.getArrivedNumber()
                if s["yellow_left"]:
                    s["yellow_left"]-=1
                    if s["yellow_left"]==0:
                        s["direction"]=s["next_direction"]
                        c.trafficlight.setPhase(TLS,0 if s["direction"]==0 else 2)
                        s["green_start"]=c.simulation.getTime(); s["next_direction"]=None
                self._render(i,s)
            if all(s["done"] or s["conn"].simulation.getMinExpectedNumber()<=0 for s in self.sessions):
                for s in self.sessions: s["done"]=True
                self._finish(); return
        except Exception as exc:
            self.stop(); messagebox.showerror("AI vs AI simulation error", str(exc)); return
        self.root.after(45,self._tick)

    def change_zoom(self, factor):
        self.zoom = min(2.8, max(0.55, self.zoom * factor))
        self.zoom_label.config(text=f"{self.zoom * 100:.0f}%")
        for i in range(len(self.views)):
            self._redraw_view(i)

    def reset_zoom(self):
        self.zoom = 1.0
        self.zoom_label.config(text="100%")
        for i in range(len(self.views)):
            self._redraw_view(i)

    def on_mousewheel_zoom(self, event):
        self.change_zoom(1.12 if event.delta > 0 else 1 / 1.12)
        return "break"

    def _redraw_view(self, i):
        if not self.views:
            return
        self._draw_roads(i)
        if self.running and i < len(self.sessions) and not self.sessions[i].get("done"):
            self._render(i, self.sessions[i])

    def _draw_roads(self,i):
        if not self.views: return
        c=self.views[i]["canvas"]; c.delete("road")
        w=max(c.winfo_width(),400); h=max(c.winfo_height(),300)
        scale=min((w-24)/600,(h-24)/600)*self.zoom
        left=(w-600*scale)/2; top=(h-600*scale)/2
        x1=left+292.8*scale; x2=left+307.2*scale; y1=top+292.8*scale; y2=top+307.2*scale
        c.create_rectangle(x1,top,x2,top+600*scale,fill="#34445b",outline="",tags="road")
        c.create_rectangle(left,y1,left+600*scale,y2,fill="#34445b",outline="",tags="road")
        c.create_rectangle(x1,y1,x2,y2,fill="#26364d",outline="#718096",tags="road")
        c.create_line(left+300*scale,top,left+300*scale,top+600*scale,fill="#d3d9e2",dash=(4,4),tags="road")
        c.create_line(left,top+300*scale,left+600*scale,top+300*scale,fill="#d3d9e2",dash=(4,4),tags="road")
        c.create_text(left+300*scale,top+9,text="NORTH",fill="#b8c7dc",font=("Segoe UI",7,"bold"),tags="road")
        c.create_text(left+300*scale,top+600*scale-9,text="SOUTH",fill="#b8c7dc",font=("Segoe UI",7,"bold"),tags="road")
        c.create_text(left+9,top+300*scale-9,text="WEST",anchor="w",fill="#b8c7dc",font=("Segoe UI",7,"bold"),tags="road")
        c.create_text(left+600*scale-9,top+300*scale-9,text="EAST",anchor="e",fill="#b8c7dc",font=("Segoe UI",7,"bold"),tags="road")

    def _render(self,i,s):
        c=s["conn"]; view=self.views[i]; canvas=view["canvas"]
        canvas.delete("vehicle")
        w=max(canvas.winfo_width(),400); h=max(canvas.winfo_height(),300)
        scale=min((w-24)/600,(h-24)/600)*self.zoom; left=(w-600*scale)/2; top=(h-600*scale)/2
        for vid in c.vehicle.getIDList():
            try:
                x,y=c.vehicle.getPosition(vid); px=left+x*scale; py=top+(600-y)*scale
                angle=c.vehicle.getAngle(vid); color="#38bdf8" if 40<=angle<140 else "#fbbf24"
                _draw_car(canvas, px, py, angle, color, scale=scale)
            except Exception: pass
        phase=c.trafficlight.getPhase(TLS)
        sig="N–S GREEN" if phase==0 else "E–W GREEN" if phase==2 else "YELLOW"
        view["signal"].config(text=f"SIGNAL: {sig}")
        cx=left+300*scale; cy=top+300*scale; radius=4.5
        ns_on = phase == 0
        ew_on = phase == 2
        canvas.delete("signal")
        for ox, oy, active in ((-11,-11,ns_on),(11,-11,ew_on)):
            canvas.create_oval(cx+ox-radius,cy+oy-radius,cx+ox+radius,cy+oy+radius,
                               fill="#22c55e" if active else ("#eab308" if phase in (1,3) else "#ef4444"),
                               outline="#dbeafe",width=1,tags="signal")
        q=self._queues(c); ids=c.vehicle.getIDList()
        waits=[c.vehicle.getWaitingTime(v) for v in ids]
        m=view["metrics"]
        m["time"].config(text=f"{c.simulation.getTime():.0f}s")
        m["vehicles"].config(text=str(len(ids)))
        m["queue"].config(text=str(sum(q.values())))
        m["wait"].config(text=f"{sum(waits)/len(waits):.1f}s" if waits else "0.0s")

    def _finish(self):
        self.running=False
        for s in self.sessions:
            try: s["conn"].close()
            except Exception: pass
        rows=[]
        for s in self.sessions:
            waiting=[]
            try:
                root=ET.parse(s["trip"]).getroot()
                waiting=[float(v.get("waitingTime",0)) for v in root.findall("tripinfo")]
            except Exception: pass
            rows.append({"Controller":s["name"],"Average Waiting Time":round(sum(waiting)/len(waiting),4) if waiting else 0.0,"Average Queue Length":round(s["queue_sum"]/s["steps"],4) if s["steps"] else 0.0,"Vehicles Arrived":len(waiting),"Simulation Seconds":s["time"]})
        out=os.path.join(RESULTS_DIR,"ai_vs_ai_dashboard_runs.csv")
        # Preserve previous matches: append the two controller records for this run.
        os.makedirs(RESULTS_DIR, exist_ok=True)
        write_header = not os.path.exists(out) or os.path.getsize(out) == 0
        with open(out,"a",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
        a,b=rows
        if a["Average Waiting Time"]<b["Average Waiting Time"]: winner=a["Controller"]
        elif b["Average Waiting Time"]<a["Average Waiting Time"]: winner=b["Controller"]
        else: winner="Tie"
        improvement=0 if winner=="Tie" or max(a["Average Waiting Time"],b["Average Waiting Time"])==0 else abs(a["Average Waiting Time"]-b["Average Waiting Time"])/max(a["Average Waiting Time"],b["Average Waiting Time"])*100
        self.start_btn.config(state="normal"); self.stop_btn.config(state="disabled"); self.status.config(text="● COMPLETED",fg="#22c55e")
        self.result.config(text=(f"MATCH COMPLETE  ·  WINNER: {winner}\n"
            f"{a['Controller']}: wait {a['Average Waiting Time']:.2f}s  |  queue {a['Average Queue Length']:.2f}  |  arrived {a['Vehicles Arrived']}     "
            f"{b['Controller']}: wait {b['Average Waiting Time']:.2f}s  |  queue {b['Average Queue Length']:.2f}  |  arrived {b['Vehicles Arrived']}\n"
            f"Waiting-time advantage: {improvement:.1f}%  ·  Saved to results/ai_vs_ai_dashboard_runs.csv"),fg=self.text)

    def stop(self):
        self.running=False
        for s in self.sessions:
            try: s["conn"].close()
            except Exception: pass
        self.sessions=[]
        if hasattr(self,"start_btn"):
            try: self.start_btn.config(state="normal"); self.stop_btn.config(state="disabled"); self.status.config(text="● STOPPED",fg=self.muted)
            except tk.TclError: pass
