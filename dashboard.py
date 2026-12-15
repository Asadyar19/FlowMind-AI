"""FlowMind AI integrated dashboard (SUMO runs headlessly; Tkinter draws the live view)."""
import os
import sys
import csv
import tkinter as tk
from tkinter import ttk, messagebox

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
import traci
from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent

TLS_ID = "A0"
MIN_GREEN, MAX_GREEN, YELLOW = 10, 42, 3
MAX_QUEUE = 50
LANES = {
    "North": "top0A0_0", "South": "bottom0A0_0",
    "East": "right0A0_0", "West": "left0A0_0",
}
RESULTS = os.path.join(ROOT, "results")


def _draw_car(canvas, cx, cy, angle, color, tag="vehicle", scale=1.0):
    """Draw a top-down vehicle silhouette rotated to match SUMO heading."""
    import math
    length = max(10.0, min(16.0, 13.0 * max(0.75, scale)))
    width = length * 0.52
    theta = math.radians(angle)

    def point(side, forward):
        return (cx + side * math.cos(theta) + forward * math.sin(theta),
                cy + side * math.sin(theta) - forward * math.cos(theta))

    body = [(-width*.43,-length*.50),(width*.43,-length*.50),
            (width*.50,-length*.24),(width*.50,length*.30),
            (width*.30,length*.50),(-width*.30,length*.50),
            (-width*.50,length*.30),(-width*.50,-length*.24)]
    canvas.create_polygon(*[v for side, forward in body for v in point(side, forward)],
                          fill=color, outline="#07111f", width=1, tags=tag)
    cabin = [(-width*.34,-length*.19),(width*.34,-length*.19),
             (width*.31,length*.25),(-width*.31,length*.25)]
    canvas.create_polygon(*[v for side, forward in cabin for v in point(side, forward)],
                          fill="#172b40", outline="#c5d5e6", width=.55, tags=tag)
    front_glass = [(-width*.29,-length*.14),(width*.29,-length*.14),
                   (width*.27,-length*.01),(-width*.27,-length*.01)]
    canvas.create_polygon(*[v for side, forward in front_glass for v in point(side, forward)],
                          fill="#9bd8e8", outline="", tags=tag)
    rear_glass = [(-width*.27,length*.12),(width*.27,length*.12),
                  (width*.25,length*.22),(-width*.25,length*.22)]
    canvas.create_polygon(*[v for side, forward in rear_glass for v in point(side, forward)],
                          fill="#6f9fb7", outline="", tags=tag)
    for side in (-1, 1):
        for forward in (-length*.30, length*.29):
            wheel = [point(side*(width*.49), forward-length*.10),
                     point(side*(width*.49), forward+length*.10),
                     point(side*(width*.37), forward+length*.10),
                     point(side*(width*.37), forward-length*.10)]
            canvas.create_polygon(*[v for xy in wheel for v in xy], fill="#050b13", outline="", tags=tag)


class FlowMindDashboard:
    def __init__(self, root):
        self.root = root
        root.title("FlowMind AI | Adaptive Traffic Control")
        root.geometry("1360x850")
        root.minsize(1100, 720)
        root.configure(bg=self.BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.conn = None
        self.running = False
        self.agent = None
        self.controller = "PPO"
        self.direction = 0
        self.green_start = 0
        self.yellow_left = 0
        self.next_direction = None
        self.total_queue = 0
        self.metric_steps = 0
        self.total_wait = 0
        self.step_count = 0
        self.zoom_factor = 1.0
        self.build_home_page()

    def clear_page(self):
        for widget in self.root.winfo_children():
            widget.destroy()

    # FlowMind visual system: midnight navy, slate surfaces and teal signal accents.
    BG = "#08111f"
    PANEL = "#101d30"
    PANEL_HOVER = "#172941"
    PANEL_ALT = "#132238"
    BORDER = "#263b54"
    TEXT = "#edf4fc"
    MUTED = "#91a6bf"
    TEAL = "#35d6c0"
    BLUE = "#4b8cff"

    def _button(self, parent, text, command, *, accent=False, compact=False):
        bg = self.TEAL if accent else self.PANEL_ALT
        fg = "#071521" if accent else self.TEXT
        btn = tk.Button(parent, text=text, command=command, bg=bg, fg=fg,
                        activebackground=("#62e6d4" if accent else "#203752"),
                        activeforeground=fg, relief="flat", bd=0, cursor="hand2",
                        padx=16 if compact else 20, pady=8 if compact else 11,
                        font=("Segoe UI", 9 if compact else 10, "bold"))
        return btn

    def _hover_card(self, card, widgets, normal=None, hover=None):
        normal = normal or self.PANEL
        hover = hover or self.PANEL_HOVER
        def paint(color):
            try:
                card.configure(bg=color, highlightbackground=(self.TEAL if color == hover else self.BORDER))
                for widget in widgets:
                    widget.configure(bg=color)
            except tk.TclError:
                pass
        for widget in [card, *widgets]:
            widget.bind("<Enter>", lambda e: paint(hover))
            widget.bind("<Leave>", lambda e: paint(normal))

    def build_home_page(self):
        workspace = getattr(self, "_ai_vs_ai_workspace", None)
        if workspace is not None and workspace.running:
            workspace.stop()
        human_workspace = getattr(self, "_human_vs_ai_workspace", None)
        if human_workspace is not None and human_workspace.running:
            human_workspace.stop()
        self.clear_page()
        self.root.configure(bg=self.BG)
        self.root.title("FlowMind AI | Intelligent Traffic Systems")

        # Slim top navigation
        header = tk.Frame(self.root, bg=self.PANEL, height=76)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Frame(self.root, bg=self.TEAL, height=2).pack(fill="x")
        brand = tk.Frame(header, bg=self.PANEL)
        brand.pack(side="left", padx=34, pady=13)
        mark = tk.Label(brand, text="◈", bg=self.PANEL, fg=self.TEAL,
                        font=("Segoe UI Symbol", 27, "bold"))
        mark.pack(side="left", padx=(0, 10))
        namebox = tk.Frame(brand, bg=self.PANEL)
        namebox.pack(side="left")
        tk.Label(namebox, text="FLOWMIND AI", bg=self.PANEL, fg=self.TEXT,
                 font=("Segoe UI", 17, "bold")).pack(anchor="w")
        tk.Label(namebox, text="INTELLIGENT TRAFFIC SYSTEMS", bg=self.PANEL,
                 fg=self.MUTED, font=("Segoe UI", 7, "bold")).pack(anchor="w")
        right = tk.Frame(header, bg=self.PANEL)
        right.pack(side="right", padx=34)
        tk.Label(right, text="●", fg=self.TEAL, bg=self.PANEL,
                 font=("Segoe UI", 11)).pack(side="left")
        tk.Label(right, text="  PLATFORM READY", fg="#a9bfd2", bg=self.PANEL,
                 font=("Segoe UI", 8, "bold")).pack(side="left")

        content = tk.Frame(self.root, bg=self.BG)
        content.pack(fill="both", expand=True, padx=42, pady=(30, 22))

        hero = tk.Frame(content, bg=self.BG)
        hero.pack(fill="x", pady=(0, 28))
        left = tk.Frame(hero, bg=self.BG)
        left.pack(side="left", fill="x", expand=True)
        tk.Label(left, text="TRAFFIC CONTROL / REINVENTED", bg=self.BG,
                 fg=self.TEAL, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 10))
        tk.Label(left, text="Traffic intelligence,", bg=self.BG, fg=self.TEXT,
                 font=("Segoe UI", 29, "bold")).pack(anchor="w")
        tk.Label(left, text="in real time.", bg=self.BG, fg=self.TEAL,
                 font=("Segoe UI", 29, "bold")).pack(anchor="w")
        tk.Label(left, text="Explore adaptive signal control, compare intelligent agents,\nand monitor a live SUMO intersection — all in one workspace.",
                 bg=self.BG, fg=self.MUTED, justify="left",
                 font=("Segoe UI", 10), pady=10).pack(anchor="w")

        status = tk.Frame(hero, bg=self.PANEL, highlightthickness=1,
                          highlightbackground=self.BORDER, padx=20, pady=16)
        status.pack(side="right", padx=(24, 0), pady=12)
        tk.Label(status, text="CONTROL ENGINE", bg=self.PANEL, fg=self.MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(status, text="SUMO  ·  TRACI", bg=self.PANEL, fg=self.TEXT,
                 font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(5, 2))
        tk.Label(status, text="REINFORCEMENT LEARNING", bg=self.PANEL, fg=self.TEAL,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w")
        preview = tk.Canvas(status, width=214, height=106, bg="#0b1728", highlightthickness=0)
        preview.pack(fill="x", pady=(12, 4))
        # Decorative top-down intersection preview for the platform landing page.
        preview.create_rectangle(91, 0, 123, 106, fill="#34445b", outline="")
        preview.create_rectangle(0, 37, 214, 69, fill="#34445b", outline="")
        preview.create_rectangle(91, 37, 123, 69, fill="#26364d", outline="#536982")
        preview.create_line(107, 0, 107, 37, fill="#d3d9e2", dash=(3, 3))
        preview.create_line(107, 69, 107, 106, fill="#d3d9e2", dash=(3, 3))
        preview.create_line(0, 53, 91, 53, fill="#d3d9e2", dash=(3, 3))
        preview.create_line(123, 53, 214, 53, fill="#d3d9e2", dash=(3, 3))
        for x, y, color in ((86, 32, "#35d6c0"), (128, 32, "#ef4444"),
                            (86, 74, "#ef4444"), (128, 74, "#35d6c0")):
            preview.create_oval(x-4, y-4, x+4, y+4, fill=color, outline="#dbeafe")
        tk.Label(status, text="4 APPROACHES  ·  1 INTERSECTION", bg=self.PANEL,
                 fg=self.MUTED, font=("Segoe UI", 7, "bold")).pack(anchor="w")

        section = tk.Frame(content, bg=self.BG)
        section.pack(fill="x", pady=(0, 12))
        tk.Label(section, text="WORKSPACE", bg=self.BG, fg=self.TEXT,
                 font=("Segoe UI", 12, "bold")).pack(side="left")
        tk.Label(section, text="SELECT A MODULE TO GET STARTED", bg=self.BG,
                 fg=self.MUTED, font=("Segoe UI", 8, "bold")).pack(side="right")

        grid = tk.Frame(content, bg=self.BG)
        grid.pack(fill="both", expand=True)
        cards = [
            ("01", "USER MANUAL", "Learn the platform and understand each control mode.", "▤", "GUIDE", self.open_manual),
            ("02", "AI  VS  AI", "Benchmark two controllers under matching traffic demand.", "⌘", "BENCHMARK", self.open_ai_vs_ai),
            ("03", "HUMAN  VS  AI", "Take control of the lights and challenge an AI agent.", "♟", "CHALLENGE", self.open_human_vs_ai),
            ("04", "LIVE SIMULATION", "Watch traffic move and control the intersection in real time.", "⟲", "LIVE CONTROL", self.open_live_simulation),
            ("05", "RESULTS & ANALYSIS", "Review evaluation runs, waiting times and queue metrics.", "▥", "INSIGHTS", self.open_results),
        ]
        for index, (number, title, desc, glyph, tag, callback) in enumerate(cards):
            row, col = divmod(index, 3)
            card = tk.Frame(grid, bg=self.PANEL, highlightthickness=1,
                            highlightbackground=self.BORDER, cursor="hand2")
            card.grid(row=row, column=col, sticky="nsew", padx=(0 if col == 0 else 9, 9 if col < 2 else 0),
                      pady=(0, 12), ipadx=4, ipady=4)
            accent_line = tk.Frame(card, bg=self.TEAL, height=3)
            accent_line.pack(fill="x")
            top = tk.Frame(card, bg=self.PANEL)
            top.pack(fill="x", padx=18, pady=(15, 9))
            glyph_label = tk.Label(top, text=glyph, bg=self.PANEL, fg=self.TEAL,
                                   font=("Segoe UI Symbol", 22, "bold"))
            glyph_label.pack(side="left")
            num_label = tk.Label(top, text=number, bg=self.PANEL, fg="#5f7894",
                                 font=("Segoe UI", 9, "bold"))
            num_label.pack(side="right")
            title_label = tk.Label(card, text=title, bg=self.PANEL, fg=self.TEXT,
                                   font=("Segoe UI", 11, "bold"))
            title_label.pack(anchor="w", padx=18)
            desc_label = tk.Label(card, text=desc, bg=self.PANEL, fg=self.MUTED,
                                  justify="left", anchor="w", wraplength=270,
                                  font=("Segoe UI", 9))
            desc_label.pack(fill="x", anchor="w", padx=18, pady=(7, 17))
            bottom = tk.Frame(card, bg=self.PANEL)
            bottom.pack(fill="x", padx=18, pady=(0, 16))
            tag_label = tk.Label(bottom, text=tag, bg=self.PANEL, fg=self.TEAL,
                                 font=("Segoe UI", 7, "bold"))
            tag_label.pack(side="left")
            arrow = tk.Label(bottom, text="↗  OPEN", bg=self.PANEL, fg=self.TEXT,
                             font=("Segoe UI", 8, "bold"))
            arrow.pack(side="right")
            widgets = [top, glyph_label, num_label, title_label, desc_label, bottom, tag_label, arrow]
            self._hover_card(card, [*widgets, accent_line])
            for widget in [card, *widgets, accent_line]:
                widget.bind("<Button-1>", lambda event, fn=callback: fn())
        for col in range(3):
            grid.grid_columnconfigure(col, weight=1, uniform="workspace")
        grid.grid_rowconfigure(0, weight=1)
        grid.grid_rowconfigure(1, weight=1)
        footer = tk.Frame(content, bg=self.BG)
        footer.pack(fill="x", pady=(3, 0))
        tk.Label(footer, text="FLOWMIND AI  /  ADAPTIVE SIGNAL CONTROL", bg=self.BG,
                 fg="#60768f", font=("Segoe UI", 8, "bold")).pack(side="left")
        tk.Label(footer, text="DESIGNED FOR INTELLIGENT MOBILITY", bg=self.BG,
                 fg="#60768f", font=("Segoe UI", 8)).pack(side="right")

    def open_live_simulation(self):
        self.clear_page()
        self.build_ui()

    def open_ai_vs_ai(self):
        from ai_vs_ai_dashboard import AIvsAIWorkspace
        self._ai_vs_ai_workspace = AIvsAIWorkspace(self)

    def open_human_vs_ai(self):
        from human_vs_ai_dashboard import HumanVsAIWorkspace
        self._human_vs_ai_workspace = HumanVsAIWorkspace(self)

    def open_manual(self):
        """Project guide and practical instructions for every workspace module."""
        self.clear_page()
        self.build_page_header("PROJECT GUIDE / USER MANUAL")

        outer = tk.Frame(self.root, bg=self.BG)
        outer.pack(fill="both", expand=True, padx=34, pady=(20, 16))
        canvas = tk.Canvas(outer, bg=self.BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        content = tk.Frame(canvas, bg=self.BG)
        window = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        canvas.bind("<MouseWheel>", lambda e, c=canvas: c.yview_scroll(int(-e.delta / 120), "units") if c.winfo_exists() else None)

        tk.Label(content, text="FLOWMIND AI", bg=self.BG, fg=self.TEAL,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))
        tk.Label(content, text="Project overview & user guide", bg=self.BG, fg=self.TEXT,
                 font=("Segoe UI", 25, "bold")).pack(anchor="w")
        tk.Label(content,
                 text="An interactive traffic-signal control platform that uses simulation and artificial intelligence to compare control strategies at a signalized intersection.",
                 bg=self.BG, fg=self.MUTED, font=("Segoe UI", 10), wraplength=1050,
                 justify="left").pack(anchor="w", pady=(8, 18))

        sections = [
            ("01  ABOUT THE PROJECT", [
                "FlowMind AI studies how traffic signals can respond to changing vehicle demand. It models a four-approach intersection and lets users observe conventional signal strategies alongside reinforcement-learning agents.",
                "The simulation engine is SUMO (Simulation of Urban MObility), controlled from Python through TraCI. The desktop interface is built with Tkinter. The available controllers are Fixed-time, Rule-based, DQN and PPO; the trained DQN and PPO models are loaded from the project's results folder.",
                "The platform focuses on comparing traffic performance using measures such as average waiting time, average queue length, vehicles arrived and simulation duration. Lower waiting time and shorter queues generally indicate better traffic flow."
            ]),
            ("02  AI VS AI — CONTROLLER BENCHMARK", [
                "Purpose: run two controllers side by side so their performance can be compared under matching traffic demand.",
                "How to use: (1) Open AI vs AI from Home. (2) Choose Controller A and Controller B from Fixed-time, Rule-based, DQN or PPO. (3) Enter the number of vehicles and a seed. (4) Select START MATCH. (5) Watch both intersections and their live TIME, ON ROAD, QUEUE and AVG WAIT metrics. (6) Select STOP if you need to end the run early.",
                "Both sides are generated with the same traffic routes, vehicle count and seed to make the comparison fair. Use the same seed when repeating a comparison; try additional seeds to see whether a result is consistent rather than relying on a single run.",
                "Completed match metrics are appended to the AI-vs-AI dashboard results CSV in the results folder. A completed run is saved automatically; refresh Results & Analysis to view the latest data."
            ]),
            ("03  HUMAN VS AI — INTERACTIVE SIGNAL CHALLENGE", [
                "Purpose: compare a person controlling one intersection with an AI or conventional controller managing the other under the same traffic demand.",
                "How to use: (1) Open Human vs AI. (2) Select an opponent: Fixed-time, Rule-based, DQN or PPO. (3) Enter the vehicle count and seed. (4) Select START CHALLENGE. (5) On the HUMAN CONTROL intersection, click the traffic-light signal head for the direction you want to request: North–South or East–West. The other intersection is controlled by the selected opponent. (6) Monitor the live metrics on both sides. (7) Use STOP to end the challenge.",
                "Signal changes obey the configured safety timings: a green phase has a 10-second minimum and a 42-second maximum, with a 3-second yellow transition. A click is a request, not an instant unsafe switch; a request may be ignored when the timing rules do not allow a change.",
                "Use the zoom − / + controls, RESET, or the mouse wheel over the intersection to adjust the view. Completed comparisons are saved in results/human_vs_ai_dashboard_runs.csv."
            ]),
            ("04  LIVE SIMULATION — WATCH AND CONTROL", [
                "Purpose: run one intersection and observe how a selected controller manages traffic in real time.",
                "How to use: (1) Open Live Simulation. (2) Choose a controller: Fixed-time, Rule-based, DQN, PPO or Human. (3) Set the traffic seed if the screen provides that option. (4) Start the simulation. (5) Observe vehicles, signal states and the live performance indicators. (6) Stop the simulation before leaving the workspace.",
                "When Human is selected, the manual signal override controls become available. Use the North–South or East–West request buttons to ask for the corresponding green direction. The same 10-second minimum green, 42-second maximum green and 3-second yellow transition rules apply.",
                "Use + / −, the mouse wheel or RESET to zoom the intersection. Zoom changes the view only; it does not change the traffic simulation."
            ]),
            ("05  RESULTS & ANALYSIS — REVIEW EXPERIMENTS", [
                "Purpose: inspect saved experiment data and compare controller performance after simulations have completed.",
                "How to use: (1) Open Results & Analysis from Home. (2) Review the available result datasets and their record counts. (3) Select REFRESH DATA after completing a new run to reload the CSV files. (4) Review the displayed recent rows and metrics. (5) Open the corresponding CSV in the project's results folder if you need the complete experiment history or want to create your own charts.",
                "The dashboard reads saved CSV data; it does not run a new simulation from this page. AI-vs-AI and Human-vs-AI dashboard runs are stored separately. Existing evaluation summaries may also appear in the results list."
            ]),
            ("06  UNDERSTANDING THE METRICS", [
                "Average waiting time: the average time vehicles spend waiting in traffic. Lower is generally better.",
                "Average queue length: the average number of vehicles waiting in queues. Lower is generally better.",
                "Vehicles arrived: the number of vehicles that successfully reached their destinations. Compare this with the requested demand when assessing a run.",
                "Simulation seconds: simulated time taken by the traffic scenario. Compare it alongside waiting time and queue length, not in isolation."
            ]),
            ("07  IMPORTANT NOTES & TROUBLESHOOTING", [
                "Run the application from the project directory with the project's virtual environment activated. SUMO must be installed and available to the application, and the required project files and trained model files must remain in their expected folders.",
                "If a trained controller fails to initialize, check that its model file is present in results and that the project dependencies are installed. If a results count looks unchanged after a run, confirm the match completed and select REFRESH DATA.",
                "Stop an active simulation before returning Home or closing the application. Do not delete the results folder if you want to preserve experiment history."
            ])
        ]

        for heading, paragraphs in sections:
            card = tk.Frame(content, bg=self.PANEL, highlightthickness=1,
                            highlightbackground=self.BORDER, padx=20, pady=16)
            card.pack(fill="x", pady=7)
            tk.Label(card, text=heading, bg=self.PANEL, fg=self.TEAL,
                     font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 9))
            for paragraph in paragraphs:
                tk.Label(card, text=paragraph, bg=self.PANEL, fg="#d5e1ef",
                         justify="left", anchor="w", wraplength=1050,
                         font=("Segoe UI", 9), pady=3).pack(fill="x", anchor="w")

        self._button(content, "←  BACK TO HOME", self.build_home_page,
                     compact=True).pack(anchor="w", pady=(14, 22))

    def open_mode_page(self, mode):
        if mode == "AI vs AI MODE":
            lines = [
                "Compare two controllers using the same traffic demand and seed.",
                "Available controllers in the existing evaluation code: Fixed-time, Rule-based, DQN and PPO.",
                "The existing evaluation runner saves run-level and summary CSV files in the results folder.",
                "The in-app configuration and side-by-side visualization are the next integration step.",
            ]
        else:
            lines = [
                "Choose an AI controller and compete against it by controlling the traffic signal yourself.",
                "The Human controller must be selected for manual signal buttons to become active.",
                "Human decisions are constrained by the same 10-second minimum green, 42-second maximum green and 3-second yellow timings.",
                "The dedicated Human vs AI comparison screen and its in-app results are the next integration step.",
            ]
        self.build_info_page(mode, lines)

    def open_results(self):
        """A themed results workspace with refreshable CSV summaries."""
        self.clear_page()
        self.build_page_header("RESULTS / ANALYSIS")
        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill="both", expand=True, padx=34, pady=24)

        intro = tk.Frame(body, bg=self.BG)
        intro.pack(fill="x", pady=(0, 18))
        left = tk.Frame(intro, bg=self.BG)
        left.pack(side="left", fill="x", expand=True)
        tk.Label(left, text="PERFORMANCE OVERVIEW", bg=self.BG, fg=self.TEAL,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(left, text="Results & analysis", bg=self.BG, fg=self.TEXT,
                 font=("Segoe UI", 24, "bold")).pack(anchor="w", pady=(4, 2))
        tk.Label(left, text="Explore saved controller evaluations and experiment data.",
                 bg=self.BG, fg=self.MUTED, font=("Segoe UI", 10)).pack(anchor="w")
        self._button(intro, "↻  REFRESH DATA", self.open_results, compact=True).pack(side="right", padx=(10, 0), pady=8)

        files = [
            ("AI VS AI SUMMARY", "ai_vs_ai_summary.csv", "Controller comparison"),
            ("AI VS AI RUNS", "ai_vs_ai_dashboard_runs.csv", "Dashboard match results (each match adds two controller records)"),
            ("HUMAN VS AI RUNS", "human_vs_ai_dashboard_runs.csv", "Dashboard human-versus-AI match results"),
            ("AI VS AI LEGACY RUNS", "ai_vs_ai_runs.csv", "Earlier evaluation runs"),
            ("HUMAN VS AI SUMMARY", "human_vs_ai_summary.csv", "Human-controller evaluation"),
            ("SIMULTANEOUS HUMAN VS AI", "human_vs_ai_simultaneous_summary.csv", "Simultaneous comparison"),
            ("PPO EVALUATION", "ppo_five_seed_evaluation.csv", "PPO multi-seed results"),
            ("DQN EVALUATION", "dqn_five_seed_evaluation.csv", "DQN multi-seed results"),
        ]
        existing = [(title, filename, desc, os.path.join(RESULTS, filename))
                    for title, filename, desc in files if os.path.exists(os.path.join(RESULTS, filename))]
        summary = tk.Frame(body, bg=self.BG)
        summary.pack(fill="x", pady=(0, 14))
        stats = [("DATASETS FOUND", str(len(existing))), ("RESULTS FOLDER", "CONNECTED" if os.path.isdir(RESULTS) else "NOT FOUND"),
                 ("DATA SOURCE", "LOCAL CSV FILES")]
        for label, value in stats:
            tile = tk.Frame(summary, bg=self.PANEL, highlightthickness=1, highlightbackground=self.BORDER, padx=16, pady=12)
            tile.pack(side="left", fill="x", expand=True, padx=(0, 10))
            tk.Label(tile, text=label, bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")
            tk.Label(tile, text=value, bg=self.PANEL, fg=self.TEAL if value in ("CONNECTED", str(len(existing))) else self.TEXT,
                     font=("Segoe UI", 15, "bold")).pack(anchor="w", pady=(5, 0))

        section = tk.Frame(body, bg=self.BG)
        section.pack(fill="both", expand=True)
        tk.Label(section, text="AVAILABLE EXPERIMENTS", bg=self.BG, fg=self.TEXT,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 10))
        if not existing:
            empty = tk.Frame(section, bg=self.PANEL, highlightthickness=1, highlightbackground=self.BORDER, padx=24, pady=28)
            empty.pack(fill="x")
            tk.Label(empty, text="No evaluation files found yet", bg=self.PANEL, fg=self.TEXT,
                     font=("Segoe UI", 15, "bold")).pack(anchor="w")
            tk.Label(empty, text="Run an AI vs AI or Human vs AI evaluation. Its CSV output will appear here automatically.",
                     bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(7, 0))
        else:
            # Scrollable collection keeps the page usable at smaller window sizes.
            shell = tk.Frame(section, bg=self.BG)
            shell.pack(fill="both", expand=True)
            canvas = tk.Canvas(shell, bg=self.BG, highlightthickness=0)
            scrollbar = ttk.Scrollbar(shell, orient="vertical", command=canvas.yview)
            inner = tk.Frame(canvas, bg=self.BG)
            inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
            canvas.create_window((0, 0), window=inner, anchor="nw", width=1050)
            canvas.configure(yscrollcommand=scrollbar.set)
            canvas.pack(side="left", fill="both", expand=True)
            scrollbar.pack(side="right", fill="y")
            for title, filename, desc, path in existing:
                try:
                    with open(path, newline="", encoding="utf-8-sig") as handle:
                        rows = list(csv.reader(handle))
                    headers = rows[0] if rows else []
                    all_data_rows = list(reversed(rows[1:]))
                    card = tk.Frame(inner, bg=self.PANEL, highlightthickness=1, highlightbackground=self.BORDER, padx=16, pady=13)
                    card.pack(fill="x", pady=(0, 10), padx=(0, 8))
                    head = tk.Frame(card, bg=self.PANEL); head.pack(fill="x")
                    tk.Label(head, text=title, bg=self.PANEL, fg=self.TEXT, font=("Segoe UI", 10, "bold")).pack(side="left")
                    tk.Label(head, text=f"{len(all_data_rows)} RECORDS", bg=self.PANEL, fg=self.TEAL,
                             font=("Segoe UI", 8, "bold")).pack(side="right")
                    tk.Label(card, text=desc + "   ·   " + filename, bg=self.PANEL, fg=self.MUTED,
                             font=("Segoe UI", 8)).pack(anchor="w", pady=(3, 9))
                    if headers:
                        shown = min(len(headers), 6)
                        table = tk.Frame(card, bg=self.PANEL_ALT)
                        table.pack(fill="x")

                        def render_table_rows(table_frame, data_rows, column_count=shown):
                            for child in table_frame.winfo_children():
                                child.destroy()
                            for col, heading in enumerate(headers[:column_count]):
                                tk.Label(table_frame, text=str(heading).upper(), bg=self.PANEL_ALT, fg=self.TEAL,
                                         font=("Segoe UI", 7, "bold"), anchor="w", padx=8, pady=6).grid(row=0, column=col, sticky="ew")
                                table_frame.grid_columnconfigure(col, weight=1)
                            for ridx, row in enumerate(data_rows, 1):
                                for col, value in enumerate(row[:column_count]):
                                    tk.Label(table_frame, text=str(value), bg=self.PANEL_ALT, fg=self.TEXT,
                                             font=("Segoe UI", 8), anchor="w", padx=8, pady=5).grid(row=ridx, column=col, sticky="ew")

                        expanded = {"value": False}
                        render_table_rows(table, all_data_rows[:3])

                        if len(all_data_rows) > 3:
                            toggle = tk.Button(
                                card, text=f"VIEW ALL RECORDS  ({len(all_data_rows)})",
                                command=lambda t=table, data=all_data_rows, state=expanded, b=None: None,
                                bg=self.PANEL, fg=self.TEAL, activebackground=self.PANEL_ALT,
                                activeforeground=self.TEAL, relief="flat", bd=0,
                                font=("Segoe UI", 8, "bold"), cursor="hand2", padx=0, pady=8
                            )
                            def toggle_records(t=table, data=all_data_rows, state=expanded, button=toggle):
                                state["value"] = not state["value"]
                                render_table_rows(t, data if state["value"] else data[:3])
                                button.configure(
                                    text=(f"SHOW LATEST 3  ·  COLLAPSE" if state["value"]
                                          else f"VIEW ALL RECORDS  ({len(data)})")
                                )
                            toggle.configure(command=toggle_records)
                            toggle.pack(anchor="w")
                    else:
                        tk.Label(card, text="The CSV file is empty.", bg=self.PANEL, fg=self.MUTED).pack(anchor="w")
                except Exception as exc:
                    tk.Label(inner, text=f"{filename}: {exc}", bg=self.PANEL, fg="#fca5a5", padx=12, pady=8).pack(fill="x", pady=4)
        footer = tk.Frame(body, bg=self.BG)
        footer.pack(fill="x", pady=(14, 0))
        tk.Label(footer, text=f"SOURCE  /  {RESULTS}", bg=self.BG, fg="#60768f",
                 font=("Segoe UI", 8)).pack(side="left")
        self._button(footer, "←  BACK TO HOME", self.build_home_page, compact=True).pack(side="right")

    def build_info_page(self, title, lines):
        self.clear_page()
        self.build_page_header(title)
        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill="both", expand=True, padx=46, pady=34)
        tk.Label(body, text="FLOWMIND WORKSPACE", bg=self.BG, fg=self.TEAL,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 10))
        tk.Label(body, text=title, bg=self.BG, fg=self.TEXT,
                 font=("Segoe UI", 25, "bold")).pack(anchor="w", pady=(0, 22))
        for index, line in enumerate(lines, 1):
            card = tk.Frame(body, bg=self.PANEL, highlightthickness=1,
                            highlightbackground=self.BORDER, padx=18, pady=15)
            card.pack(fill="x", pady=6)
            tk.Label(card, text=f"{index:02d}", bg=self.PANEL, fg=self.TEAL,
                     font=("Segoe UI", 10, "bold")).pack(side="left", padx=(0, 16))
            tk.Label(card, text=line, bg=self.PANEL, fg="#d5e1ef",
                     justify="left", anchor="w", wraplength=1000,
                     font=("Segoe UI", 10)).pack(side="left", fill="x", expand=True)
        self._button(body, "←  BACK TO HOME", self.build_home_page, compact=True).pack(anchor="w", pady=22)

    def build_page_header(self, title):
        header = tk.Frame(self.root, bg=self.PANEL, height=76)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="◈  FLOWMIND AI", fg=self.TEXT, bg=self.PANEL,
                 font=("Segoe UI", 18, "bold")).pack(side="left", padx=30, pady=17)
        tk.Label(header, text=title, fg=self.TEAL, bg=self.PANEL,
                 font=("Segoe UI", 9, "bold")).pack(side="left", padx=12)
        self._button(header, "⌂  HOME", self.build_home_page, compact=True).pack(side="right", padx=26)

    def build_ui(self):
        """Live simulation workspace styled to match the FlowMind home page."""
        header = tk.Frame(self.root, bg=self.PANEL, height=72)
        header.pack(fill="x"); header.pack_propagate(False)
        brand = tk.Frame(header, bg=self.PANEL); brand.pack(side="left", padx=26, pady=12)
        tk.Label(brand, text="◈", bg=self.PANEL, fg=self.TEAL, font=("Segoe UI Symbol", 25, "bold")).pack(side="left", padx=(0, 9))
        brand_text = tk.Frame(brand, bg=self.PANEL); brand_text.pack(side="left")
        tk.Label(brand_text, text="FLOWMIND AI", bg=self.PANEL, fg=self.TEXT, font=("Segoe UI", 15, "bold")).pack(anchor="w")
        tk.Label(brand_text, text="LIVE INTERSECTION MONITOR", bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 7, "bold")).pack(anchor="w")
        self.status = tk.Label(header, text="●  SYSTEM OFFLINE", fg=self.MUTED, bg=self.PANEL,
                               font=("Segoe UI", 9, "bold"))
        self.status.pack(side="right", padx=(12, 26))
        self._button(header, "⌂  HOME", self.return_home, compact=True).pack(side="right", padx=8, pady=17)

        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill="both", expand=True, padx=24, pady=20)
        sidebar = tk.Frame(body, bg=self.PANEL, width=265, highlightthickness=1, highlightbackground=self.BORDER)
        sidebar.pack(side="left", fill="y", padx=(0, 18)); sidebar.pack_propagate(False)
        tk.Label(sidebar, text="CONTROL CENTER", bg=self.PANEL, fg=self.TEAL,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=18, pady=(20, 4))
        tk.Label(sidebar, text="Simulation setup", bg=self.PANEL, fg=self.TEXT,
                 font=("Segoe UI", 16, "bold")).pack(anchor="w", padx=18, pady=(0, 18))
        def field(label):
            tk.Label(sidebar, text=label, bg=self.PANEL, fg=self.MUTED,
                     font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=18, pady=(0, 6))
        field("CONTROLLER")
        self.controller_var = tk.StringVar(value="PPO")
        style = ttk.Style()
        try:
            style.theme_use("clam")
            style.configure("Flow.TCombobox", fieldbackground=self.PANEL_ALT, background=self.PANEL_ALT,
                            foreground=self.TEXT, arrowcolor=self.TEAL, bordercolor=self.BORDER, padding=8)
        except tk.TclError:
            pass
        ttk.Combobox(sidebar, textvariable=self.controller_var,
                     values=["Fixed-time", "Rule-based", "DQN", "PPO", "Human"],
                     state="readonly", style="Flow.TCombobox").pack(fill="x", padx=18, pady=(0, 15))
        field("TRAFFIC SEED")
        self.seed_var = tk.StringVar(value="1")
        ttk.Entry(sidebar, textvariable=self.seed_var).pack(fill="x", padx=18, pady=(0, 16), ipady=5)
        self.start_btn = self._button(sidebar, "▶   START SIMULATION", self.start, accent=True)
        self.start_btn.pack(fill="x", padx=18, pady=(2, 8))
        self.stop_btn = self._button(sidebar, "■   STOP SIMULATION", self.stop, compact=False)
        self.stop_btn.config(state="disabled", fg=self.MUTED)
        self.stop_btn.pack(fill="x", padx=18)
        tk.Frame(sidebar, bg=self.BORDER, height=1).pack(fill="x", padx=18, pady=20)
        tk.Label(sidebar, text="MANUAL SIGNAL OVERRIDE", bg=self.PANEL, fg=self.TEXT,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=18, pady=(0, 8))
        self.ns_btn = self._button(sidebar, "↑  NORTH – SOUTH GREEN", lambda: self.manual_switch(0), compact=True)
        self.ns_btn.config(state="disabled"); self.ns_btn.pack(fill="x", padx=18, pady=4)
        self.ew_btn = self._button(sidebar, "→  EAST – WEST GREEN", lambda: self.manual_switch(1), compact=True)
        self.ew_btn.config(state="disabled"); self.ew_btn.pack(fill="x", padx=18, pady=4)
        tk.Label(sidebar, text="Override controls activate in Human mode.\nMinimum green 10s  ·  Maximum 42s\nYellow transition 3s",
                 justify="left", bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 8)).pack(anchor="w", padx=18, pady=(10, 0))

        main = tk.Frame(body, bg=self.BG); main.pack(side="left", fill="both", expand=True)
        title_row = tk.Frame(main, bg=self.BG); title_row.pack(fill="x", pady=(0, 14))
        title_left = tk.Frame(title_row, bg=self.BG); title_left.pack(side="left")
        tk.Label(title_left, text="LIVE MONITORING", bg=self.BG, fg=self.TEAL,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(title_left, text="Intersection overview", bg=self.BG, fg=self.TEXT,
                 font=("Segoe UI", 20, "bold")).pack(anchor="w", pady=(2, 0))
        self.signal_label = tk.Label(title_row, text="SIGNAL  /  —", bg=self.PANEL_ALT, fg=self.MUTED,
                                     padx=13, pady=9, font=("Segoe UI", 8, "bold"))
        self.signal_label.pack(side="right", pady=6)

        metrics = tk.Frame(main, bg=self.BG); metrics.pack(fill="x", pady=(0, 14))
        self.metric_labels = {}
        metric_defs = [("time", "SIMULATION TIME", "00s"), ("vehicles", "VEHICLES ON ROAD", "0"),
                       ("queue", "LIVE QUEUE", "0"), ("wait", "AVG. WAIT / VEHICLE", "0.0s")]
        for key, label, initial in metric_defs:
            tile = tk.Frame(metrics, bg=self.PANEL, highlightthickness=1, highlightbackground=self.BORDER, padx=14, pady=11)
            tile.pack(side="left", fill="x", expand=True, padx=(0, 9))
            tk.Label(tile, text=label, bg=self.PANEL, fg=self.MUTED,
                     font=("Segoe UI", 7, "bold")).pack(anchor="w")
            value = tk.Label(tile, text=initial, bg=self.PANEL, fg=self.TEXT,
                             font=("Segoe UI", 20, "bold"))
            value.pack(anchor="w", pady=(5, 0)); self.metric_labels[key] = value

        sim_card = tk.Frame(main, bg=self.PANEL, highlightthickness=1, highlightbackground=self.BORDER)
        sim_card.pack(fill="both", expand=True)
        sim_head = tk.Frame(sim_card, bg=self.PANEL); sim_head.pack(fill="x", padx=16, pady=(12, 6))
        tk.Label(sim_head, text="TRAFFIC NETWORK", bg=self.PANEL, fg=self.TEXT,
                 font=("Segoe UI", 10, "bold")).pack(side="left")
        tk.Label(sim_head, text="ZOOM", bg=self.PANEL, fg=self.MUTED,
                 font=("Segoe UI", 7, "bold")).pack(side="right", padx=(10, 4))
        zoom_controls = tk.Frame(sim_head, bg=self.PANEL); zoom_controls.pack(side="right")
        self._button(zoom_controls, "−", lambda: self.change_zoom(0.8), compact=True).pack(side="left", padx=2)
        self.zoom_label = tk.Label(zoom_controls, text="100%", bg=self.PANEL, fg=self.TEXT,
                                   font=("Segoe UI", 8, "bold"), width=5)
        self.zoom_label.pack(side="left", padx=3)
        self._button(zoom_controls, "+", lambda: self.change_zoom(1.25), compact=True).pack(side="left", padx=2)
        self._button(zoom_controls, "RESET", self.reset_zoom, compact=True).pack(side="left", padx=(5, 2))
        self.canvas = tk.Canvas(sim_card, bg="#0c1728", highlightthickness=0, height=500)
        self.canvas.pack(fill="both", expand=True, padx=12, pady=(4, 12))
        self.canvas.bind("<Configure>", self.on_canvas_resize)
        self.canvas.bind("<MouseWheel>", self.on_mousewheel_zoom)
        self.canvas.bind("<Button-4>", lambda event: self.change_zoom(1.25))
        self.canvas.bind("<Button-5>", lambda event: self.change_zoom(0.8))
        self.root.after_idle(self.draw_scene)
        self.message = tk.Label(main, text="Select a controller and start the simulation.",
                                bg=self.BG, fg=self.MUTED, anchor="w", font=("Segoe UI", 8))
        self.message.pack(fill="x", pady=(9, 0))

    def return_home(self):
        if self.running:
            if not messagebox.askyesno("Leave live simulation?", "Stop the running simulation and return home?"):
                return
            self.stop()
        self.build_home_page()

    def on_canvas_resize(self, event=None):
        # Ignore tiny intermediate sizes while Tk is laying out the window.
        if self.canvas.winfo_width() > 1 and self.canvas.winfo_height() > 1:
            self.draw_scene()

    def draw_scene(self):
        """Draw the network using the same linear coordinate scale as vehicles."""
        c = self.canvas
        c.delete("road")
        w = max(c.winfo_width(), 700)
        h = max(c.winfo_height(), 470)
        # Keep X and Y at the same pixels-per-metre scale. The SUMO network is
        # approximately 600m x 600m; fit it inside the available canvas.
        scale = min((w - 40) / 600.0, (h - 40) / 600.0) * self.zoom_factor
        left = (w - 600.0 * scale) / 2.0
        top = (h - 600.0 * scale) / 2.0
        x_left = left + 292.8 * scale
        x_right = left + 307.2 * scale
        y_top = top + (600.0 - 307.2) * scale
        y_bottom = top + (600.0 - 292.8) * scale
        road = "#34445b"
        c.create_rectangle(x_left, top, x_right, top + 600 * scale,
                           fill=road, outline="", tags="road")
        c.create_rectangle(left, y_top, left + 600 * scale, y_bottom,
                           fill=road, outline="", tags="road")
        # Lane separators are drawn in network coordinates, so they remain
        # aligned with the vehicle positions at every point in the journey.
        center_x = left + 300.0 * scale
        center_y = top + (600.0 - 300.0) * scale
        c.create_line(center_x, top, center_x, top + 600 * scale,
                      fill="#d3d9e2", dash=(5, 4), width=1, tags="road")
        c.create_line(left, center_y, left + 600 * scale, center_y,
                      fill="#d3d9e2", dash=(5, 4), width=1, tags="road")
        c.create_rectangle(x_left, y_top, x_right, y_bottom,
                           fill="#26364d", outline="#718096", width=1, tags="road")
        c.create_text(center_x, top + 8, text="NORTH", fill="#b8c7dc",
                      font=("Segoe UI", 8, "bold"), tags="road")
        c.create_text(center_x, top + 600 * scale - 8, text="SOUTH", fill="#b8c7dc",
                      font=("Segoe UI", 8, "bold"), tags="road")
        c.create_text(left + 8, center_y - 10, text="WEST", anchor="w",
                      fill="#b8c7dc", font=("Segoe UI", 8, "bold"), tags="road")
        c.create_text(left + 600 * scale - 8, center_y - 10, text="EAST", anchor="e",
                      fill="#b8c7dc", font=("Segoe UI", 8, "bold"), tags="road")
        self.draw_signals(center_x, center_y)

    def on_canvas_resize(self, event=None):
        if self.canvas.winfo_width() > 1 and self.canvas.winfo_height() > 1:
            self.draw_scene()
            if self.running and self.conn:
                self.render_vehicles(self.conn.vehicle.getIDList())

    def change_zoom(self, factor):
        self.zoom_factor = min(3.5, max(0.5, self.zoom_factor * factor))
        self.zoom_label.config(text=f"{self.zoom_factor * 100:.0f}%")
        self.redraw_view()

    def reset_zoom(self):
        self.zoom_factor = 1.0
        self.zoom_label.config(text="100%")
        self.redraw_view()

    def on_mousewheel_zoom(self, event):
        # Windows reports positive delta for wheel-up and negative for wheel-down.
        self.change_zoom(1.15 if event.delta > 0 else 1 / 1.15)
        return "break"

    def redraw_view(self):
        self.draw_scene()
        if self.running and self.conn:
            self.render_vehicles(self.conn.vehicle.getIDList())

    def draw_signals(self, cx=None, cy=None):
        c = self.canvas
        w = max(c.winfo_width(), 700)
        h = max(c.winfo_height(), 470)
        scale = min((w - 40) / 600.0, (h - 40) / 600.0) * self.zoom_factor
        left = (w - 600.0 * scale) / 2.0
        top = (h - 600.0 * scale) / 2.0
        cx = left + 300.0 * scale
        cy = top + 300.0 * scale
        c.delete("signal")
        phase = -1
        if self.conn:
            try:
                phase = self.conn.trafficlight.getPhase(TLS_ID)
            except Exception:
                pass
        ns_green = phase == 0 or (phase not in (1, 2, 3) and self.direction == 0)
        ew_green = phase == 2 or (phase not in (0, 1, 3) and self.direction == 1)
        # Signals sit just outside the tiny, true-scale junction box.
        offset = max(15.0, 18.0 * scale)
        def lamp(x, y, green, tag):
            r = 5
            c.create_oval(x-r, y-r, x+r, y+r,
                          fill="#22c55e" if green else "#ef4444",
                          outline="#dbeafe", width=1, tags="signal")
            c.create_text(x, y+10, text=tag, fill="#e2e8f0",
                          font=("Segoe UI", 7, "bold"), tags="signal")
        lamp(cx - offset, cy - offset, ns_green, "N–S")
        lamp(cx + offset, cy - offset, ew_green, "E–W")

    def load_agent(self, name):
        if name == "DQN":
            agent = DQNAgent(state_size=6, action_size=2)
            path = os.path.join(RESULTS, "dqn_model.pth")
            agent.policy_network.load_state_dict(torch.load(path, map_location=agent.device))
            agent.policy_network.eval(); agent.epsilon = 0.0
            return agent
        if name == "PPO":
            agent = PPOAgent(state_size=6, action_size=2)
            path = os.path.join(RESULTS, "ppo_actor.pth")
            agent.actor.load_state_dict(torch.load(path, map_location=agent.device))
            agent.actor.eval()
            return agent
        return None

    def start(self):
        if self.running: return
        name = self.controller_var.get()
        try:
            seed = int(self.seed_var.get())
            if seed < 0: raise ValueError("Seed must be non-negative")
            if name in ("DQN", "PPO"):
                model = "dqn_model.pth" if name == "DQN" else "ppo_actor.pth"
                if not os.path.exists(os.path.join(RESULTS, model)):
                    raise FileNotFoundError(f"Missing trained model: results/{model}")
            self.agent = self.load_agent(name)
            os.makedirs(RESULTS, exist_ok=True)
            command = ["sumo", "-n", "simulation/intersection.net.xml", "-r", "simulation/routes.rou.xml",
                       "--seed", str(seed), "--step-length", "1", "--start", "--no-step-log", "true",
                       "--tripinfo-output", os.path.join(RESULTS, "dashboard_tripinfo.xml")]
            traci.start(command, label="flowmind_dashboard")
            self.conn = traci.getConnection("flowmind_dashboard")
            self.controller = name
            self.direction = 0
            self.green_start = self.conn.simulation.getTime()
            self.yellow_left = 0; self.next_direction = None
            self.total_queue = 0; self.metric_steps = 0; self.total_wait = 0; self.step_count = 0
            self.running = True
            self.start_btn.config(state="disabled"); self.stop_btn.config(state="normal")
            self.controller_var.set(name)
            self.status.config(text="● RUNNING", fg="#22c55e")
            manual = name == "Human"
            self.ns_btn.config(state="normal" if manual else "disabled")
            self.ew_btn.config(state="normal" if manual else "disabled")
            self.message.config(text=f"{name} controller is running. SUMO is embedded as a live in-app view.")
            self.tick()
        except Exception as exc:
            self.stop()
            messagebox.showerror("Could not start simulation", str(exc))

    def queues(self):
        return {k: self.conn.lane.getLastStepHaltingNumber(v) for k, v in LANES.items()}

    def state(self):
        q = self.queues()
        elapsed = self.conn.simulation.getTime() - self.green_start
        return np.array([q["North"]/(q["North"]+MAX_QUEUE), q["South"]/(q["South"]+MAX_QUEUE),
                         q["East"]/(q["East"]+MAX_QUEUE), q["West"]/(q["West"]+MAX_QUEUE),
                         self.direction, min(elapsed/MAX_GREEN, 1.0)], dtype=np.float32)

    def request_switch(self, direction):
        if self.yellow_left or direction == self.direction: return
        phase = 1 if self.direction == 0 else 3
        self.conn.trafficlight.setPhase(TLS_ID, phase)
        self.conn.trafficlight.setPhaseDuration(TLS_ID, YELLOW)
        self.yellow_left = YELLOW
        self.next_direction = direction

    def manual_switch(self, direction):
        if not self.running or self.controller != "Human": return
        elapsed = self.conn.simulation.getTime() - self.green_start
        if elapsed < MIN_GREEN:
            self.message.config(text=f"Minimum green is {MIN_GREEN}s; please wait.")
        elif direction != self.direction:
            self.request_switch(direction)

    def controller_step(self):
        if self.controller == "Fixed-time": return
        now = self.conn.simulation.getTime()
        elapsed = now - self.green_start
        if self.yellow_left: return
        if self.controller == "Human":
            if elapsed >= MAX_GREEN: self.request_switch(1-self.direction)
            return
        if self.controller == "Rule-based":
            q = self.queues(); ns=q["North"]+q["South"]; ew=q["East"]+q["West"]
            should_switch = (elapsed >= MAX_GREEN) or (elapsed >= MIN_GREEN and
                             ((self.direction == 0 and ew > ns + 2) or (self.direction == 1 and ns > ew + 2)))
            if should_switch: self.request_switch(1-self.direction)
            return
        state = self.state()
        if self.controller == "DQN": action = self.agent.choose_action(state)
        else:
            elapsed_norm = float(state[5])*MAX_GREEN
            if elapsed_norm < MIN_GREEN: action=0
            elif elapsed_norm >= MAX_GREEN: action=1
            else:
                tensor=torch.as_tensor(state,dtype=torch.float32,device=self.agent.device)
                with torch.no_grad(): action=int(torch.argmax(self.agent.actor(tensor)).item())
        if elapsed >= MAX_GREEN: action=1
        elif elapsed < MIN_GREEN: action=0
        if action == 1: self.request_switch(1-self.direction)

    def tick(self):
        if not self.running: return
        try:
            self.controller_step()
            self.conn.simulationStep()
            self.step_count += 1
            q = self.queues(); self.total_queue += sum(q.values()); self.metric_steps += 1
            ids = self.conn.vehicle.getIDList()
            if self.yellow_left:
                self.yellow_left -= 1
                if self.yellow_left == 0:
                    self.direction = self.next_direction
                    self.conn.trafficlight.setPhase(TLS_ID, 0 if self.direction == 0 else 2)
                    self.green_start = self.conn.simulation.getTime()
                    self.next_direction = None
            now = self.conn.simulation.getTime()
            self.metric_labels["time"].config(text=f"{now:.0f}s")
            self.metric_labels["vehicles"].config(text=str(len(ids)))
            self.metric_labels["queue"].config(text=str(sum(q.values())))
            avg_wait = (sum(self.conn.vehicle.getWaitingTime(vid) for vid in ids) / len(ids)) if ids else 0.0
            self.metric_labels["wait"].config(text=f"{avg_wait:.1f}s")
            phase = self.conn.trafficlight.getPhase(TLS_ID)
            signal = "YELLOW" if phase in (1,3) else ("NORTH–SOUTH GREEN" if phase == 0 else "EAST–WEST GREEN")
            self.signal_label.config(text=f"SIGNAL: {signal}")
            self.render_vehicles(ids)
            if self.conn.simulation.getMinExpectedNumber() == 0:
                self.stop(completed=True); return
        except Exception as exc:
            self.stop(); messagebox.showerror("Simulation error", str(exc)); return
        self.root.after(80, self.tick)

    def sumo_to_canvas(self, x, y, width, height):
        """Convert SUMO metres to pixels with one constant, zoomable scale."""
        scale = min((width - 40) / 600.0, (height - 40) / 600.0) * self.zoom_factor
        left = (width - 600.0 * scale) / 2.0
        top = (height - 600.0 * scale) / 2.0
        px = left + x * scale
        py = top + (600.0 - y) * scale
        return px, py

    def render_vehicles(self, ids):
        c = self.canvas
        c.delete("vehicle")
        w = max(c.winfo_width(), 700)
        h = max(c.winfo_height(), 470)
        for vid in ids:
            try:
                x, y = self.conn.vehicle.getPosition(vid)
                px, py = self.sumo_to_canvas(x, y, w, h)
                angle = self.conn.vehicle.getAngle(vid)
                color = "#38bdf8" if angle in range(40, 140) else "#fbbf24"
                _draw_car(c, px, py, angle, color, scale=self.zoom_factor)
            except Exception:
                pass
        self.draw_signals()

    def _safe_widget_config(self, widget_name, **kwargs):
        """Update a page widget only when that widget currently exists."""
        widget = getattr(self, widget_name, None)
        if widget is None:
            return
        try:
            if widget.winfo_exists():
                widget.config(**kwargs)
        except (tk.TclError, AttributeError):
            # The page containing this widget may already have been destroyed.
            pass

    def stop(self, completed=False):
        """Stop SUMO safely, including when called outside the Live Simulation page."""
        self.running = False
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

        self._safe_widget_config("start_btn", state="normal")
        self._safe_widget_config("stop_btn", state="disabled")
        self._safe_widget_config("ns_btn", state="disabled")
        self._safe_widget_config("ew_btn", state="disabled")
        self._safe_widget_config(
            "status",
            text="● COMPLETED" if completed else "● OFFLINE",
            fg="#22c55e" if completed else "#94a3b8",
        )
        self._safe_widget_config(
            "message",
            text="Simulation completed." if completed else "Simulation stopped.",
        )

    def close(self):
        # Stop either workspace safely before closing the application.
        workspace = getattr(self, "_ai_vs_ai_workspace", None)
        if workspace is not None and workspace.running:
            workspace.stop()
        human_workspace = getattr(self, "_human_vs_ai_workspace", None)
        if human_workspace is not None and human_workspace.running:
            human_workspace.stop()
        self.stop()
        try:
            self.root.destroy()
        except tk.TclError:
            pass


if __name__ == "__main__":
    root=tk.Tk()
    app=FlowMindDashboard(root)
    root.mainloop()
