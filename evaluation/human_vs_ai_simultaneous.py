import os
import sys
import csv
import tkinter as tk
from tkinter import ttk, messagebox
import xml.etree.ElementTree as ET
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import torch
import traci
import numpy as np

from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent
from simulation.traffic_demand import generate_route_file

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "human_vs_ai_simultaneous_results.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "human_vs_ai_simultaneous_summary.csv")

TLS_ID = "A0"
MIN_GREEN = 10
MAX_GREEN = 42
YELLOW_DURATION = 3
MAX_QUEUE = 50
INCOMING_LANES = {
    "north": "top0A0_0",
    "south": "bottom0A0_0",
    "east": "right0A0_0",
    "west": "left0A0_0",
}
CONTROLLERS = ["Fixed-time", "Rule-based", "DQN", "PPO"]


def read_tripinfo(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"SUMO tripinfo file was not created: {path}")
    trips = ET.parse(path).getroot().findall("tripinfo")
    waits = [float(item.get("waitingTime", 0)) for item in trips]
    return (sum(waits) / len(waits) if waits else 0.0), len(trips)


def load_dqn():
    path = os.path.join(RESULTS_DIR, "dqn_model.pth")
    if not os.path.exists(path):
        raise FileNotFoundError(f"DQN model not found: {path}")
    agent = DQNAgent(state_size=6, action_size=2)
    agent.policy_network.load_state_dict(torch.load(path, map_location=agent.device))
    agent.policy_network.eval()
    agent.epsilon = 0.0
    return agent


def load_ppo():
    path = os.path.join(RESULTS_DIR, "ppo_actor.pth")
    if not os.path.exists(path):
        raise FileNotFoundError(f"PPO actor model not found: {path}")
    agent = PPOAgent(state_size=6, action_size=2)
    agent.actor.load_state_dict(torch.load(path, map_location=agent.device))
    agent.actor.eval()
    return agent


def choose_ppo_action(agent, state):
    elapsed = float(state[5]) * MAX_GREEN
    if elapsed < MIN_GREEN:
        return 0
    if elapsed >= MAX_GREEN:
        return 1
    tensor = torch.as_tensor(state, dtype=torch.float32, device=agent.device)
    with torch.no_grad():
        return int(torch.argmax(agent.actor(tensor)).item())


class SimulationSide:
    """One independently connected SUMO instance and its controller state."""

    def __init__(self, label, controller, seed, tripinfo_path, route_file, agent=None):
        self.label = label
        self.controller = controller
        self.seed = seed
        self.tripinfo_path = tripinfo_path
        self.route_file = route_file
        self.agent = agent
        self.conn = None
        self.active = False
        self.current_direction = 0
        self.green_start_time = 0.0
        self.yellow_remaining = 0
        self.yellow_next_direction = None
        self.pending_direction = None
        self.rule_state = "green"
        self.rule_end_time = 0.0
        self.rule_green_phase = 0
        self.total_queue = 0.0
        self.metric_steps = 0
        self.decisions = 0
        self.last_phase = 0
        self.final_time = 0.0

    def start(self):
        command = [
            "sumo-gui",
            "-n", "simulation/intersection.net.xml",
            "-r", self.route_file,
            "--seed", str(self.seed),
            "--step-length", "1",
            "--start",
            "--quit-on-end",
            "--tripinfo-output", self.tripinfo_path,
        ]
        traci.start(command, label=self.label, doSwitch=False)
        self.conn = traci.getConnection(self.label)
        self.active = True
        self.conn.trafficlight.setPhase(TLS_ID, 0)
        self.current_direction = 0
        self.green_start_time = self.conn.simulation.getTime()
        self.last_phase = 0

        if self.controller == "Rule-based":
            self._rule_choose_and_set_green()
        elif self.controller in ("DQN", "PPO"):
            self.conn.trafficlight.setPhase(TLS_ID, 0)

    def time(self):
        return self.conn.simulation.getTime() if self.active else None

    def get_queues(self):
        return {
            direction: self.conn.lane.getLastStepHaltingNumber(lane)
            for direction, lane in INCOMING_LANES.items()
        }

    def collect_metrics(self):
        self.total_queue += sum(self.get_queues().values())
        self.metric_steps += 1

        

    def average_queue(self):
        return self.total_queue / self.metric_steps if self.metric_steps else 0.0

    def get_state(self):
        queues = self.get_queues()
        elapsed = self.conn.simulation.getTime() - self.green_start_time
        normalized = [
            queues["north"] / (queues["north"] + MAX_QUEUE),
            queues["south"] / (queues["south"] + MAX_QUEUE),
            queues["east"] / (queues["east"] + MAX_QUEUE),
            queues["west"] / (queues["west"] + MAX_QUEUE),
        ]
        return np.array(
            [*normalized, self.current_direction, min(elapsed / MAX_GREEN, 1.0)],
            dtype=np.float32,
        )

    def begin_switch(self, next_direction):
        if self.yellow_remaining or next_direction == self.current_direction:
            return
        yellow_phase = 1 if self.current_direction == 0 else 3
        self.conn.trafficlight.setPhase(TLS_ID, yellow_phase)
        self.conn.trafficlight.setPhaseDuration(TLS_ID, YELLOW_DURATION)
        self.yellow_remaining = YELLOW_DURATION
        self.yellow_next_direction = next_direction

    def _rule_choose_and_set_green(self):
        queues = self.get_queues()
        ns = queues["north"] + queues["south"]
        ew = queues["east"] + queues["west"]
        if ns > ew:
            phase, difference = 0, ns - ew
        elif ew > ns:
            phase, difference = 2, ew - ns
        else:
            phase, difference = (2 if self.rule_green_phase == 0 else 0), 0
        duration = min(MAX_GREEN, MIN_GREEN + difference * 2)
        self.conn.trafficlight.setPhase(TLS_ID, phase)
        self.conn.trafficlight.setPhaseDuration(TLS_ID, duration)
        self.rule_state = "green"
        self.rule_green_phase = phase
        self.current_direction = 0 if phase == 0 else 1
        self.green_start_time = self.conn.simulation.getTime()
        self.rule_end_time = self.green_start_time + duration

    def before_step(self):
        if not self.active:
            return

        now = self.conn.simulation.getTime()

        if self.controller == "Fixed-time":
            return  # Use the network's existing 42/3/42/3 signal program.

        if self.yellow_remaining:
            return

        if self.controller == "Rule-based":
            if now >= self.rule_end_time:
                if self.rule_state == "green":
                    phase = 1 if self.rule_green_phase == 0 else 3
                    self.conn.trafficlight.setPhase(TLS_ID, phase)
                    self.conn.trafficlight.setPhaseDuration(TLS_ID, YELLOW_DURATION)
                    self.rule_state = "yellow"
                    self.rule_end_time = now + YELLOW_DURATION
                else:
                    self._rule_choose_and_set_green()
            return

        elapsed = now - self.green_start_time
        if self.controller == "Human":
            requested = self.pending_direction
            if requested is not None and elapsed >= MIN_GREEN:
                self.pending_direction = None
                if requested != self.current_direction:
                    self.begin_switch(requested)
            elif elapsed >= MAX_GREEN:
                self.begin_switch(1 - self.current_direction)
            return

        if self.controller == "DQN":
            action = self.agent.choose_action(self.get_state())
        elif self.controller == "PPO":
            action = choose_ppo_action(self.agent, self.get_state())
        else:
            return

        self.decisions += 1
        if elapsed >= MAX_GREEN:
            action = 1
        elif elapsed < MIN_GREEN:
            action = 0
        if action == 1:
            self.begin_switch(1 - self.current_direction)

    def step_once(self):
        if not self.active:
            return
        self.conn.simulationStep()
        self.collect_metrics()

        if self.yellow_remaining:
            self.yellow_remaining -= 1
            if self.yellow_remaining == 0:
                if self.conn.simulation.getMinExpectedNumber() > 0:
                    self.current_direction = self.yellow_next_direction
                    green_phase = 0 if self.current_direction == 0 else 2
                    self.conn.trafficlight.setPhase(TLS_ID, green_phase)
                    self.green_start_time = self.conn.simulation.getTime()
                self.yellow_next_direction = None

        if self.conn.simulation.getMinExpectedNumber() == 0:
            self.finish()

    def finish(self, wait=True):
        if not self.active:
            return
        self.final_time = self.conn.simulation.getTime()
        self.active = False
        try:
            self.conn.close(wait=wait)
        except Exception as error:
            print(f"Warning while closing {self.label}: {error}")
        finally:
            self.conn = None

    def close(self):
        if self.active:
            self.finish(wait=False)


class SimultaneousHumanVsAI:
    def __init__(self, root):
        self.root = root
        self.root.title("FlowMind AI | Simultaneous Human vs AI")
        self.root.geometry("720x690")
        self.root.minsize(650, 620)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.mode = "idle"
        self.seed = 1
        self.ai_name = "PPO"
        self.ai_agent = None
        self.human = None
        self.ai = None
        self.closed = False
        self.run_stamp = None
        self.run_results = {}
        self.build_ui()

    def build_ui(self):
        tk.Label(self.root, text="FLOWMIND AI", font=("Segoe UI", 23, "bold")).pack(pady=(16, 2))
        tk.Label(self.root, text="SIMULTANEOUS HUMAN VS AI", font=("Segoe UI", 10, "bold")).pack(pady=(0, 14))

        setup = ttk.Frame(self.root, padding=12)
        setup.pack(fill="x", padx=20)
        ttk.Label(setup, text="AI opponent").grid(row=0, column=0, sticky="w", padx=6, pady=5)
        self.ai_var = tk.StringVar(value="PPO")
        self.ai_select = ttk.Combobox(setup, textvariable=self.ai_var, values=CONTROLLERS, state="readonly", width=18)
        self.ai_select.grid(row=0, column=1, sticky="w", pady=5)
        ttk.Label(setup, text="Traffic seed").grid(row=1, column=0, sticky="w", padx=6, pady=5)
        self.seed_var = tk.StringVar(value="1")
        self.seed_entry = ttk.Entry(setup, textvariable=self.seed_var, width=21)
        self.seed_entry.grid(row=1, column=1, sticky="w", pady=5)
        ttk.Label(setup, text="Total vehicles").grid(row=2, column=0, sticky="w", padx=6, pady=5)
        self.vehicle_var = tk.StringVar(value="1200")
        self.vehicle_entry = ttk.Entry(setup, textvariable=self.vehicle_var, width=21)
        self.vehicle_entry.grid(row=2, column=1, sticky="w", pady=5)
        self.start_button = ttk.Button(setup, text="START BOTH SIMULATIONS", command=self.start)
        self.start_button.grid(row=3, column=0, columnspan=2, sticky="ew", padx=6, pady=(12, 4))

        human_frame = ttk.LabelFrame(self.root, text="HUMAN CONTROL — SUMO WINDOW 1", padding=12)
        human_frame.pack(fill="x", padx=20, pady=10)
        self.ns_button = ttk.Button(human_frame, text="NORTH–SOUTH GREEN", command=lambda: self.request_direction(0), state="disabled")
        self.ns_button.pack(side="left", expand=True, fill="x", padx=5)
        self.ew_button = ttk.Button(human_frame, text="EAST–WEST GREEN", command=lambda: self.request_direction(1), state="disabled")
        self.ew_button.pack(side="left", expand=True, fill="x", padx=5)

        status = ttk.LabelFrame(self.root, text="LIVE SIMULATION STATUS", padding=12)
        status.pack(fill="x", padx=20, pady=5)
        self.human_status = ttk.Label(status, text="Human: waiting")
        self.human_status.pack(anchor="w", pady=3)
        self.ai_status = ttk.Label(status, text="AI: waiting")
        self.ai_status.pack(anchor="w", pady=3)
        self.sync_status = ttk.Label(status, text="Both simulations will start at time 0.")
        self.sync_status.pack(anchor="w", pady=3)
        self.message = ttk.Label(self.root, text="Select an AI opponent and start.", wraplength=660)
        self.message.pack(fill="x", padx=24, pady=8)
        self.results_text = tk.Text(self.root, height=12, width=84, state="disabled", font=("Consolas", 9))
        self.results_text.pack(fill="both", expand=True, padx=20, pady=(4, 15))

    def start(self):
        if self.mode != "idle":
            return
        try:
            seed = int(self.seed_var.get().strip())
            vehicle_count = int(self.vehicle_var.get().strip())
            if seed < 0 or vehicle_count < 1 or vehicle_count > 100000:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid input", "Seed must be non-negative; vehicles must be between 1 and 100000.")
            return

        self.seed = seed
        self.vehicle_count = vehicle_count
        self.ai_name = self.ai_var.get()
        self.run_results = {}
        try:
            if self.ai_name == "DQN":
                self.ai_agent = load_dqn()
            elif self.ai_name == "PPO":
                self.ai_agent = load_ppo()
            else:
                self.ai_agent = None

            os.makedirs(RESULTS_DIR, exist_ok=True)
            self.run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            route_file = os.path.join(RESULTS_DIR, "generated_routes", f"traffic_{vehicle_count}_{self.run_stamp}.rou.xml")
            generate_route_file(vehicle_count, route_file)
            human_path = os.path.join(RESULTS_DIR, f"human_vs_ai_simultaneous_human_seed_{seed}_{self.run_stamp}.xml")
            ai_path = os.path.join(RESULTS_DIR, f"human_vs_ai_simultaneous_ai_seed_{seed}_{self.run_stamp}.xml")
            self.human = SimulationSide("flowmind_human", "Human", seed, human_path, route_file)
            self.ai = SimulationSide("flowmind_ai", self.ai_name, seed, ai_path, route_file, self.ai_agent)
            self.human.start()
            self.ai.start()
        except Exception as error:
            self.cleanup()
            messagebox.showerror("Startup error", str(error))
            return

        self.mode = "running"
        self.start_button.config(state="disabled")
        self.ai_select.config(state="disabled")
        self.seed_entry.config(state="disabled")
        self.vehicle_entry.config(state="disabled")
        self.ns_button.config(state="normal")
        self.ew_button.config(state="normal")
        self.message.config(text="Both SUMO-GUI windows are running. Human controls affect only Window 1.")
        self.root.after(100, self.tick)

    def request_direction(self, direction):
        if self.mode != "running" or not self.human or not self.human.active:
            return
        elapsed = self.human.time() - self.human.green_start_time
        if self.human.yellow_remaining:
            self.message.config(text="A yellow transition is already in progress.")
        elif elapsed < MIN_GREEN:
            self.message.config(text=f"Minimum green is {MIN_GREEN}s. Wait {MIN_GREEN - int(elapsed)} more simulated seconds.")
        elif direction == self.human.current_direction:
            self.human.pending_direction = None
            self.message.config(text="That direction is already green.")
        else:
            self.human.pending_direction = direction
            self.message.config(text="Direction change requested; a 3-second yellow transition will occur.")

    def side_status(self, side, name):
        if side is None:
            return f"{name}: not started"
        if not side.active:
            return f"{name}: finished"
        now = side.time()
        if side.yellow_remaining:
            signal = "YELLOW"
        elif side.controller == "Fixed-time":
            phase = side.conn.trafficlight.getPhase(TLS_ID)
            signal = "YELLOW" if phase in (1, 3) else ("NORTH–SOUTH GREEN" if phase == 0 else "EAST–WEST GREEN")
        else:
            signal = "NORTH–SOUTH GREEN" if side.current_direction == 0 else "EAST–WEST GREEN"
        elapsed = now - side.green_start_time
        return f"{name}: t={now:.0f}s | {signal} | green elapsed={elapsed:.0f}s"

    def tick(self):
        if self.closed or self.mode != "running":
            return
        try:
            # Prepare controller actions first, then advance each active simulation exactly once.
            self.human.before_step()
            self.ai.before_step()
            human_time_before = self.human.time() if self.human.active else None
            ai_time_before = self.ai.time() if self.ai.active else None
            self.human.step_once()
            self.ai.step_once()

            self.human_status.config(text=self.side_status(self.human, "HUMAN / WINDOW 1"))
            self.ai_status.config(text=self.side_status(self.ai, f"{self.ai_name.upper()} / WINDOW 2"))
            if self.human.active and self.ai.active:
                delta = abs(self.human.time() - self.ai.time())
                self.sync_status.config(text=f"Clock difference: {delta:.0f}s (target: 0s)")
                if delta > 0:
                    raise RuntimeError(f"Simulation clocks drifted by {delta} seconds.")

            if not self.human.active and "Human" not in self.run_results:
                self.run_results["Human"] = self.make_result(self.human)
                self.ns_button.config(state="disabled")
                self.ew_button.config(state="disabled")
            if not self.ai.active and self.ai_name not in self.run_results:
                self.run_results[self.ai_name] = self.make_result(self.ai)

            if not self.human.active and not self.ai.active:
                self.complete()
                return
        except Exception as error:
            self.cleanup()
            self.mode = "idle"
            messagebox.showerror("Simulation error", str(error))
            self.reset_controls()
            return
        self.root.after(100, self.tick)

    def make_result(self, side):
        average_wait, arrived = read_tripinfo(side.tripinfo_path)
        return {
            "Controller": side.controller,
            "Seed": self.seed,
            "Vehicles Requested": self.vehicle_count,
            "Average Waiting Time": round(average_wait, 4),
            "Average Queue Length": round(side.average_queue(), 4),
            "Vehicles Arrived": arrived,
            "Simulation Seconds": round(side.final_time, 2),
        }

    def complete(self):
        human = self.run_results["Human"]
        ai = self.run_results[self.ai_name]
        rows = [human, ai]
        with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        h_wait = human["Average Waiting Time"]
        a_wait = ai["Average Waiting Time"]
        if h_wait < a_wait:
            winner = "Human"
            improvement = (a_wait - h_wait) / a_wait * 100 if a_wait else 0.0
        elif a_wait < h_wait:
            winner = self.ai_name
            improvement = (h_wait - a_wait) / h_wait * 100 if h_wait else 0.0
        else:
            winner, improvement = "Tie", 0.0

        summary = {
            "Human Waiting Time": h_wait,
            "AI Controller": self.ai_name,
            "AI Waiting Time": a_wait,
            "Human Queue Length": human["Average Queue Length"],
            "AI Queue Length": ai["Average Queue Length"],
            "Human Vehicles Arrived": human["Vehicles Arrived"],
            "AI Vehicles Arrived": ai["Vehicles Arrived"],
            "Winner (lower waiting time)": winner,
            "Waiting Time Improvement (%)": round(improvement, 2),
            "Seed": self.seed,
            "Vehicles Requested": self.vehicle_count,
            "Mode": "Simultaneous",
        }
        with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
            writer.writeheader()
            writer.writerow(summary)

        report = (
            f"SIMULTANEOUS HUMAN VS AI — SEED {self.seed}\n\n"
            f"{'METRIC':<25}{'HUMAN':>12}{self.ai_name.upper():>14}\n"
            f"{'-' * 51}\n"
            f"{'Average wait (s)':<25}{h_wait:>12.2f}{a_wait:>14.2f}\n"
            f"{'Average queue':<25}{human['Average Queue Length']:>12.2f}{ai['Average Queue Length']:>14.2f}\n"
            f"{'Vehicles arrived':<25}{human['Vehicles Arrived']:>12}{ai['Vehicles Arrived']:>14}\n"
            f"{'Simulation seconds':<25}{human['Simulation Seconds']:>12.0f}{ai['Simulation Seconds']:>14.0f}\n\n"
            f"Winner by waiting time: {winner}\n"
            f"Results: {RESULTS_CSV}\nSummary: {SUMMARY_CSV}\n"
            "Single-seed result; do not generalize without multi-seed evaluation."
        )
        self.results_widget(report)
        self.message.config(text="Both simulations completed. Simultaneous comparison saved.")
        self.mode = "idle"
        self.reset_controls()

    def results_widget(self, report):
        self.results_text.configure(state="normal")
        self.results_text.delete("1.0", "end")
        self.results_text.insert("1.0", report)
        self.results_text.configure(state="disabled")

    def cleanup(self):
        for side in (self.human, self.ai):
            if side is not None:
                try:
                    side.close()
                except Exception:
                    pass

    def reset_controls(self):
        self.start_button.config(state="normal")
        self.ai_select.config(state="readonly")
        self.seed_entry.config(state="normal")
        self.vehicle_entry.config(state="normal")
        self.ns_button.config(state="disabled")
        self.ew_button.config(state="disabled")

    def on_close(self):
        self.closed = True
        self.cleanup()
        self.root.destroy()


def main():
    root = tk.Tk()
    SimultaneousHumanVsAI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
