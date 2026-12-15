import os
import sys
import csv
import tkinter as tk
from tkinter import ttk, messagebox
import xml.etree.ElementTree as ET

# ------------------------------------------------------------
# FLOWMIND AI - HUMAN VS AI
# Mouse-controlled human signal + selectable AI opponent.
# Existing trained models and evaluation files are not changed.
# ------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import torch
import traci

from simulation.dqn_environment import DQNEnvironment
from controllers.rule_based import RuleBasedController
from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "human_vs_ai_results.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "human_vs_ai_summary.csv")

MIN_GREEN = 10
MAX_GREEN = 42
YELLOW_DURATION = 3
TLS_ID = "A0"

CONTROLLERS = ["Fixed-time", "Rule-based", "DQN", "PPO"]


def read_tripinfo(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"SUMO tripinfo file was not created: {path}")

    root = ET.parse(path).getroot()
    trips = root.findall("tripinfo")
    waits = [float(item.get("waitingTime", 0)) for item in trips]

    average_wait = sum(waits) / len(waits) if waits else 0.0
    return round(average_wait, 4), len(trips)


def load_dqn():
    path = os.path.join(RESULTS_DIR, "dqn_model.pth")
    if not os.path.exists(path):
        raise FileNotFoundError(f"DQN model not found: {path}")

    agent = DQNAgent(state_size=6, action_size=2)
    checkpoint = torch.load(path, map_location=agent.device)
    agent.policy_network.load_state_dict(checkpoint)
    agent.policy_network.eval()
    agent.epsilon = 0.0
    return agent


def load_ppo():
    path = os.path.join(RESULTS_DIR, "ppo_actor.pth")
    if not os.path.exists(path):
        raise FileNotFoundError(f"PPO actor model not found: {path}")

    agent = PPOAgent(state_size=6, action_size=2)
    checkpoint = torch.load(path, map_location=agent.device)
    agent.actor.load_state_dict(checkpoint)
    agent.actor.eval()
    return agent


def choose_ppo_action(agent, state):
    elapsed = float(state[5]) * MAX_GREEN

    if elapsed < MIN_GREEN:
        return 0
    if elapsed >= MAX_GREEN:
        return 1

    tensor = torch.as_tensor(
        state, dtype=torch.float32, device=agent.device
    )
    with torch.no_grad():
        return int(torch.argmax(agent.actor(tensor)).item())


class HumanVsAIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("FlowMind AI | Human vs AI")
        self.root.geometry("650x650")
        self.root.minsize(600, 600)
        self.root.configure(bg="#101827")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.env = None
        self.mode = "idle"
        self.seed = 1
        self.ai_name = "PPO"
        self.ai_agent = None
        self.rule_controller = None
        self.pending_direction = None
        self.human_result = None
        self.ai_result = None
        self.tripinfo_path = None
        self.ai_decisions = 0
        self.ai_sim_seconds = 0
        self.closed = False

        self.build_ui()

    def build_ui(self):
        title = tk.Label(
            self.root, text="FLOWMIND AI",
            font=("Segoe UI", 23, "bold"),
            fg="#62d6ff", bg="#101827"
        )
        title.pack(pady=(18, 2))

        subtitle = tk.Label(
            self.root, text="HUMAN VS AI TRAFFIC CONTROL",
            font=("Segoe UI", 10, "bold"),
            fg="#c5d2e3", bg="#101827"
        )
        subtitle.pack(pady=(0, 16))

        setup = tk.Frame(self.root, bg="#1c293b", padx=16, pady=14)
        setup.pack(fill="x", padx=22)

        tk.Label(
            setup, text="AI opponent",
            font=("Segoe UI", 10, "bold"),
            fg="white", bg="#1c293b"
        ).grid(row=0, column=0, sticky="w", padx=(0, 12), pady=5)

        self.ai_var = tk.StringVar(value="PPO")
        self.ai_select = ttk.Combobox(
            setup, textvariable=self.ai_var,
            values=CONTROLLERS, state="readonly", width=18
        )
        self.ai_select.grid(row=0, column=1, sticky="w", pady=5)

        tk.Label(
            setup, text="Traffic seed",
            font=("Segoe UI", 10, "bold"),
            fg="white", bg="#1c293b"
        ).grid(row=1, column=0, sticky="w", padx=(0, 12), pady=5)

        self.seed_var = tk.StringVar(value="1")
        self.seed_entry = ttk.Entry(setup, textvariable=self.seed_var, width=21)
        self.seed_entry.grid(row=1, column=1, sticky="w", pady=5)

        self.start_button = tk.Button(
            setup, text="START HUMAN RUN",
            command=self.start_human_run,
            font=("Segoe UI", 10, "bold"),
            bg="#147dbe", fg="white",
            activebackground="#2399df",
            activeforeground="white",
            relief="flat", padx=15, pady=9, cursor="hand2"
        )
        self.start_button.grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(12, 2)
        )

        signal_frame = tk.Frame(
            self.root, bg="#1c293b", padx=18, pady=15
        )
        signal_frame.pack(fill="x", padx=22, pady=15)

        tk.Label(
            signal_frame, text="YOUR SIGNAL CONTROLS",
            font=("Segoe UI", 11, "bold"),
            fg="white", bg="#1c293b"
        ).pack(pady=(0, 10))

        buttons = tk.Frame(signal_frame, bg="#1c293b")
        buttons.pack(fill="x")

        self.ns_button = tk.Button(
            buttons, text="NORTH – SOUTH\nSET GREEN",
            command=lambda: self.request_direction(0),
            font=("Segoe UI", 11, "bold"),
            bg="#267b56", fg="white",
            activebackground="#31966b", activeforeground="white",
            relief="flat", padx=12, pady=18,
            cursor="hand2", state="disabled"
        )
        self.ns_button.pack(side="left", expand=True, fill="x", padx=(0, 7))

        self.ew_button = tk.Button(
            buttons, text="EAST – WEST\nSET GREEN",
            command=lambda: self.request_direction(1),
            font=("Segoe UI", 11, "bold"),
            bg="#267b56", fg="white",
            activebackground="#31966b", activeforeground="white",
            relief="flat", padx=12, pady=18,
            cursor="hand2", state="disabled"
        )
        self.ew_button.pack(side="left", expand=True, fill="x", padx=(7, 0))

        self.signal_label = tk.Label(
            signal_frame, text="Signal: Waiting to start",
            font=("Segoe UI", 12, "bold"),
            fg="#ffd166", bg="#1c293b"
        )
        self.signal_label.pack(pady=(12, 2))

        self.timer_label = tk.Label(
            signal_frame, text="Green elapsed: —",
            font=("Segoe UI", 10),
            fg="#c5d2e3", bg="#1c293b"
        )
        self.timer_label.pack()

        status_frame = tk.Frame(self.root, bg="#1c293b", padx=16, pady=12)
        status_frame.pack(fill="both", expand=True, padx=22, pady=(0, 15))

        tk.Label(
            status_frame, text="SIMULATION STATUS",
            font=("Segoe UI", 10, "bold"),
            fg="white", bg="#1c293b"
        ).pack(anchor="w")

        self.status_label = tk.Label(
            status_frame,
            text="Choose an AI opponent and start the human run.\n"
                 "SUMO-GUI will open in a separate window.",
            font=("Segoe UI", 10),
            fg="#c5d2e3", bg="#1c293b",
            justify="left", wraplength=560
        )
        self.status_label.pack(anchor="w", pady=(8, 10))

        self.progress = ttk.Progressbar(
            status_frame, mode="indeterminate", length=500
        )
        self.progress.pack(fill="x", pady=(0, 10))

        self.results_label = tk.Label(
            status_frame, text="Results will appear here.",
            font=("Consolas", 9),
            fg="#8fe3c0", bg="#1c293b",
            justify="left", anchor="w"
        )
        self.results_label.pack(fill="x", anchor="w")

        footer = tk.Label(
            self.root,
            text="Human and AI runs use the same seed and traffic demand.",
            font=("Segoe UI", 8),
            fg="#8091a8", bg="#101827"
        )
        footer.pack(pady=(0, 10))

    def set_status(self, text):
        self.status_label.config(text=text)

    def start_human_run(self):
        if self.mode != "idle":
            return

        try:
            seed = int(self.seed_var.get().strip())
            if seed < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid seed", "Enter a non-negative integer seed.")
            return

        self.seed = seed
        self.ai_name = self.ai_var.get()

        try:
            self.ai_agent = None
            if self.ai_name == "DQN":
                self.ai_agent = load_dqn()
            elif self.ai_name == "PPO":
                self.ai_agent = load_ppo()
        except Exception as error:
            messagebox.showerror("Model loading error", str(error))
            return

        self.start_button.config(state="disabled")
        self.ai_select.config(state="disabled")
        self.seed_entry.config(state="disabled")
        self.ns_button.config(state="normal")
        self.ew_button.config(state="normal")
        self.mode = "human"
        self.pending_direction = None
        self.human_result = None
        self.ai_result = None

        self.set_status(
            "HUMAN RUN: Click North–South or East–West to request that "
            "direction's green. Requests are accepted after the 10-second "
            "minimum green. A switch includes a 3-second yellow transition. "
            "At 42 seconds, the signal switches automatically."
        )
        self.progress.start(10)

        self.start_simulation("human")
        self.root.after(150, self.tick)

    def start_simulation(self, label):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        self.tripinfo_path = os.path.join(
            RESULTS_DIR, f"human_vs_ai_{label}_seed_{self.seed}.xml"
        )

        self.env = DQNEnvironment(seed=self.seed)
        # Use the visual SUMO interface for both runs.
        self.env.sumo_command[0] = "sumo-gui"
        # Close the SUMO-GUI process automatically when this run ends.
        # Without this flag, traci.close() can wait indefinitely for the
        # GUI window to exit, freezing Tkinter during end-of-run cleanup.
        self.env.sumo_command.extend([
            "--quit-on-end",
            "--tripinfo-output", self.tripinfo_path
        ])

        self.env.reset()
        self.rule_controller = None
        self.ai_decisions = 0
        self.ai_sim_seconds = 0

        if label == "ai" and self.ai_name == "Rule-based":
            self.rule_controller = RuleBasedController()
            self.rule_controller.start()

    def request_direction(self, direction):
        if self.mode != "human" or self.env is None:
            return

        elapsed = (
            traci.simulation.getTime() - self.env.green_start_time
        )

        if elapsed < MIN_GREEN:
            remaining = max(0, int(MIN_GREEN - elapsed))
            self.set_status(
                f"Please wait {remaining} more simulated seconds. "
                f"Minimum green time is {MIN_GREEN} seconds."
            )
            return

        if direction == self.env.current_direction:
            self.pending_direction = None
            self.set_status("That direction is already green.")
            return

        self.pending_direction = direction
        self.set_status(
            "Switch requested. The signal will change through the "
            "3-second yellow phase."
        )

    def tick(self):
        if self.closed or self.env is None or self.mode not in ("human", "ai"):
            return

        try:
            if self.mode == "human":
                self.tick_human()
            else:
                self.tick_ai()
        except Exception as error:
            self.stop_simulation()
            self.progress.stop()
            messagebox.showerror("Simulation error", str(error))
            self.reset_controls()

    def tick_human(self):
        state = self.env.get_state()
        elapsed = float(state[5]) * MAX_GREEN

        action = 0
        if self.pending_direction is not None:
            if self.pending_direction != self.env.current_direction:
                action = 1
            self.pending_direction = None

        _, _, done, duration, _ = self.env.step(action)
        self.ai_sim_seconds += duration

        self.update_signal_display()

        if done:
            self.finish_human_run()
            return

        self.root.after(100, self.tick)

    def tick_ai(self):
        done_before = traci.simulation.getMinExpectedNumber() == 0
        if done_before:
            self.finish_ai_run()
            return

        if self.ai_name in ("DQN", "PPO"):
            state = self.env.get_state()
            if self.ai_name == "DQN":
                action = self.ai_agent.choose_action(state)
            else:
                action = choose_ppo_action(self.ai_agent, state)

            _, _, done, duration, _ = self.env.step(action)
            self.ai_decisions += 1
            self.ai_sim_seconds += duration
        else:
            # Fixed-time follows the SUMO traffic-light program.
            # Rule-based uses the existing project controller.
            traci.simulationStep()
            self.env.collect_metrics()
            self.ai_sim_seconds += 1

            if self.rule_controller is not None:
                self.rule_controller.update()

            done = traci.simulation.getMinExpectedNumber() == 0

        self.update_signal_display()

        if done:
            self.finish_ai_run()
            return

        self.root.after(100, self.tick)

    def update_signal_display(self):
        if self.env is None or not traci.isLoaded():
            return

        current_time = traci.simulation.getTime()
        elapsed = current_time - self.env.green_start_time
        direction = (
            "NORTH–SOUTH" if self.env.current_direction == 0
            else "EAST–WEST"
        )

        phase = traci.trafficlight.getPhase(TLS_ID)
        if phase in (1, 3):
            self.signal_label.config(text="Signal: YELLOW — transition")
        else:
            self.signal_label.config(text=f"Signal: {direction} GREEN")

        self.timer_label.config(
            text=f"Green elapsed: {elapsed:.0f}s / {MAX_GREEN}s"
        )

    def collect_final_result(self, controller_name, average_queue, simulation_seconds):
        # Read tripinfo only after traci.close(), which flushes SUMO's output.
        average_wait, arrived = read_tripinfo(self.tripinfo_path)

        return {
            "Controller": controller_name,
            "Seed": self.seed,
            "Average Waiting Time": round(average_wait, 4),
            "Average Queue Length": round(average_queue, 4),
            "Vehicles Arrived": arrived,
            "Simulation Seconds": simulation_seconds,
        }

    def finish_human_run(self):
        average_queue = self.env.get_average_queue_length()
        simulation_seconds = self.ai_sim_seconds
        self.stop_simulation()
        self.human_result = self.collect_final_result(
            "Human", average_queue, simulation_seconds
        )

        self.ns_button.config(state="disabled")
        self.ew_button.config(state="disabled")
        self.set_status(
            "Human run completed. Starting the selected AI opponent "
            "with the same traffic seed and demand..."
        )
        self.mode = "starting_ai"
        self.root.after(1200, self.begin_ai_run)

    def begin_ai_run(self):
        if self.closed:
            return
        try:
            self.mode = "ai"
            self.set_status(
                f"AI RUN: {self.ai_name} is now controlling the signal. "
                "Watch the SUMO-GUI window."
            )
            self.start_simulation("ai")
            self.root.after(150, self.tick)
        except Exception as error:
            self.progress.stop()
            messagebox.showerror("AI run error", str(error))
            self.reset_controls()

    def finish_ai_run(self):
        average_queue = self.env.get_average_queue_length()
        simulation_seconds = self.ai_sim_seconds
        self.stop_simulation()
        self.ai_result = self.collect_final_result(
            self.ai_name, average_queue, simulation_seconds
        )
        self.progress.stop()
        self.save_comparison()
        self.show_comparison()
        self.reset_controls()

    def stop_simulation(self):
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                try:
                    if traci.isLoaded():
                        traci.close()
                except Exception:
                    pass
            self.env = None

    def save_comparison(self):
        rows = [self.human_result, self.ai_result]
        os.makedirs(RESULTS_DIR, exist_ok=True)

        with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        human_wait = self.human_result["Average Waiting Time"]
        ai_wait = self.ai_result["Average Waiting Time"]

        if human_wait < ai_wait:
            winner = "Human"
            improvement = (
                (ai_wait - human_wait) / ai_wait * 100
                if ai_wait > 0 else 0
            )
        elif ai_wait < human_wait:
            winner = self.ai_name
            improvement = (
                (human_wait - ai_wait) / human_wait * 100
                if human_wait > 0 else 0
            )
        else:
            winner = "Tie"
            improvement = 0.0

        summary = {
            "Human Waiting Time": human_wait,
            "AI Controller": self.ai_name,
            "AI Waiting Time": ai_wait,
            "Human Queue Length": self.human_result["Average Queue Length"],
            "AI Queue Length": self.ai_result["Average Queue Length"],
            "Human Vehicles Arrived": self.human_result["Vehicles Arrived"],
            "AI Vehicles Arrived": self.ai_result["Vehicles Arrived"],
            "Winner (lower waiting time)": winner,
            "Waiting Time Improvement (%)": round(improvement, 2),
            "Seed": self.seed,
        }

        with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary.keys()))
            writer.writeheader()
            writer.writerow(summary)

    def show_comparison(self):
        human = self.human_result
        ai = self.ai_result

        winner = (
            "Human" if human["Average Waiting Time"] < ai["Average Waiting Time"]
            else self.ai_name if ai["Average Waiting Time"] < human["Average Waiting Time"]
            else "Tie"
        )

        report = (
            f"HUMAN VS AI RESULTS  |  Seed {self.seed}\n\n"
            f"{'METRIC':<25}{'HUMAN':>12}{self.ai_name.upper():>14}\n"
            f"{'-' * 51}\n"
            f"{'Avg waiting (s)':<25}"
            f"{human['Average Waiting Time']:>12.2f}"
            f"{ai['Average Waiting Time']:>14.2f}\n"
            f"{'Avg queue length':<25}"
            f"{human['Average Queue Length']:>12.2f}"
            f"{ai['Average Queue Length']:>14.2f}\n"
            f"{'Vehicles arrived':<25}"
            f"{human['Vehicles Arrived']:>12}"
            f"{ai['Vehicles Arrived']:>14}\n\n"
            f"Winner (lower waiting time): {winner}\n\n"
            f"Saved files:\n{RESULTS_CSV}\n{SUMMARY_CSV}\n\n"
            "Note: this is one simulated run for the selected seed. "
            "Use multiple seeds before drawing broader conclusions."
        )

        self.results_label.config(text=report)
        self.set_status("Both runs completed. Comparison saved successfully.")

    def reset_controls(self):
        self.mode = "idle"
        self.start_button.config(state="normal")
        self.ai_select.config(state="readonly")
        self.seed_entry.config(state="normal")
        self.ns_button.config(state="disabled")
        self.ew_button.config(state="disabled")
        self.progress.stop()

    def on_close(self):
        self.closed = True
        self.stop_simulation()
        self.progress.stop()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = HumanVsAIApp(root)
    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nFLOWMIND HUMAN VS AI ERROR:")
        print(error)
        raise
