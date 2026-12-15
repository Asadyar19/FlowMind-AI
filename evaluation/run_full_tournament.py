import os
import sys
import csv
import itertools
import statistics
from datetime import datetime

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.chdir(PROJECT_ROOT)

from evaluation.ai_vs_ai import (
    CONTROLLERS,
    RESULTS_DIR,
    SEEDS,
    load_dqn,
    load_ppo,
    evaluate_controller,
)

# --------------------------------------------------
# TOURNAMENT CONFIGURATION
# --------------------------------------------------

CONTROLLER_NAMES = list(CONTROLLERS.values())

CONTROLLER_RUNS_FILE = os.path.join(
    RESULTS_DIR, "tournament_controller_runs.csv"
)
MATCHUP_SEED_FILE = os.path.join(
    RESULTS_DIR, "tournament_matchup_seed_results.csv"
)
MATCHUP_SUMMARY_FILE = os.path.join(
    RESULTS_DIR, "tournament_matchup_summary.csv"
)
CONTROLLER_SUMMARY_FILE = os.path.join(
    RESULTS_DIR, "tournament_controller_summary.csv"
)


# --------------------------------------------------
# CSV HELPER
# --------------------------------------------------

def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No data available to save: {path}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


# --------------------------------------------------
# LOAD REQUIRED MODELS ONCE
# --------------------------------------------------

def load_agents():
    agents = {}

    print("\nLoading trained models...")

    agents["DQN"] = load_dqn()
    agents["PPO"] = load_ppo()

    return agents


# --------------------------------------------------
# RUN EACH CONTROLLER ONCE PER SEED
# --------------------------------------------------

def evaluate_all_controllers(agents):
    results = []

    total_runs = len(CONTROLLER_NAMES) * len(SEEDS)
    run_number = 0

    print("\n" + "=" * 65)
    print("         RUNNING CONTROLLER EVALUATIONS")
    print("=" * 65)
    print(f"Controllers: {', '.join(CONTROLLER_NAMES)}")
    print(f"Seeds: {SEEDS}")
    print(f"Total unique simulations: {total_runs}")
    print(
        "Each controller/seed result will be reused across "
        "the six pairwise matchups."
    )

    for seed in SEEDS:
        print("\n" + "#" * 65)
        print(f"                    SEED {seed}")
        print("#" * 65)

        for controller in CONTROLLER_NAMES:
            run_number += 1
            print(
                f"\n[{run_number}/{total_runs}] "
                f"Evaluating {controller} | Seed {seed}"
            )

            result = evaluate_controller(
                controller,
                seed,
                agents,
            )

            results.append(result)

            print(
                f"Completed: {controller} | Seed {seed} | "
                f"Waiting={result['Average Waiting Time']:.4f}s | "
                f"Queue={result['Average Queue Length']:.4f} | "
                f"Arrived={result['Vehicles Arrived']}"
            )

            if result["Vehicles Arrived"] != 1200:
                print(
                    "WARNING: Expected 1200 arrived vehicles, "
                    f"but {controller} on seed {seed} recorded "
                    f"{result['Vehicles Arrived']}."
                )

    return results


# --------------------------------------------------
# BUILD ALL SIX PAIRWISE MATCHUPS
# --------------------------------------------------

def build_matchup_results(controller_runs):
    lookup = {
        (row["Controller"], row["Seed"]): row
        for row in controller_runs
    }

    seed_rows = []
    matchup_summaries = []

    matchups = list(itertools.combinations(CONTROLLER_NAMES, 2))

    print("\n" + "=" * 65)
    print("             PAIRWISE MATCHUP ANALYSIS")
    print("=" * 65)

    for matchup_number, (first, second) in enumerate(matchups, start=1):
        first_rows = []
        second_rows = []

        print(f"\n{matchup_number}/6: {first} vs {second}")

        for seed in SEEDS:
            first_result = lookup[(first, seed)]
            second_result = lookup[(second, seed)]

            first_wait = float(first_result["Average Waiting Time"])
            second_wait = float(second_result["Average Waiting Time"])

            if first_wait < second_wait:
                winner = first
                losing_wait = second_wait
                winning_wait = first_wait
            elif second_wait < first_wait:
                winner = second
                losing_wait = first_wait
                winning_wait = second_wait
            else:
                winner = "Tie"
                losing_wait = 0.0
                winning_wait = 0.0

            if winner == "Tie" or losing_wait <= 0:
                improvement = 0.0
            else:
                improvement = (
                    (losing_wait - winning_wait) / losing_wait
                ) * 100.0

            seed_row = {
                "Matchup": f"{first} vs {second}",
                "Seed": seed,
                "Controller 1": first,
                "Controller 2": second,
                "Controller 1 Waiting Time": round(first_wait, 4),
                "Controller 2 Waiting Time": round(second_wait, 4),
                "Controller 1 Queue Length": round(
                    float(first_result["Average Queue Length"]), 4
                ),
                "Controller 2 Queue Length": round(
                    float(second_result["Average Queue Length"]), 4
                ),
                "Controller 1 Vehicles Arrived": first_result["Vehicles Arrived"],
                "Controller 2 Vehicles Arrived": second_result["Vehicles Arrived"],
                "Winner": winner,
                "Improvement Achieved By": winner,
                "Waiting Time Improvement (%)": round(improvement, 2),
            }

            seed_rows.append(seed_row)
            first_rows.append(first_result)
            second_rows.append(second_result)

            print(
                f"  Seed {seed}: {winner} | "
                f"waiting improvement {improvement:.2f}%"
            )

        first_mean_wait = statistics.mean(
            float(row["Average Waiting Time"]) for row in first_rows
        )
        second_mean_wait = statistics.mean(
            float(row["Average Waiting Time"]) for row in second_rows
        )

        first_mean_queue = statistics.mean(
            float(row["Average Queue Length"]) for row in first_rows
        )
        second_mean_queue = statistics.mean(
            float(row["Average Queue Length"]) for row in second_rows
        )

        first_mean_arrived = statistics.mean(
            float(row["Vehicles Arrived"]) for row in first_rows
        )
        second_mean_arrived = statistics.mean(
            float(row["Vehicles Arrived"]) for row in second_rows
        )

        if first_mean_wait < second_mean_wait:
            overall_winner = first
            losing_wait = second_mean_wait
            winning_wait = first_mean_wait
        elif second_mean_wait < first_mean_wait:
            overall_winner = second
            losing_wait = first_mean_wait
            winning_wait = second_mean_wait
        else:
            overall_winner = "Tie"
            losing_wait = 0.0
            winning_wait = 0.0

        if overall_winner == "Tie" or losing_wait <= 0:
            overall_improvement = 0.0
        else:
            overall_improvement = (
                (losing_wait - winning_wait) / losing_wait
            ) * 100.0

        matchup_summaries.append({
            "Matchup": f"{first} vs {second}",
            "Controller 1": first,
            "Controller 2": second,
            "Seeds Evaluated": len(SEEDS),
            "Controller 1 Mean Waiting Time": round(first_mean_wait, 4),
            "Controller 2 Mean Waiting Time": round(second_mean_wait, 4),
            "Controller 1 Mean Queue Length": round(first_mean_queue, 4),
            "Controller 2 Mean Queue Length": round(second_mean_queue, 4),
            "Controller 1 Mean Vehicles Arrived": round(first_mean_arrived, 2),
            "Controller 2 Mean Vehicles Arrived": round(second_mean_arrived, 2),
            "Overall Winner": overall_winner,
            "Waiting Time Improvement (%)": round(overall_improvement, 2),
        })

    return seed_rows, matchup_summaries


# --------------------------------------------------
# OVERALL CONTROLLER SUMMARY
# --------------------------------------------------

def build_controller_summary(controller_runs):
    rows = []

    for controller in CONTROLLER_NAMES:
        controller_rows = [
            row for row in controller_runs
            if row["Controller"] == controller
        ]

        waiting_values = [
            float(row["Average Waiting Time"])
            for row in controller_rows
        ]
        queue_values = [
            float(row["Average Queue Length"])
            for row in controller_rows
        ]
        arrived_values = [
            float(row["Vehicles Arrived"])
            for row in controller_rows
        ]

        rows.append({
            "Controller": controller,
            "Seeds Evaluated": len(controller_rows),
            "Mean Waiting Time": round(statistics.mean(waiting_values), 4),
            "Waiting Time Std Dev": round(
                statistics.pstdev(waiting_values), 4
            ),
            "Mean Queue Length": round(statistics.mean(queue_values), 4),
            "Queue Length Std Dev": round(
                statistics.pstdev(queue_values), 4
            ),
            "Mean Vehicles Arrived": round(
                statistics.mean(arrived_values), 2
            ),
        })

    rows.sort(key=lambda row: row["Mean Waiting Time"])

    for rank, row in enumerate(rows, start=1):
        row["Rank by Waiting Time"] = rank

    return rows


# --------------------------------------------------
# PRINT FINAL REPORT
# --------------------------------------------------

def print_final_report(controller_summary, matchup_summary):
    print("\n" + "=" * 75)
    print("                    FLOWMIND AI TOURNAMENT")
    print("=" * 75)

    print("\nCONTROLLER PERFORMANCE (LOWER IS BETTER)")
    print("-" * 75)

    for row in controller_summary:
        print(
            f"{row['Rank by Waiting Time']}. {row['Controller']:<12} "
            f"| Waiting: {row['Mean Waiting Time']:>7.4f}s "
            f"| Queue: {row['Mean Queue Length']:>7.4f} "
            f"| Arrived: {row['Mean Vehicles Arrived']:.0f}"
        )

    print("\nPAIRWISE MATCHUP RESULTS")
    print("-" * 75)

    for row in matchup_summary:
        print(
            f"{row['Matchup']:<25} "
            f"| Winner: {row['Overall Winner']:<12} "
            f"| Improvement: "
            f"{row['Waiting Time Improvement (%)']:>6.2f}%"
        )

    print("\nNote: Results are from the configured SUMO simulation and seeds.")
    print("They do not establish real-world traffic performance or statistical significance.")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 75)
    print("             FLOWMIND AI - FULL AI VS AI TOURNAMENT")
    print("=" * 75)
    print(f"Controllers: {len(CONTROLLER_NAMES)}")
    print(f"Unique matchups: {len(list(itertools.combinations(CONTROLLER_NAMES, 2)))}")
    print(f"Seeds per controller: {len(SEEDS)}")
    print(f"Unique simulations to run: {len(CONTROLLER_NAMES) * len(SEEDS)}")
    print(
        "\nThis tournament runs each controller once per seed, then "
        "reuses those results for every pairwise comparison."
    )
    print("Existing ai_vs_ai_runs.csv and ai_vs_ai_summary.csv will not be overwritten.")

    confirmation = input(
        "\nStart the full tournament? Type YES to continue: "
    ).strip()

    if confirmation != "YES":
        print("Tournament cancelled. No simulations were started.")
        return

    started_at = datetime.now()

    agents = load_agents()
    controller_runs = evaluate_all_controllers(agents)

    matchup_seed_rows, matchup_summaries = build_matchup_results(
        controller_runs
    )

    controller_summary = build_controller_summary(controller_runs)

    save_csv(CONTROLLER_RUNS_FILE, controller_runs)
    save_csv(MATCHUP_SEED_FILE, matchup_seed_rows)
    save_csv(MATCHUP_SUMMARY_FILE, matchup_summaries)
    save_csv(CONTROLLER_SUMMARY_FILE, controller_summary)

    print_final_report(controller_summary, matchup_summaries)

    elapsed = datetime.now() - started_at

    print("\n" + "=" * 75)
    print("TOURNAMENT COMPLETED SUCCESSFULLY")
    print(f"Elapsed time: {elapsed}")
    print("=" * 75)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nTOURNAMENT ERROR:")
        print(error)
        raise
