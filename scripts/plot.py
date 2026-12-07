import argparse
import os

import matplotlib.pyplot as plt
from mpssba.visualization.data_loader import RunDataLoader
from mpssba.visualization.plotters import (
    plot_deltas,
    plot_learning_curves,
    plot_masses,
    plot_covariance,
    plot_learning_time,
    plot_learning_time_heatmap,
    plot_covariance_by_path_length,
    plot_learning_time_by_path_length,
    plot_tn_structure,
)
from mpssba.tui.plotter_tui import PlotterApp

def format_run_label(run_dir):
    """Format the run label for plotting."""
    run_name = os.path.basename(os.path.normpath(run_dir))

    return run_name[9:].replace("_", " ").upper()

def main():
    parser = argparse.ArgumentParser(description="Unified Plotting for MPS Pipeline")
    parser.add_argument(
        "--runs", nargs="+", help="List of run directories to plot. If omitted, opens the TUI."
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        help="Labels for the runs in the legend (must match the number of runs)",
    )
    parser.add_argument(
        "--plot_types",
        nargs="+",
        choices=["masses", "learning_curves", "deltas", "gradients", "covariance", "learning_time", "learning_time_heatmap", "covariance_path_length", "learning_time_path_length", "tn_structure", "all"],
        default=["all"],
        help="What to plot",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=1e-1,
        help="Error threshold for determining when a correlation is learned",
    )

    args = parser.parse_args()

    if not args.runs:
        app = PlotterApp()
        result = app.run()
        
        if not result or not result.get("runs"):
            raise ValueError("No runs selected in TUI.")
            
        args.runs = result["runs"]
        args.plot_types = result.get("plot_types", ["all"])

    if args.labels and len(args.labels) != len(args.runs):
        raise ValueError("Number of labels must match number of runs.")

    labels = (
        args.labels
        if args.labels
        else [format_run_label(r) for r in args.runs]
    )

    runs = [RunDataLoader(r) for r in args.runs]
    masking_types = set(r.config.training.masking.type for r in runs)

    if masking_types:
        masking_type = masking_types.pop()
    else:
        masking_type = "correlation"
    
    if "all" in args.plot_types:
        plot_types = ["masses", "learning_curves", "deltas", "covariance", "learning_time", "learning_time_heatmap", "covariance_path_length", "learning_time_path_length", "tn_structure"]
    else:
        plot_types = args.plot_types

    if "masses" in plot_types:
        plot_masses(runs, labels, masking_type)

    if "learning_curves" in plot_types:
        plot_learning_curves(runs, labels)

    if "deltas" in plot_types:
        plot_deltas(runs, labels, masking_type)

    if "covariance" in plot_types:
        plot_covariance(runs, labels, masking_type)

    if "learning_time" in plot_types:
        plot_learning_time(runs, labels, args.threshold)
        
    if "learning_time_heatmap" in plot_types:
        plot_learning_time_heatmap(runs, args.threshold)
        
    if "covariance_path_length" in plot_types:
        plot_covariance_by_path_length(runs, labels, masking_type)

    if "learning_time_path_length" in plot_types:
        plot_learning_time_by_path_length(runs, labels, args.threshold)
        
    if "tn_structure" in plot_types:
        plot_tn_structure(runs, labels)

    plt.show()


if __name__ == "__main__":
    main()
