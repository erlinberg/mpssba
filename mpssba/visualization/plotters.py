import os
from math import comb

import matplotlib.pyplot as plt
import pandas as pd
import scienceplots
from mpssba.masks import build_boolean_mask, calculate_correlation_length
from mpssba.visualization.data_loader import BatchedData

plt.style.use(["science"])

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,            
    "image.cmap": "viridis",      
    "axes.spines.top": False,     
    "axes.spines.right": False,   
    "axes.grid": True,            
    "grid.color": "#E0E0E0",      
    "grid.linestyle": "--",       
    "axes.axisbelow": True,       
    "axes.prop_cycle": plt.cycler('color', [
        '#1f77b4', # Blue
        '#ff7f0e', # Orange
        '#2ca02c', # Green
        '#d62728', # Red
        '#9467bd', # Purple
        '#8c564b', # Brown
        '#e377c2', # Pink
        '#7f7f7f', # Gray
        '#bcbd22', # Olive
        '#17becf'  # Cyan
    ]),
    "axes.unicode_minus": False
})

HW_PADDING = 3
CORR_PADDING = 3

MASKING_TYPE_TO_LABEL = {
    "hamming": "Hamming Weight",
    "correlation": "Correlation Length",
    "corr_2body": "Correlation Length (2-body)",
    "corr_2body_lower": "Correlation Length (2-body, lower bound)",
    "corr_2body_exact": "Correlation Length (2-body, exact)",
}


class PlotExportConfig:
    """Configuration for standardized plot exports."""
    HOTKEY = "ctrl+e"
    DPI = 300
    FORMAT = "png"
    BBOX_INCHES = "tight"
    FIG_SIZE = (8, 5)  # Width, Height in inches


def attach_export_hotkey(fig, runs, filename_base):
    def on_key(event):
        if event.key == PlotExportConfig.HOTKEY:
            if len(runs) == 1:
                plot_dir = os.path.join(runs[0].run_dir, "plots")
            else:
                plot_dir = os.path.abspath(os.path.join(runs[0].run_dir, "..", "..", "comparisons"))
            os.makedirs(plot_dir, exist_ok=True)
            filepath = os.path.join(plot_dir, f"{filename_base}.{PlotExportConfig.FORMAT}")
            
            original_size = fig.get_size_inches()
            fig.set_size_inches(PlotExportConfig.FIG_SIZE)
            
            # Temporarily strip " (run_label)" from titles for saving
            old_titles = []
            for ax in fig.axes:
                title = ax.get_title()
                old_titles.append(title)
                if " (" in title and title.endswith(")"):
                    # clean_title = title.rsplit(" (", 1)[0]
                    ax.set_title("")

            legend = ax.get_legend()
            if legend:
                for t in legend.get_texts():
                    current_text = t.get_text()
                    t.set_text(input(f"Enter legend text for '{current_text}' (leave blank to keep): ") or current_text)
            
            try:
                fig.savefig(
                    filepath, 
                    dpi=PlotExportConfig.DPI, 
                    format=PlotExportConfig.FORMAT,
                    bbox_inches=PlotExportConfig.BBOX_INCHES
                )
                print(f"\n[Export Success] Standardized plot saved to: {filepath}")
            except Exception as e:
                print(f"\n[Export Error] Failed to export plot: {e}")
            finally:
                fig.set_size_inches(original_size)
                # Restore titles
                for ax, old_title in zip(fig.axes, old_titles):
                    ax.set_title(old_title)
                fig.canvas.draw_idle()
                
    fig.canvas.mpl_connect("key_press_event", on_key)


def _plot_mean_std(ax, df_mean, df_std, label_prefix=""):
    for col in df_mean.columns:
        if col == "Epoch" or col == "Exact":
            continue

        p = ax.plot(df_mean.index, df_mean[col], label=f"{label_prefix}{col}")
        if df_std is not None and col in df_std:
            ax.fill_between(
                df_mean.index,
                df_mean[col] - df_std[col],
                df_mean[col] + df_std[col],
                alpha=0.2,
                color=p[0].get_color(),
            )


def plot_learning_curves(runs, labels):
    fig, ax = plt.subplots(figsize=(8, 5))

    for run, label in zip(runs, labels):
        batch_data = run.get_learning_curves()
        _plot_mean_std(ax, batch_data.mean, batch_data.std, label_prefix=f"{label} - ")

    ax.set_title("MPS Learning Curves")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    attach_export_hotkey(fig, runs, "learning_curves")
    return fig


def plot_masses(runs, labels, masking_type):
    fig, ax = plt.subplots(figsize=(8, 5))

    if runs:
        batch_data = runs[0].get_masses_data()
        df_mean = batch_data.mean
        df_std = batch_data.std

        if df_std is not None:
            ax.errorbar(
                df_mean.index,
                df_mean["Exact"],
                yerr=df_std["Exact"],
                label="Ideal Distribution",
                color="black",
                linewidth=2,
                marker="o",
                capsize=3,
            )
        else:
            ax.plot(
                df_mean["Exact"].index,
                df_mean["Exact"],
                label="Ideal Distribution",
                color="black",
                marker="o",
            )

    for run, label in zip(runs, labels):
        batch_data = run.get_masses_data()
        df_mean = batch_data.mean
        df_std = batch_data.std

        for col in df_mean.columns:
            if col != "Exact":
                if df_std is not None:
                    ax.errorbar(
                        df_mean.index,
                        df_mean[col],
                        yerr=df_std[col],
                        label=f"{label} - {col}",
                        linestyle="--",
                        marker="x",
                        capsize=3,
                    )
                else:
                    ax.plot(
                        df_mean.index,
                        df_mean[col],
                        label=f"{label} - {col}",
                        linestyle="--",
                        marker="x",
                    )

    ax.set_title("Masses of Fourier Characters")
    ax.set_xlabel(
        MASKING_TYPE_TO_LABEL.get(masking_type, "NO_LABEL_FOUND")
    )
    ax.set_ylabel(r"Mass $M_h(p)$")
    ax.set_yscale("log")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    attach_export_hotkey(fig, runs, f"masses_{masking_type}")
    return fig


def plot_deltas(runs, labels, masking_type):
    for run, label in zip(runs, labels):
        n_qubits = run.config.model.n_qubits
        _, mask_name = build_boolean_mask(run.config, n_qubits)

        try:
            delta_batch = run.get_wht_deltas_history(mask_name)
        except FileNotFoundError:
            print(f"Skipping plot_deltas for {label} - not found.")
            continue

        fig, axis = plt.subplots(figsize=(8, 6))
        df_mean = delta_batch.mean
        df_std = delta_batch.std

        limit = run.config.training.masking.value
        padding = HW_PADDING if masking_type == "hamming" else CORR_PADDING
        
        epochs = df_mean.index.values
        for col in df_mean.columns:
            # col format: "h=1" or "crl=12"
            try:
                val = int(col.split("=")[1])
            except (IndexError, ValueError):
                continue
                
            if val > limit + padding:
                continue
                
            try:
                color = plt.cm.viridis(val / n_qubits)
            except Exception:
                color = None

            p = axis.plot(epochs, df_mean[col], label=col.replace("=", " = "), color=color)
            if df_std is not None:
                axis.fill_between(
                    epochs,
                    df_mean[col] - df_std[col],
                    df_mean[col] + df_std[col],
                    alpha=0.2,
                    color=p[0].get_color(),
                )

        axis.set_title(rf"$\Delta_h$ vs Epoch ({label})")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(r"$\Delta_h$")
        axis.grid(True, linestyle="--", alpha=0.7)
        axis.axhline(0, color="black", linewidth=1)
        axis.legend(
            title=r"Fourier Weight $h$", bbox_to_anchor=(1.05, 1), loc="upper left"
        )
        fig.tight_layout()
        attach_export_hotkey(fig, [run], f"deltas_{masking_type}")


def plot_covariance(runs, labels, masking_type):
    for run, label in zip(runs, labels):
        n_qubits = run.config.model.n_qubits
        _, mask_name = build_boolean_mask(run.config, n_qubits)

        try:
            cov_err_batch = run.get_cov_error_history(mask_name)
        except FileNotFoundError:
            print(
                f"Skipping covariance plot for {label} - Covariance error history not found."
            )
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        df_mean = cov_err_batch.mean

        epochs = df_mean.index.values
        distances = df_mean.columns.values

        # We need a 2D array of shape (len(distances), len(epochs))
        error_matrix = df_mean.values.T

        # --- Figure 1: Relative Error ---
        c = ax.pcolormesh(
            epochs,
            distances,
            error_matrix,
            shading="nearest",
            cmap="RdYlBu_r",
            vmin=0,
            vmax=1,
        )
        fig.colorbar(c, ax=ax, label="Mean Relative Covariance Error", extend="max")

        ax.set_title(f"Covariance Error Lightcone ({label})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"Distance $|i - j|$")
        ax.set_yticks(distances)
        fig.tight_layout()
        attach_export_hotkey(fig, [run], "covariance")


def plot_learning_time(runs, labels, threshold=0.3):
    import numpy as np
    fig, ax = plt.subplots(figsize=(8, 5))

    plotted_any = False
    for run, label in zip(runs, labels):
        n_qubits = run.config.model.n_qubits
        _, mask_name = build_boolean_mask(run.config, n_qubits)

        try:
            cov_err_batch = run.get_cov_error_history(mask_name)
        except FileNotFoundError:
            print(
                f"Skipping learning time plot for {label} - Covariance error history not found."
            )
            continue

        if not cov_err_batch.dfs:
            continue
            
        distances = cov_err_batch.dfs[0].columns.values

        median_epochs = []
        iqr_lower = []
        iqr_upper = []
        valid_distances = []

        for d in distances:
            seed_epochs = []
            window = 10
            for df in cov_err_batch.dfs:
                is_below = df[d] <= threshold
                is_consistently_below = is_below.rolling(window=window).min() == 1
                
                if is_consistently_below.any():
                    end_of_window_idx = is_consistently_below.idxmax()
                    end_pos = df.index.get_loc(end_of_window_idx)
                    seed_epochs.append(df.index[end_pos - window + 1])
            
            if seed_epochs:
                # Require at least half of the seeds to reach the threshold to report a valid median
                if len(seed_epochs) > len(cov_err_batch.dfs) / 2:
                    med = np.median(seed_epochs)
                    p25 = np.percentile(seed_epochs, 25)
                    p75 = np.percentile(seed_epochs, 75)
                    
                    median_epochs.append(med)
                    iqr_lower.append(med - p25)
                    iqr_upper.append(p75 - med)
                    valid_distances.append(d)
                else:
                    print(f"Warning: Distance {d} in '{label}' reached threshold {threshold} for <= 50% of seeds. Skipping.")

        if valid_distances:
            ax.errorbar(
                valid_distances,
                median_epochs,
                yerr=[iqr_lower, iqr_upper],
                marker="o",
                linestyle="-",
                capsize=3,
                label=f"{label}",
            )
            plotted_any = True

    if plotted_any:
        ax.set_title(
            f"Correlation Learning Time (Threshold = {threshold * 100}%)"
        )
        ax.set_xlabel(r"Distance $|i - j|$")
        ax.set_ylabel("Epoch Learned")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()
        attach_export_hotkey(fig, runs, f"learning_time_th{threshold}")
    else:
        print(
            f"Warning: No runs reached the threshold {threshold}. Try a higher threshold."
        )
        plt.close(fig)
        return None

    return fig


def plot_tn_structure(runs, labels):
    from mpssba.experiment_setup import ExperimentSetup

    for run, label in zip(runs, labels):
        try:
            setup = ExperimentSetup(run.config)
            tn = setup.build_initial_network()
            
            fig, ax = plt.subplots(figsize=(6, 6))
            # show_inds='bond-size' writes the bond dimensions on edges
            tn.draw(ax=ax, show_inds="bond-size", show_tags=True)
            ax.set_title(f"TN Structure ({label})")
            fig.tight_layout()
            attach_export_hotkey(fig, [run], "tn_structure")
        except Exception as e:
            print(f"Failed to draw TN structure for {label}: {e}")

def plot_covariance_by_path_length(runs, labels, masking_type):
    for run, label in zip(runs, labels):
        n_qubits = run.config.model.n_qubits
        _, mask_name = build_boolean_mask(run.config, n_qubits)

        try:
            cov_err_batch = run.get_cov_error_path_length_history(mask_name)
        except FileNotFoundError:
            print(
                f"Skipping covariance plot by path length for {label} - Covariance error history not found."
            )
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        df_mean = cov_err_batch.mean

        epochs = df_mean.index.values
        distances = df_mean.columns.values

        # We need a 2D array of shape (len(distances), len(epochs))
        error_matrix = df_mean.values.T

        # --- Figure 1: Relative Error ---
        c = ax.pcolormesh(
            epochs,
            distances,
            error_matrix,
            shading="nearest",
            cmap="RdYlBu_r",
            vmin=0,
            vmax=1,
        )
        fig.colorbar(c, ax=ax, label="Mean Relative Covariance Error", extend="max")

        ax.set_title(f"Covariance Error by TN Path Length ({label})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Edge Distance")
        ax.set_yticks(distances)
        fig.tight_layout()
        attach_export_hotkey(fig, [run], "covariance_path_length")

def plot_learning_time_by_path_length(runs, labels, threshold=0.3):
    import numpy as np
    fig, ax = plt.subplots(figsize=(8, 5))

    plotted_any = False
    for run, label in zip(runs, labels):
        n_qubits = run.config.model.n_qubits
        _, mask_name = build_boolean_mask(run.config, n_qubits)

        try:
            cov_err_batch = run.get_cov_error_path_length_history(mask_name)
        except FileNotFoundError:
            print(
                f"Skipping learning time by path length plot for {label} - history not found."
            )
            continue

        if not cov_err_batch.dfs:
            continue
            
        distances = cov_err_batch.dfs[0].columns.values

        median_epochs = []
        lower_errs = []
        upper_errs = []
        valid_distances = []

        for d in distances:
            seed_epochs = []
            for df in cov_err_batch.dfs:
                learned = df[d] <= threshold
                if learned.any():
                    seed_epochs.append(df[learned].index[0])
            
            if seed_epochs:
                # Require at least half of the seeds to reach the threshold to report a valid median
                if len(seed_epochs) > len(cov_err_batch.dfs) / 2:
                    med = np.median(seed_epochs)
                    p25 = np.percentile(seed_epochs, 25)
                    p75 = np.percentile(seed_epochs, 75)
                    
                    median_epochs.append(med)
                    lower_errs.append(med - p25)
                    upper_errs.append(p75 - med)
                    valid_distances.append(d)
                else:
                    print(f"Warning: Distance {d} in '{label}' reached threshold {threshold} for <= 50% of seeds. Skipping.")

        if valid_distances:
            ax.errorbar(
                valid_distances,
                median_epochs,
                yerr=[lower_errs, upper_errs],
                marker="o",
                linestyle="-",
                capsize=3,
                label=f"{label}",
            )
            plotted_any = True

    if plotted_any:
        ax.set_title(
            f"Correlation Learning Time by Path Length (Threshold = {threshold * 100}%)"
        )
        ax.set_xlabel("Edge Distance")
        ax.set_ylabel("Epoch Learned")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()
        attach_export_hotkey(fig, runs, f"learning_time_path_length_th{threshold}")
    else:
        print(
            f"Warning: No runs reached the threshold {threshold}. Try a higher threshold."
        )
        plt.close(fig)
        return None

    return fig


def plot_learning_time_heatmap(runs, threshold=0.3):
    import numpy as np
    import pandas as pd
    import matplotlib.colors as colors
    fig, ax = plt.subplots(figsize=(8, 6))

    data_records = []

    mask_types = set()

    for run in runs:
        try:
            chi = int(run.config.model.bond_dim)
            d_bound = int(run.config.training.masking.value)
            mask_type = run.config.training.masking.type
            n_qubits = run.config.model.n_qubits
            _, mask_name = build_boolean_mask(run.config, n_qubits)
            cov_err_batch = run.get_cov_error_history(mask_name)
        except Exception as e:
            print(f"Skipping run due to missing data or parsing error: {e}")
            continue
            
        mask_types.add(mask_type)

        if not cov_err_batch.dfs:
            continue

        distances = cov_err_batch.dfs[0].columns.values
        if mask_type == "corr_2body_lower":
            valid_distances = [d for d in distances if d >= d_bound]
        else:
            valid_distances = [d for d in distances if d <= d_bound]

        if not valid_distances:
            continue

        seed_max_epochs = []
        window = 10

        for df in cov_err_batch.dfs:
            seed_failed = False
            max_epoch_for_seed = -1

            for d in valid_distances:
                is_below = df[d] <= threshold
                is_consistently_below = is_below.rolling(window=window).min() == 1

                if is_consistently_below.any():
                    end_of_window_idx = is_consistently_below.idxmax()
                    end_pos = df.index.get_loc(end_of_window_idx)
                    epoch_learned = df.index[end_pos - window + 1]
                    max_epoch_for_seed = max(max_epoch_for_seed, epoch_learned)
                else:
                    seed_failed = True
                    break

            if not seed_failed and max_epoch_for_seed != -1:
                seed_max_epochs.append(max_epoch_for_seed)

        if seed_max_epochs and len(seed_max_epochs) > len(cov_err_batch.dfs) / 2:
            med_epoch = np.median(seed_max_epochs)
            data_records.append({"chi": chi, "d_bound": d_bound, "median_epoch": med_epoch})
        else:
            data_records.append({"chi": chi, "d_bound": d_bound, "median_epoch": np.nan})

    if not data_records:
        print("No valid data found to plot the learning time heatmap.")
        return None

    df_heat = pd.DataFrame(data_records)

    heatmap_data = df_heat.pivot_table(index="chi", columns="d_bound", values="median_epoch", aggfunc="mean")
    heatmap_data = heatmap_data.sort_index(ascending=False) # High chi at top
    heatmap_data = heatmap_data.sort_index(axis=1) # Low d_bound on left

    masked_data = np.ma.masked_invalid(heatmap_data.values)
    cmap = plt.cm.viridis
    cmap.set_bad(color='lightgray')

    vmax = np.nanmax(heatmap_data.values)
    vmin = np.nanmin(heatmap_data.values)

    norm = colors.LogNorm(vmin=vmin, vmax=vmax)
    cax = ax.imshow(masked_data, aspect='auto', cmap=cmap, norm=norm)

    ax.set_xticks(np.arange(len(heatmap_data.columns)))
    ax.set_yticks(np.arange(len(heatmap_data.index)))
    ax.set_xticklabels(heatmap_data.columns)
    ax.set_yticklabels(heatmap_data.index)
    
    ax.grid(False) # Turn off major grid that crosses cell centers
    
    # Add grid lines at cell boundaries
    ax.set_xticks(np.arange(len(heatmap_data.columns) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(heatmap_data.index) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linestyle='-', linewidth=1.5)

    ax.tick_params(which="minor", bottom=False, left=False, top=False, right=False)
    ax.tick_params(which="major", top=False, right=False)

    primary_mask_type = list(mask_types)[0] if mask_types else "corr_2body"
    if primary_mask_type == "corr_2body_lower":
        ax.set_xlabel(r"Minimum Correlation Distance ($d_{min}$)")
        ax.set_ylabel(r"Bond Dimension ($\chi$)")
        ax.set_title(rf"Median Learning Epoch for all $d \ge d_{min}$ (Threshold = {threshold*100}%)")
    else:
        ax.set_xlabel(r"Maximum Correlation Distance ($d_{max}$)")
        ax.set_ylabel(r"Bond Dimension ($\chi$)")
        ax.set_title(rf"Median Learning Epoch for all $d \le d_{max}$ (Threshold = {threshold*100}%)")


    
    for i in range(len(heatmap_data.index)):
        for j in range(len(heatmap_data.columns)):
            val = heatmap_data.values[i, j]
            if not np.isnan(val):
                log_norm_val = (np.log(val) - np.log(vmin)) / (np.log(vmax) - np.log(vmin) + 1e-9)

                text_color = "black" if log_norm_val > 0.6 else "white"
                ax.text(j, i, f"{int(val)}", ha="center", va="center", color=text_color)
            else:
                ax.text(j, i, "N/A", ha="center", va="center", color="#666666")

    fig.colorbar(cax, ax=ax, label="Median Epoch")
    fig.tight_layout()
    attach_export_hotkey(fig, runs, f"learning_time_heatmap_th{threshold}")

    return fig