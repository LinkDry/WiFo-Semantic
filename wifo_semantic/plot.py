"""Render physical-link metrics for simulated trajectories only."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


STYLES = {
    "Oracle": ("#454545", "--", "s"),
    "Stale": ("#bc4f16", ":", "o"),
    "AR": ("#1768a0", "-", "^"),
    "WiFo Base": ("#007a61", "-.", "D"),
}


def plot_sweep(rows, config, output):
    speeds = sorted({row["speed_kmh"] for row in rows})
    methods = [method for method in STYLES if any(row["method"] == method for row in rows)]
    metrics = [("median_sinr_db", "Median SINR (dB)"), ("iui_db", "Mean IUI power (dB)"),
               ("ber", "Uncoded BER"), ("nmse_db", "CSI NMSE (dB)")]
    spec, args = config["geometry"], config["arguments"]
    figure = Figure(figsize=(max(5, 3.3 * len(speeds)), 9.2))
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(metrics), len(speeds), sharex="col", sharey="row", squeeze=False)
    figure.subplots_adjust(left=0.13, right=0.98, top=0.83, bottom=0.115, wspace=0.13, hspace=0.24)
    figure.suptitle("CSI prediction under mobility", x=0.13, y=0.975, ha="left", size=17, weight="bold")
    figure.text(0.13, 0.927,
                f"Simulated geometry · {spec['nr']}×{spec['nt']} MIMO · {spec['carriers']} carriers · "
                f"data/pilot SNR {args['snr_db']:g}/{args['pilot_snr_db']:g} dB", fontsize=10)
    for col, speed in enumerate(speeds):
        axes[0, col].set_title(f"{speed:g} km/h", size=11, weight="semibold")
        for row_idx, (key, title) in enumerate(metrics):
            axis = axes[row_idx, col]
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#e5e6e7", linewidth=0.75)
            axis.set_axisbelow(True)
            if col == 0:
                axis.set_ylabel(title, fontsize=10)
            for method in methods:
                if key == "nmse_db" and method == "Oracle":
                    continue
                samples = sorted((row for row in rows if row["speed_kmh"] == speed and row["method"] == method),
                                 key=lambda row: row["delay_steps"])
                values = [row[key] for row in samples]
                if key == "iui_db":
                    values = [max(value, -65) for value in values]
                elif key == "ber":
                    values = [max(value, 0.5 / row["bit_count"]) for value, row in zip(values, samples)]
                color, line, marker = STYLES[method]
                axis.plot([row["delay_ms"] for row in samples], values, label=method, color=color,
                          linestyle=line, marker=marker, markersize=4.5, linewidth=1.5)
            if key == "ber":
                axis.set_yscale("log")
        ticks = [1000 * spec["snapshot_s"] * delay for delay in sorted(args["delays"])]
        axes[-1, col].set_xscale("log", base=2)
        axes[-1, col].set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        axes[-1, col].set_xlabel("Delay (ms, log₂ scale)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.124, 0.905),
                  ncols=len(methods), frameon=False, fontsize=10)
    figure.text(0.13, 0.027, "IUI shown down to −65 dB; oracle NMSE = 0 (not plotted).\n"
                "Zero BER, if observed, is drawn at half a bit error; CSV preserves exact counts.", fontsize=8)
    figure.savefig(output / "curves.png", dpi=210)
    figure.savefig(output / "curves.svg")
