import os

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

EE_CSV_FILE = "results/early_exit_quantization.csv"
FULL_FP32_CSV_FILE = "results/fp32_full.csv"

OUTPUT_DIR = "results/figures"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)


# ============================================================
# LOAD DATA
# ============================================================

ee_df = pd.read_csv(
    EE_CSV_FILE
)

full_df = pd.read_csv(
    FULL_FP32_CSV_FILE
)

full_df["model"] = "fp32_full"


print("=" * 100)
print("LOADED RESULTS")
print("=" * 100)

print()
print("Early Exit results:")
print(ee_df.to_string(index=False))

print()
print("FP32 Full result:")
print(full_df.to_string(index=False))

print()
print("Early Exit models:")
print(ee_df["model"].unique())

print()
print("Number of Early Exit rows:", len(ee_df))

print()
print("Number of FP32 Full rows:", len(full_df))


# ============================================================
# DISPLAY NAMES
# ============================================================

DISPLAY_NAMES = {

    "fp32_full":
        "FP32 — Full Model",

    "fp32":
        "FP32 + Early Exit",

    "int8_linear":
        "INT8 Linear + Early Exit",

    "int8_conv_linear":
        "INT8 Conv + Linear + Early Exit",
}


EE_MODELS = [
    "fp32",
    "int8_linear",
    "int8_conv_linear",
]


# ============================================================
# HELPER
# ============================================================

def save_figure(filename):

    png_path = os.path.join(
        OUTPUT_DIR,
        filename + ".png",
    )

    pdf_path = os.path.join(
        OUTPUT_DIR,
        filename + ".pdf",
    )

    plt.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    print(
        f"Saved: {png_path}"
    )

    print(
        f"Saved: {pdf_path}"
    )


# ============================================================
# 1. ACCURACY VS EXPECTED MACS
# ============================================================

plt.figure(
    figsize=(9, 6)
)


# ------------------------------------------------------------
# Early Exit curves
# ------------------------------------------------------------

for model_name in EE_MODELS:

    subset = ee_df[
        ee_df["model"] == model_name
    ].sort_values(
        "expected_macs"
    )

    if subset.empty:
        continue

    plt.plot(
        subset["expected_macs"] / 1e6,
        subset["accuracy"] * 100,
        marker="o",
        linewidth=2,
        label=DISPLAY_NAMES[model_name],
    )


# ------------------------------------------------------------
# FP32 full baseline
# ------------------------------------------------------------

if not full_df.empty:

    full = full_df.iloc[0]

    plt.scatter(
        full["expected_macs"] / 1e6,
        full["accuracy"] * 100,
        marker="*",
        s=220,
        label=DISPLAY_NAMES["fp32_full"],
        zorder=10,
    )


plt.xlabel(
    "Expected MACs per sample (M)"
)

plt.ylabel(
    "Accuracy (%)"
)

plt.title(
    "Accuracy vs Expected Computation"
)

plt.grid(
    True,
    alpha=0.3,
)

plt.legend()

save_figure(
    "accuracy_vs_macs"
)

plt.close()


# ============================================================
# 2. ACCURACY VS THRESHOLD
# ============================================================

plt.figure(
    figsize=(9, 6)
)


for model_name in EE_MODELS:

    subset = ee_df[
        ee_df["model"] == model_name
    ].sort_values(
        "threshold"
    )

    if subset.empty:
        continue

    plt.plot(
        subset["threshold"],
        subset["accuracy"] * 100,
        marker="o",
        linewidth=2,
        label=DISPLAY_NAMES[model_name],
    )


# FP32 full has no threshold.
# Therefore we display it as a horizontal baseline.

if not full_df.empty:

    fp32_accuracy = (
        full_df.iloc[0]["accuracy"]
        * 100
    )

    plt.axhline(
        fp32_accuracy,
        linestyle="--",
        linewidth=2,
        label="FP32 Full Accuracy",
    )


plt.xlabel(
    "Early-Exit Confidence Threshold"
)

plt.ylabel(
    "Accuracy (%)"
)

plt.title(
    "Accuracy vs Early-Exit Threshold"
)

plt.grid(
    True,
    alpha=0.3,
)

plt.legend()

save_figure(
    "accuracy_vs_threshold"
)

plt.close()


# ============================================================
# 3. COMPUTE REDUCTION VS ACCURACY
# ============================================================

plt.figure(
    figsize=(9, 6)
)


for model_name in EE_MODELS:

    subset = ee_df[
        ee_df["model"] == model_name
    ].sort_values(
        "compute_reduction"
    )

    if subset.empty:
        continue

    plt.plot(
        subset["compute_reduction"] * 100,
        subset["accuracy"] * 100,
        marker="o",
        linewidth=2,
        label=DISPLAY_NAMES[model_name],
    )


# FP32 full = 0% reduction

if not full_df.empty:

    full = full_df.iloc[0]

    plt.scatter(
        0,
        full["accuracy"] * 100,
        marker="*",
        s=220,
        label=DISPLAY_NAMES["fp32_full"],
        zorder=10,
    )


plt.xlabel(
    "Compute Reduction (%)"
)

plt.ylabel(
    "Accuracy (%)"
)

plt.title(
    "Accuracy vs Compute Reduction"
)

plt.grid(
    True,
    alpha=0.3,
)

plt.legend()

save_figure(
    "reduction_vs_accuracy"
)

plt.close()


# ============================================================
# 4. LATENCY VS ACCURACY
# ============================================================

plt.figure(
    figsize=(9, 6)
)


for model_name in EE_MODELS:

    subset = ee_df[
        ee_df["model"] == model_name
    ].sort_values(
        "latency_ms"
    )

    if subset.empty:
        continue

    plt.plot(
        subset["latency_ms"],
        subset["accuracy"] * 100,
        marker="o",
        linewidth=2,
        label=DISPLAY_NAMES[model_name],
    )


# FP32 full baseline

if not full_df.empty:

    full = full_df.iloc[0]

    plt.scatter(
        full["latency_ms"],
        full["accuracy"] * 100,
        marker="*",
        s=220,
        label=DISPLAY_NAMES["fp32_full"],
        zorder=10,
    )


plt.xlabel(
    "Latency (ms/sample)"
)

plt.ylabel(
    "Accuracy (%)"
)

plt.title(
    "Accuracy vs Inference Latency"
)

plt.grid(
    True,
    alpha=0.3,
)

plt.legend()

save_figure(
    "latency_vs_accuracy"
)

plt.close()


# ============================================================
# 5. EXIT DISTRIBUTION
# ============================================================

thresholds = sorted(
    ee_df["threshold"].unique()
)


for threshold in thresholds:

    subset = ee_df[
        ee_df["threshold"] == threshold
    ]

    labels = []

    exit1_values = []
    exit2_values = []
    exit3_values = []


    for model_name in EE_MODELS:

        row = subset[
            subset["model"] == model_name
        ]

        if row.empty:
            continue

        row = row.iloc[0]

        labels.append(
            DISPLAY_NAMES[model_name]
        )

        exit1_values.append(
            row["exit1"] * 100
        )

        exit2_values.append(
            row["exit2"] * 100
        )

        exit3_values.append(
            row["exit3"] * 100
        )


    if not labels:
        continue


    x = range(
        len(labels)
    )


    plt.figure(
        figsize=(11, 6)
    )


    plt.bar(
        x,
        exit1_values,
        label="Exit 1",
    )


    plt.bar(
        x,
        exit2_values,
        bottom=exit1_values,
        label="Exit 2",
    )


    bottom_exit3 = [
        a + b
        for a, b in zip(
            exit1_values,
            exit2_values,
        )
    ]


    plt.bar(
        x,
        exit3_values,
        bottom=bottom_exit3,
        label="Final",
    )


    plt.xticks(
        list(x),
        labels,
        rotation=15,
        ha="right",
    )


    plt.ylabel(
        "Samples (%)"
    )

    plt.xlabel(
        "Model"
    )

    plt.title(
        f"Early-Exit Distribution — "
        f"Threshold {threshold:.2f}"
    )

    plt.ylim(
        0,
        100,
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    plt.legend()

    save_figure(
        f"exit_distribution_{threshold:.2f}"
    )

    plt.close()


# ============================================================
# 6. MODEL SIZE
# ============================================================

size_rows = []


# Early Exit models

for model_name in EE_MODELS:

    subset = ee_df[
        ee_df["model"] == model_name
    ]

    if subset.empty:
        continue

    row = subset.iloc[0]

    size_rows.append(
        (
            model_name,
            row["serialized_size_MB"],
        )
    )


# FP32 full

if not full_df.empty:

    full = full_df.iloc[0]

    # The full FP32 benchmark may or may not
    # contain serialized_size_MB.

    if "serialized_size_MB" in full_df.columns:

        size_rows.append(
            (
                "fp32_full",
                full["serialized_size_MB"],
            )
        )


if size_rows:

    labels = [
        DISPLAY_NAMES[name]
        for name, _ in size_rows
    ]

    sizes = [
        size
        for _, size in size_rows
    ]


    plt.figure(
        figsize=(10, 6)
    )


    plt.bar(
        range(len(labels)),
        sizes,
    )


    plt.xticks(
        range(len(labels)),
        labels,
        rotation=15,
        ha="right",
    )


    plt.ylabel(
        "Serialized Model Size (MB)"
    )

    plt.title(
        "Model Size Comparison"
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )


    save_figure(
        "model_size"
    )

    plt.close()


# ============================================================
# 7. PARETO FRONT
# ============================================================

# ------------------------------------------------------------
# Build one common dataset
#
# IMPORTANT:
#
# FP32 full is a real baseline point.
#
# Early Exit models provide multiple points
# corresponding to different thresholds.
# ------------------------------------------------------------

pareto_rows = []


# Early Exit points

for _, row in ee_df.iterrows():

    pareto_rows.append(
        {
            "model":
                row["model"],

            "threshold":
                row["threshold"],

            "accuracy":
                row["accuracy"],

            "expected_macs":
                row["expected_macs"],

            "compute_reduction":
                row["compute_reduction"],

            "latency_ms":
                row["latency_ms"],
        }
    )


# FP32 full baseline

if not full_df.empty:

    full = full_df.iloc[0]

    pareto_rows.append(
        {
            "model":
                "fp32_full",

            "threshold":
                float("nan"),

            "accuracy":
                full["accuracy"],

            "expected_macs":
                full["expected_macs"],

            "compute_reduction":
                0.0,

            "latency_ms":
                full["latency_ms"],
        }
    )


pareto_df = pd.DataFrame(
    pareto_rows
)


# ============================================================
# DOMINATION
# ============================================================

def is_dominated(
    accuracy,
    compute,
    all_points,
):

    for (
        other_accuracy,
        other_compute,
    ) in all_points:

        better_accuracy = (
            other_accuracy >= accuracy
        )

        lower_compute = (
            other_compute <= compute
        )

        strictly_better = (
            other_accuracy > accuracy
            or other_compute < compute
        )

        if (
            better_accuracy
            and lower_compute
            and strictly_better
        ):

            return True

    return False


# ============================================================
# COMPUTE PARETO MASK
# ============================================================

points = list(
    zip(
        pareto_df["accuracy"],
        pareto_df["expected_macs"],
    )
)


pareto_mask = []


for accuracy, compute in points:

    pareto_mask.append(
        not is_dominated(
            accuracy,
            compute,
            points,
        )
    )


pareto_df["pareto"] = (
    pareto_mask
)


# ============================================================
# PLOT PARETO FRONT
# ============================================================

plt.figure(
    figsize=(10, 7)
)


for model_name in [
    "fp32_full",
    "fp32",
    "int8_linear",
    "int8_conv_linear",
]:

    subset = pareto_df[
        pareto_df["model"] == model_name
    ]

    if subset.empty:
        continue


    if model_name == "fp32_full":

        plt.scatter(
            subset["expected_macs"] / 1e6,
            subset["accuracy"] * 100,
            marker="*",
            s=250,
            label=DISPLAY_NAMES[model_name],
            zorder=10,
        )

    else:

        plt.scatter(
            subset["expected_macs"] / 1e6,
            subset["accuracy"] * 100,
            s=60,
            label=DISPLAY_NAMES[model_name],
        )


# ------------------------------------------------------------
# Pareto front
# ------------------------------------------------------------

front = pareto_df[
    pareto_df["pareto"]
].sort_values(
    "expected_macs"
)


if not front.empty:

    plt.plot(
        front["expected_macs"] / 1e6,
        front["accuracy"] * 100,
        marker="o",
        linewidth=2,
        label="Pareto front",
    )


plt.xlabel(
    "Expected MACs per sample (M)"
)

plt.ylabel(
    "Accuracy (%)"
)

plt.title(
    "Accuracy–Computation Pareto Front"
)

plt.grid(
    True,
    alpha=0.3,
)

plt.legend()

save_figure(
    "pareto_front"
)

plt.close()


# ============================================================
# PRINT PARETO RESULTS
# ============================================================

print()
print("=" * 120)
print("PARETO-OPTIMAL CONFIGURATIONS")
print("=" * 120)


if front.empty:

    print(
        "No Pareto points found."
    )

else:

    display_columns = [
        "model",
        "threshold",
        "accuracy",
        "expected_macs",
        "compute_reduction",
        "latency_ms",
    ]

    print(
        front[
            display_columns
        ].to_string(
            index=False
        )
    )


print("=" * 120)


# ============================================================
# 8. COMPUTE REDUCTION RELATIVE TO FP32 FULL
# ============================================================

if not full_df.empty:

    fp32_full_macs = (
        full_df.iloc[0]["expected_macs"]
    )

    comparison_df = ee_df.copy()

    comparison_df[
        "reduction_vs_fp32_full"
    ] = (
        1
        - comparison_df["expected_macs"]
        / fp32_full_macs
    )


    plt.figure(
        figsize=(9, 6)
    )


    for model_name in EE_MODELS:

        subset = comparison_df[
            comparison_df["model"] == model_name
        ].sort_values(
            "reduction_vs_fp32_full"
        )

        if subset.empty:
            continue

        plt.plot(
            subset["reduction_vs_fp32_full"] * 100,
            subset["accuracy"] * 100,
            marker="o",
            linewidth=2,
            label=DISPLAY_NAMES[model_name],
        )


    plt.scatter(
        0,
        full_df.iloc[0]["accuracy"] * 100,
        marker="*",
        s=220,
        label="FP32 Full",
        zorder=10,
    )


    plt.xlabel(
        "Compute Reduction vs FP32 Full (%)"
    )

    plt.ylabel(
        "Accuracy (%)"
    )

    plt.title(
        "Accuracy vs Compute Reduction Relative to FP32 Full"
    )

    plt.grid(
        True,
        alpha=0.3,
    )

    plt.legend()

    save_figure(
        "reduction_vs_fp32_full"
    )

    plt.close()


# ============================================================
# DONE
# ============================================================

print()
print("=" * 100)
print("ALL FIGURES GENERATED")
print("=" * 100)

print(
    f"Output directory: {OUTPUT_DIR}"
)