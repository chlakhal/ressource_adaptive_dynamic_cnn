import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

EE_CSV_FILE = "results/early_exit_quantization.csv"
FULL_FP32_CSV_FILE = "results/fp32_full.csv"


# ============================================================
# LOAD DATA
# ============================================================

ee_df = pd.read_csv(EE_CSV_FILE)
full_df = pd.read_csv(FULL_FP32_CSV_FILE)


# ------------------------------------------------------------
# Make sure FP32 full is identified correctly
# ------------------------------------------------------------

full_df["model"] = "fp32_full"


# ============================================================
# DISPLAY
# ============================================================

print()
print("=" * 120)
print("EARLY EXIT + QUANTIZATION ANALYSIS")
print("=" * 120)

print()
print("Early Exit CSV:")
print(EE_CSV_FILE)

print()
print("Full FP32 CSV:")
print(FULL_FP32_CSV_FILE)


# ============================================================
# MODELS
# ============================================================

ee_models = [
    "fp32",
    "int8_linear",
    "int8_conv_linear",
]


# ============================================================
# BEST RESULTS BY EARLY-EXIT MODEL
# ============================================================

print()
print("=" * 120)
print("BEST RESULTS BY EARLY-EXIT MODEL")
print("=" * 120)


for model_name in ee_models:

    subset = ee_df[
        ee_df["model"] == model_name
    ]

    if subset.empty:
        continue

    print()
    print("-" * 100)
    print(model_name)
    print("-" * 100)

    # --------------------------------------------------------
    # Best accuracy
    # --------------------------------------------------------

    best_accuracy = subset.loc[
        subset["accuracy"].idxmax()
    ]

    print(
        f"Best accuracy       : "
        f"{best_accuracy['accuracy'] * 100:.3f}%"
    )

    print(
        f"Threshold           : "
        f"{best_accuracy['threshold']:.2f}"
    )

    print(
        f"Expected MACs       : "
        f"{best_accuracy['expected_macs'] / 1e6:.3f} M"
    )

    print(
        f"Compute reduction   : "
        f"{best_accuracy['compute_reduction'] * 100:.2f}%"
    )

    print(
        f"Latency             : "
        f"{best_accuracy['latency_ms']:.4f} ms/sample"
    )

    print(
        f"Exit 1              : "
        f"{best_accuracy['exit1'] * 100:.2f}%"
    )

    print(
        f"Exit 2              : "
        f"{best_accuracy['exit2'] * 100:.2f}%"
    )

    print(
        f"Final               : "
        f"{best_accuracy['exit3'] * 100:.2f}%"
    )

    # --------------------------------------------------------
    # Maximum compute reduction
    # --------------------------------------------------------

    best_reduction = subset.loc[
        subset["compute_reduction"].idxmax()
    ]

    print()
    print(
        f"Maximum compute reduction : "
        f"{best_reduction['compute_reduction'] * 100:.2f}%"
    )

    print(
        f"Accuracy at this point    : "
        f"{best_reduction['accuracy'] * 100:.3f}%"
    )

    print(
        f"Threshold                 : "
        f"{best_reduction['threshold']:.2f}"
    )

    print(
        f"Expected MACs             : "
        f"{best_reduction['expected_macs'] / 1e6:.3f} M"
    )


# ============================================================
# FP32 FULL BASELINE
# ============================================================

print()
print("=" * 120)
print("FP32 FULL MODEL — NO EARLY EXIT")
print("=" * 120)


if not full_df.empty:

    full = full_df.iloc[0]

    print(
        f"Accuracy           : "
        f"{full['accuracy'] * 100:.3f}%"
    )

    print(
        f"Latency            : "
        f"{full['latency_ms']:.4f} ms/sample"
    )

    print(
        f"MACs               : "
        f"{full['expected_macs'] / 1e6:.3f} M"
    )

    print(
        f"FLOPs              : "
        f"{full['expected_flops'] / 1e6:.3f} M"
    )

    print(
        f"Compute reduction  : "
        f"{full['compute_reduction'] * 100:.2f}%"
    )

    print(
        f"Exit 1             : "
        f"{full['exit1'] * 100:.2f}%"
    )

    print(
        f"Exit 2             : "
        f"{full['exit2'] * 100:.2f}%"
    )

    print(
        f"Final              : "
        f"{full['exit3'] * 100:.2f}%"
    )


# ============================================================
# COMPARISON AGAINST FP32 FULL
# ============================================================

print()
print("=" * 120)
print("COMPARISON AGAINST FP32 FULL BASELINE")
print("=" * 120)


if not full_df.empty:

    fp32_full = full_df.iloc[0]

    for model_name in ee_models:

        subset = ee_df[
            ee_df["model"] == model_name
        ]

        if subset.empty:
            continue

        print()
        print("-" * 100)
        print(model_name)
        print("-" * 100)

        for _, row in subset.iterrows():

            accuracy_change = (
                row["accuracy"]
                - fp32_full["accuracy"]
            ) * 100

            compute_reduction = (
                1
                - row["expected_macs"]
                / fp32_full["expected_macs"]
            ) * 100

            latency_change = (
                row["latency_ms"]
                - fp32_full["latency_ms"]
            )

            speedup = (
                fp32_full["latency_ms"]
                / row["latency_ms"]
            )

            print()
            print(
                f"Threshold {row['threshold']:.2f}"
            )

            print(
                f"  Accuracy             : "
                f"{row['accuracy'] * 100:.3f}%"
            )

            print(
                f"  Accuracy vs FP32 full: "
                f"{accuracy_change:+.3f} pp"
            )

            print(
                f"  Expected MACs        : "
                f"{row['expected_macs'] / 1e6:.3f} M"
            )

            print(
                f"  Compute reduction    : "
                f"{compute_reduction:.2f}%"
            )

            print(
                f"  Latency              : "
                f"{row['latency_ms']:.4f} ms/sample"
            )

            print(
                f"  Latency difference   : "
                f"{latency_change:+.4f} ms"
            )

            print(
                f"  Speedup vs FP32 full : "
                f"{speedup:.3f}x"
            )


# ============================================================
# INT8 CONV + LINEAR BEST TRADE-OFF
# ============================================================

subset = ee_df[
    ee_df["model"] == "int8_conv_linear"
]

if not subset.empty:

    # At least 40% compute reduction
    candidates = subset[
        subset["compute_reduction"] >= 0.40
    ]

    if candidates.empty:
        candidates = subset

    best = candidates.loc[
        candidates["accuracy"].idxmax()
    ]

    print()
    print("=" * 120)
    print(
        "RECOMMENDED INT8 CONV + LINEAR CONFIGURATION"
    )
    print("=" * 120)

    print(
        f"Threshold          : "
        f"{best['threshold']:.2f}"
    )

    print(
        f"Accuracy           : "
        f"{best['accuracy'] * 100:.3f}%"
    )

    print(
        f"Latency            : "
        f"{best['latency_ms']:.4f} ms/sample"
    )

    print(
        f"Expected MACs      : "
        f"{best['expected_macs'] / 1e6:.3f} M"
    )

    print(
        f"Compute reduction  : "
        f"{best['compute_reduction'] * 100:.2f}%"
    )

    print(
        f"Exit 1             : "
        f"{best['exit1'] * 100:.2f}%"
    )

    print(
        f"Exit 2             : "
        f"{best['exit2'] * 100:.2f}%"
    )

    print(
        f"Final              : "
        f"{best['exit3'] * 100:.2f}%"
    )


# ============================================================
# BEST TRADE-OFF RELATIVE TO FP32 FULL
# ============================================================

if not full_df.empty and not subset.empty:

    fp32_full = full_df.iloc[0]

    candidates = subset[
        subset["compute_reduction"] >= 0.40
    ]

    if candidates.empty:
        candidates = subset

    # Score = accuracy first, then lower compute
    candidates = candidates.copy()

    candidates["accuracy_drop_pp"] = (
        candidates["accuracy"]
        - fp32_full["accuracy"]
    ) * 100

    best = candidates.sort_values(
        by=[
            "accuracy",
            "expected_macs",
        ],
        ascending=[
            False,
            True,
        ],
    ).iloc[0]

    print()
    print("=" * 120)
    print(
        "BEST INT8 CONV + LINEAR TRADE-OFF VS FP32 FULL"
    )
    print("=" * 120)

    print(
        f"Threshold              : "
        f"{best['threshold']:.2f}"
    )

    print(
        f"Accuracy               : "
        f"{best['accuracy'] * 100:.3f}%"
    )

    print(
        f"Accuracy difference    : "
        f"{best['accuracy_drop_pp']:+.3f} pp"
    )

    print(
        f"Expected MACs          : "
        f"{best['expected_macs'] / 1e6:.3f} M"
    )

    print(
        f"Compute reduction      : "
        f"{best['compute_reduction'] * 100:.2f}%"
    )

    print(
        f"Latency                : "
        f"{best['latency_ms']:.4f} ms/sample"
    )

    print(
        f"Exit 1                 : "
        f"{best['exit1'] * 100:.2f}%"
    )

    print(
        f"Exit 2                 : "
        f"{best['exit2'] * 100:.2f}%"
    )

    print(
        f"Final                  : "
        f"{best['exit3'] * 100:.2f}%"
    )


# ============================================================
# DONE
# ============================================================

print()
print("=" * 120)
print("ANALYSIS COMPLETED")
print("=" * 120)