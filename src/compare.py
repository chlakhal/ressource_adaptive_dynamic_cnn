"""
Compare quantization results against the FP32 baseline.
"""

import argparse

import pandas as pd


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="results/quantization_results.csv",
    )

    args = parser.parse_args()

    df = pd.read_csv(
        args.input
    )

    if "fp32" not in df["model"].values:

        raise RuntimeError(
            "FP32 baseline is missing."
        )

    baseline = df[
        df["model"] == "fp32"
    ].iloc[0]

    df["accuracy_delta_percent"] = (
        df["accuracy"]
        - baseline["accuracy"]
    ) * 100

    df["latency_change_percent"] = (
        (
            df["latency_ms"]
            - baseline["latency_ms"]
        )
        / baseline["latency_ms"]
    ) * 100

    df["latency_speedup_percent"] = (
        (
            baseline["latency_ms"]
            - df["latency_ms"]
        )
        / baseline["latency_ms"]
    ) * 100

    df["size_reduction_percent"] = (
        (
            baseline["serialized_size_MB"]
            - df["serialized_size_MB"]
        )
        / baseline["serialized_size_MB"]
    ) * 100

    print()
    print("=" * 100)
    print("QUANTIZATION COMPARISON")
    print("=" * 100)

    print(
        df[
            [
                "model",
                "accuracy",
                "latency_ms",
                "serialized_size_MB",
                "accuracy_delta_percent",
                "latency_speedup_percent",
                "size_reduction_percent",
            ]
        ].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()