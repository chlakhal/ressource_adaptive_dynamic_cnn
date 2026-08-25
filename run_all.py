"""
Run the complete Resource-Adaptive Dynamic CNN experiment.
"""

import subprocess
import sys


def run(command):

    print()
    print("=" * 80)
    print(
        "RUNNING:",
        " ".join(command),
    )
    print("=" * 80)

    subprocess.run(
        command,
        check=True,
    )


def main():

    python = sys.executable

    # ========================================================
    # 1. Standard benchmark
    # ========================================================

    run([
        python,
        "-m",
        "src.benchmark",
    ])

    # ========================================================
    # 2. Early Exit threshold sweep
    # ========================================================

    run([
        python,
        "-m",
        "src.sweep",
    ])

    # ========================================================
    # 3. FP32 / INT8 Linear / INT8 Conv+Linear
    # ========================================================

    run([
        python,
        "-m",
        "src.quant_benchmark",
    ])

    # ========================================================
    # 4. Early Exit + Quantization
    # ========================================================

    run([
        python,
        "-m",
        "src.dynamic_quant_benchmark",
    ])

    # ========================================================
    # 5. Profiling
    # ========================================================

    run([
        python,
        "-m",
        "src.profile",
    ])

    print()
    print("=" * 80)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()