# plot_results.py
import argparse
import matplotlib.pyplot as plt
import pandas as pd

def main():
    """
    Command-line entry point for regenerating plots from threshold sweep results.
    Reads CSV file containing accuracy and compute metrics, then generates plots.
    """

    # Parse command-line arguments
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/threshold_sweep.csv", help="Path to threshold sweep CSV file")
    a = p.parse_args()

    # Load results into a DataFrame
    df = pd.read_csv(a.input)

    # Plot Accuracy vs Expected Computation (parcao plot)
    plt.figure()
    plt.plot(df.compute_ratio * 100, df.accuracy * 100, marker="o")
    plt.xlabel("Expected computation (%)")   # X-axis: compute ratio
    plt.ylabel("Accuracy (%)")               # Y-axis: accuracy
    plt.title("Accuracy vs Computation")     # Plot title
    plt.grid(True)
    plt.tight_layout()

    # Save plot to results directory
    plt.savefig("results/accuracy_vs_compute.png", dpi=200)
    plt.close()

    print("Plots regenerated.")

# Run main if executed directly
if __name__ == "__main__":
    main()
