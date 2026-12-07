
import pandas as pd

# Input files
files = [
    "build/walk_signed_40/solver_stats.csv",
    "build/walk_signed_80/solver_stats.csv",
    "build/walk_signed_160/solver_stats.csv",
    "build/walk_signed_320/solver_stats.csv",
]

# Load and combine all four datasets
dataframes = [pd.read_csv(file) for file in files]

# Calculate average statistics for each simulation
results = []

for filename, df in zip(files, dataframes):
    results.append({
        "simulation": filename,
        "average_newton_iterations":
            df["newton_iterations"].mean(),
        "average_gmres_solves":
            df["gmres_solves"].mean(),
        "average_gmres_total_iterations":
            df["gmres_total_iterations"].mean(),
        "average_gmres_iterations_per_solve":
            df["gmres_total_iterations"].sum()
            / df["gmres_solves"].sum(),
    })

# Convert results to a DataFrame
summary = pd.DataFrame(results)

# Save all four simulations into the same output file
summary.to_csv("average_solver_statistics.csv", index=False)

print(summary.to_string(index=False))
print("\nSaved results to average_solver_statistics.csv")
