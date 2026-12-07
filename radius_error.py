import numpy as np
import pandas as pd

runs = {
    40:  "build/walk_signed_40/radius_error.csv",
    80:  "build/walk_signed_80/radius_error.csv",
    160: "build/walk_signed_160/radius_error.csv",
    320: "build/walk_signed_320/radius_error.csv",
}

results = []

for N, filename in runs.items():

    data = pd.read_csv(filename)

    t = data["time"].to_numpy()
    error = data["absolute_error"].to_numpy()

    # Include the initial condition (zero error).
    t = np.insert(t, 0, 0.0)
    error = np.insert(error, 0, 0.0)

    T = t[-1]

    # Time-averaged absolute error.
    E_avg = np.trapezoid(error, t) / T

    # Time-integrated RMS error.
    E_rms = np.sqrt(np.trapezoid(error**2, t) / T)

    # Maximum error.
    E_max = np.max(error)

    results.append({
        "N": N,
        "h": 1.0 / N,
        "Average error": E_avg,
        "RMS error": E_rms,
        "Maximum error": E_max
    })

table = pd.DataFrame(results).sort_values("N").reset_index(drop=True)

# Calculate convergence orders for each metric.
for metric in ["Average error", "RMS error", "Maximum error"]:

    order = [np.nan]

    for i in range(1, len(table)):
        e1 = table.loc[i-1, metric]
        e2 = table.loc[i, metric]

        h1 = table.loc[i-1, "h"]
        h2 = table.loc[i, "h"]

        p = np.log(e1/e2) / np.log(h1/h2)
        order.append(p)

    table[f"{metric} order"] = order

print(table.to_string(index=False))

table.to_csv("aggregate_convergence.csv", index=False)


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


fig, ax = plt.subplots(figsize=(9, 6))

for N, filename in runs.items():

    data = pd.read_csv(filename)

    t = data["time"].to_numpy()
    error = data["absolute_error"].to_numpy()

    # Include the initial condition (zero error).
    t = np.insert(t, 0, 0.0)
    error = np.insert(error, 0, 0.0)

    # Plot error against time.
    ax.plot(
        t,
        error,
        linewidth=2,
        label=fr"$N_x=N_y={N}$"
    )

ax.set_xlabel("Time $t$", fontsize=13)
ax.set_ylabel("Absolute radius error", fontsize=13)
ax.set_title("Absolute Radius Error Over Time", fontsize=15)

ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=11)

fig.tight_layout()

# Save figure
fig.savefig("radius_error_over_time.png", dpi=300, bbox_inches="tight")

plt.show()
