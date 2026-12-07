
import glob
import os
import re

import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

VTK_DIR = "build/walk_petal/vtk"
OUTPUT_DIR = "level_set_plots/walk_petal"

DT = 1.0e-4

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# 2. Find and load the VTK output files
# ------------------------------------------------------------

def find_vtk_files():

    # Search for the legacy VTK files produced by convert_gf.cpp:
    # phi_0.vtk, phi_1.vtk, phi_2.vtk, ...
    vtk_files = glob.glob(
        os.path.join(VTK_DIR, "**", "phi_*.vtk"),
        recursive=True
    )

    if not vtk_files:
        raise RuntimeError(
            f"No phi_*.vtk files found inside {VTK_DIR}/"
        )

    # Extract the numerical timestep from each filename.
    def get_step(filename):
        match = re.search(r"phi_(\d+)\.vtk$", filename)
        return int(match.group(1)) if match else -1

    # Sort numerically, so phi_10.vtk comes after phi_9.vtk.
    vtk_files.sort(key=get_step)

    return [
        (get_step(filename) * DT, filename)
        for filename in vtk_files
    ]


entries = find_vtk_files()

print(f"Found {len(entries)} saved solutions.")


# ------------------------------------------------------------
# 3. Extract the zero-level-set contour
# ------------------------------------------------------------

# def get_zero_contour(filename):

#     grid = pv.read(filename)

#     # Check whether phi is stored as point data or cell data.
#     if "phi" in grid.point_data:

#         dataset = grid

#     elif "phi" in grid.cell_data:

#         # Convert cell values to point values so that
#         # the contour can be extracted.
#         dataset = grid.cell_data_to_point_data()

#     else:

#         raise RuntimeError(
#             f"Could not find scalar field 'phi' in {filename}.\n"
#             f"Point arrays: {grid.point_data.keys()}\n"
#             f"Cell arrays: {grid.cell_data.keys()}"
#         )

#     contour = dataset.contour(
#         isosurfaces=[0.0],
#         scalars="phi"
#     )

#     return contour

def get_zero_contour(filename):

    grid = pv.read(filename)

    print(f"\nInspecting {filename}")
    print("Points:", grid.n_points)
    print("Cells:", grid.n_cells)

    if "phi" in grid.point_data:

        dataset = grid
        phi = dataset.point_data["phi"]

    elif "phi" in grid.cell_data:

        dataset = grid.cell_data_to_point_data()
        phi = dataset.point_data["phi"]

    else:

        raise RuntimeError(
            f"Could not find 'phi' in {filename}.\n"
            f"Point arrays: {grid.point_data.keys()}\n"
            f"Cell arrays: {grid.cell_data.keys()}"
        )

    print("phi minimum:", phi.min())
    print("phi maximum:", phi.max())

    if phi.min() > 0 or phi.max() < 0:
        print("WARNING: phi does not cross zero!")

    contour = dataset.contour(
        isosurfaces=[0.0],
        scalars="phi"
    )

    print("Contour points:", contour.n_points)
    print("Contour lines:", contour.n_lines)

    return contour


# ------------------------------------------------------------
# 4. Convert contour lines into Matplotlib plot calls
# ------------------------------------------------------------

def draw_contour(ax, contour, color="blue", **kwargs):

    if contour.n_points == 0:
        return

    points = contour.points
    lines = contour.lines

    i = 0

    while i < len(lines):

        number_of_points = lines[i]
        indices = lines[i + 1:i + 1 + number_of_points]

        curve = points[indices]

        ax.plot(
            curve[:, 0],
            curve[:, 1],
            color=color,
            **kwargs
        )

        i += number_of_points + 1

# ------------------------------------------------------------
# 5. Load all zero-level-set contours
# ------------------------------------------------------------

solutions = []

for time, filename in entries:

    print(f"Loading t = {time:.6f}: {filename}")

    contour = get_zero_contour(filename)

    solutions.append({
        "time": time,
        "filename": filename,
        "contour": contour
    })


# ------------------------------------------------------------
# 6. Determine plotting bounds
# ------------------------------------------------------------

first_grid = pv.read(entries[0][1])

bounds = first_grid.bounds

x_limits = (bounds[0], bounds[1])
y_limits = (bounds[2], bounds[3])


def configure_axes(ax):

    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax.set_aspect("equal")

    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)

    ax.grid(True, alpha=0.3)


# ------------------------------------------------------------
# 7. Plot individual zero-level sets
# ------------------------------------------------------------

for i, solution in enumerate(solutions):

    time = solution["time"]
    contour = solution["contour"]

    fig, ax = plt.subplots(figsize=(7, 6))

    draw_contour(
        ax,
        contour,
        linewidth=2
    )

    ax.set_title(
        f"Mean curvature flow: t = {time:.6f}"
    )

    configure_axes(ax)

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"level_set_{i:05d}.png"
        ),
        dpi=200
    )

    plt.close(fig)


# ------------------------------------------------------------
# 8. Plot all interfaces on the same axes
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 7))

for solution in solutions:

    draw_contour(
        ax,
        solution["contour"],
        linewidth=1.5,
        alpha=0.8
    )

ax.set_title(
    "Mean curvature flow: interface evolution"
)

configure_axes(ax)

fig.tight_layout()

fig.savefig(
    "level_set_plots/walk_petal/level_set_overlay.png",
    dpi=250
)

plt.close(fig)


# ------------------------------------------------------------
# 9. Animate the interface evolution
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 6))


def update(frame):

    ax.clear()

    solution = solutions[frame]

    draw_contour(
        ax,
        solution["contour"],
        linewidth=2
    )

    ax.set_title(
        f"Mean curvature flow: "
        f"t = {solution['time']:.6f}"
    )

    configure_axes(ax)


animation = FuncAnimation(
    fig,
    update,
    frames=len(solutions),
    interval=200,
    repeat=True
)

animation.save(
    "level_set_plots/walk_petal/level_set_evolution.gif",
    writer=PillowWriter(fps=5)
)

plt.close(fig)



print("\nPlotting complete.")
print(f"Individual plots: {OUTPUT_DIR}/")
print("Overlay: level_set_overlay.png")
print("Animation: level_set_evolution.gif")


# Plot of energy levels
data = np.genfromtxt("build/walk_petal/energy.csv", delimiter=",", names=True)

t = data["time"]
energy = data["energy"]

plt.figure(figsize=(8, 5))
plt.plot(t, energy, marker="o", markersize=3)

plt.xlabel("Time")
plt.ylabel(r"$E_\epsilon(\phi_h^n)$")
plt.title("Discrete Energy Dissipation")
plt.grid(True)

plt.tight_layout()
plt.savefig("level_set_plots/walk_petal/energy.png", dpi=300)
