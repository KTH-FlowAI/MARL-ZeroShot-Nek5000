"""Plot the supplied NACA interpolation meshes without regenerating their nodes.

Run with: python /home/yuninw/codes/outputs/plot_mesh_comparison.py
The PNG and PDF are written next to this script.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np
from scipy.io import loadmat


OUTPUT = Path(__file__).resolve().parent
REPO = OUTPUT.parent / "post_process" / "nekstat"
sys.path.insert(0, str(REPO / "src"))
from nekstat.naca_geom import naca_prof2


def read_mesh(path, naca):
    data = loadmat(path)
    ns, nn = data["xc"].size, data["yn"].size
    x = np.asarray(data["x_pts"], dtype=float).ravel()
    y = np.asarray(data["y_pts"], dtype=float).ravel()
    yn = np.asarray(data["yn"], dtype=float).ravel()
    assert x.size == y.size == 2 * ns * nn
    assert np.isfinite(x).all() and np.isfinite(y).all()
    # The final profile stores yn at x = -1; it is metadata, not mesh geometry.
    assert np.all(x[-nn:] == -1)
    np.testing.assert_allclose(y[-nn:], yn, rtol=0, atol=1e-14)
    assert not np.any(x[:-nn] == -1)
    points = np.column_stack((x[:-nn], y[:-nn]))
    # Stored order: all upper profiles, lower profiles except shared LE, metadata.
    profiles = points.reshape(2 * ns - 1, nn, 2)
    xc = np.asarray(data["xc"], dtype=float).ravel()
    xu, yu, _, xl, yl, _ = naca_prof2(int(naca[0]), int(naca[1]), int(naca[2:]), xc)
    expected_wall = np.column_stack((np.r_[xu, xl[1:]], np.r_[yu, yl[1:]]))
    np.testing.assert_allclose(profiles[:, 0], expected_wall, rtol=0, atol=1e-8)
    # Smooth analytical outline only; every displayed mesh node is loaded above.
    chord = (1 - np.cos(np.linspace(0, np.pi, 1600))) / 2
    xu, yu, _, xl, yl, _ = naca_prof2(int(naca[0]), int(naca[1]), int(naca[2:]), chord)
    outline = np.column_stack((np.r_[xu, xl[::-1]], np.r_[yu, yl[::-1]]))
    return dict(naca=naca, ns=ns, nn=nn, points=points, profiles=profiles,
                outline=outline, yn=yn, source=path)


def draw_mesh(ax, mesh, color, limits, closeup=False):
    pts, outline = mesh["points"], mesh["outline"]
    ax.add_collection(LineCollection(mesh["profiles"], colors=color,
                                    linewidths=0.25, alpha=0.5, zorder=2))
    ax.scatter(pts[:, 0], pts[:, 1], s=0.55 if closeup else 0.22,
               c=color, linewidths=0, alpha=0.9, rasterized=True, zorder=3)
    ax.fill(outline[:, 0], outline[:, 1], facecolor="#e5e9ee", zorder=1)
    ax.plot(outline[:, 0], outline[:, 1], color="#243445", lw=0.9, zorder=4)
    ax.set(xlim=limits[0], ylim=limits[1], xlabel=r"$x/c$", ylabel=r"$y/c$")
    ax.set_aspect("equal", adjustable="box")
    ax.set_axisbelow(True)
    ax.grid(color="#e5e9ee", lw=0.5)
    ax.tick_params(labelsize=9, colors="#4b5867", direction="out", length=3)
    for spine in ax.spines.values():
        spine.set_color("#bcc5cf")
        spine.set_linewidth(0.7)
    ax.xaxis.set_major_locator(MultipleLocator(0.04 if closeup else 0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.04 if closeup else 0.1))


def main():
    meshes = [
        read_mesh(REPO / "data/mesh_4412/naca4412_mesh_clld_candidate_2/int_mesh.mat", "4412"),
        read_mesh(REPO / "data/meshes/naca0012/int_mesh.mat", "0012"),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelsize": 11, "text.color": "#243445",
                         "axes.labelcolor": "#243445", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(14.5, 8.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[2.6, 1], left=0.065, right=0.975,
                          bottom=0.12, top=0.83, hspace=0.5, wspace=0.22)
    zoom = ((-0.04, 0.10), (-0.07, 0.07))
    overview = ((-0.15, 1.06), (-0.20, 0.25))
    colors = ["#24598b", "#147d7c"]
    for row, (mesh, color) in enumerate(zip(meshes, colors)):
        ax = fig.add_subplot(gs[row, 0])
        detail = fig.add_subplot(gs[row, 1])
        draw_mesh(ax, mesh, color, overview)
        draw_mesh(detail, mesh, color, zoom, closeup=True)
        ax.set_title(f"({chr(97 + row * 2)})  NACA {mesh['naca']} — full interpolation mesh",
                     loc="left", fontsize=12, fontweight="bold", pad=27)
        ax.text(0, 1.035,
                f"{mesh['ns']} stations/side  ·  {mesh['nn']} points/profile  ·  "
                f"{len(mesh['points']):,} sampling points",
                transform=ax.transAxes, fontsize=9.5, color="#596879", va="bottom")
        detail.set_title(f"({chr(98 + row * 2)})  Leading-edge detail", loc="left",
                         fontsize=11, fontweight="bold", pad=12)
        ax.add_patch(Rectangle((zoom[0][0], zoom[1][0]),
                               zoom[0][1] - zoom[0][0], zoom[1][1] - zoom[1][0],
                               fill=False, edgecolor="#bd7837", linewidth=1.15,
                               linestyle=(0, (4, 3)), zorder=5))
        ax.text(0.012, 0.96, "Detail region", color="#96602c", fontsize=8,
                va="top", transform=ax.transAxes)
        print(f"NACA {mesh['naca']}: {mesh['ns']} stations/side, {mesh['nn']} points/profile, "
              f"{len(mesh['points']):,} physical points, {mesh['nn']} metadata entries excluded; "
              f"first normal spacing/c={mesh['yn'][1]:.8g}, extent/c={mesh['yn'][-1]:.8g}")
    fig.text(0.065, 0.947, "NACA interpolation meshes", fontsize=21, fontweight="bold")
    fig.text(0.065, 0.908,
             "Stored sampling coordinates  |  Equal axis scaling  |  Matching views for both airfoils",
             fontsize=10.5, color="#596879")
    fig.text(0.065, 0.049,
             "All physical sampling points are shown; thin lines follow wall-normal profiles. "
             "Dashed boxes mark the enlarged regions.", fontsize=9, color="#596879")
    fig.text(0.065, 0.026,
             "The leading-edge profile is shared by both sides. Entries at x = −1 store wall-normal metadata and are excluded.",
             fontsize=8.5, color="#596879")
    for suffix in ("png", "pdf"):
        target = OUTPUT / f"naca4412_naca0012_mesh_comparison.{suffix}"
        fig.savefig(target, dpi=300, facecolor="white")
        print(f"Saved {target}")
    plt.close(fig)


if __name__ == "__main__":
    main()
