from pathlib import Path
import struct
import textwrap

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STL_PATH = ROOT / "car_interior.stl"
XML_PATH = Path(__file__).with_name("car_interior_hfield.xml")

SCALE = 0.05
NROW = 121
NCOL = 161
FLIP_X = False
FLIP_Y = True


def load_stl_triangles(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:512].lower():
        vertices = []
        for line in data.decode("utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) == 4 and parts[0] == "vertex":
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
        return np.asarray(vertices, dtype=np.float64).reshape(-1, 3, 3)

    triangle_count = struct.unpack_from("<I", data, 80)[0]
    triangles = np.empty((triangle_count, 3, 3), dtype=np.float64)
    offset = 84
    for tri_idx in range(triangle_count):
        offset += 12
        for vertex_idx in range(3):
            triangles[tri_idx, vertex_idx] = struct.unpack_from("<fff", data, offset)
            offset += 12
        offset += 2
    return triangles


def rasterize_top_heightfield(triangles: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    vertices = triangles.reshape(-1, 3) * SCALE
    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)

    x_min, y_min = mins[:2]
    x_max, y_max = maxs[:2]
    z_top = float(maxs[2] - mins[2])

    xs = np.linspace(x_min, x_max, NCOL)
    ys = np.linspace(y_min, y_max, NROW)
    heights = np.full((NROW, NCOL), np.nan, dtype=np.float64)

    scaled_tris = triangles * SCALE
    scaled_tris[:, :, 2] -= mins[2]

    for tri in scaled_tris:
        xy = tri[:, :2]
        z = tri[:, 2]
        min_xy = xy.min(axis=0)
        max_xy = xy.max(axis=0)

        c0 = max(0, int(np.searchsorted(xs, min_xy[0], side="left") - 1))
        c1 = min(NCOL - 1, int(np.searchsorted(xs, max_xy[0], side="right")))
        r0 = max(0, int(np.searchsorted(ys, min_xy[1], side="left") - 1))
        r1 = min(NROW - 1, int(np.searchsorted(ys, max_xy[1], side="right")))

        a, b, c = xy
        denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(denom) < 1e-12:
            continue

        for row in range(r0, r1 + 1):
            py = ys[row]
            for col in range(c0, c1 + 1):
                px = xs[col]
                w0 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / denom
                w1 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / denom
                w2 = 1.0 - w0 - w1
                if w0 >= -1e-9 and w1 >= -1e-9 and w2 >= -1e-9:
                    height = w0 * z[0] + w1 * z[1] + w2 * z[2]
                    if np.isnan(heights[row, col]) or height > heights[row, col]:
                        heights[row, col] = height

    heights = fill_missing(heights)
    heights = np.clip(heights / z_top, 0.0, 1.0)
    if FLIP_X:
        heights = np.fliplr(heights)
    if FLIP_Y:
        heights = np.flipud(heights)

    bounds = {
        "half_x": float((x_max - x_min) / 2.0),
        "half_y": float((y_max - y_min) / 2.0),
        "z_top": z_top,
        "x_center": float((x_min + x_max) / 2.0),
        "y_center": float((y_min + y_max) / 2.0),
        "z_min": float(mins[2]),
    }
    return heights, bounds


def fill_missing(heights: np.ndarray) -> np.ndarray:
    filled = heights.copy()
    rows, cols = np.indices(filled.shape)
    known = ~np.isnan(filled)
    if not known.any():
        raise RuntimeError("No height samples were generated from the STL.")

    known_points = np.column_stack((rows[known], cols[known]))
    known_values = filled[known]
    missing_points = np.column_stack((rows[~known], cols[~known]))

    for row, col in missing_points:
        distances = np.sum((known_points - (row, col)) ** 2, axis=1)
        filled[row, col] = known_values[int(np.argmin(distances))]
    return filled


def format_elevation(heights: np.ndarray) -> str:
    rows = []
    for row in heights:
        rows.append(" ".join(f"{value:.5f}" for value in row))
    return "\n                       ".join(rows)


def write_xml(heights: np.ndarray, bounds: dict[str, float]) -> None:
    elevation = format_elevation(heights)
    xml = f"""<mujoco model="car_interior_hfield">
  <compiler angle="degree"/>

  <option timestep="0.002" gravity="0 0 -9.81"/>

  <asset>
    <mesh name="car_interior" file="../../car_interior.stl" scale="{SCALE} {SCALE} {SCALE}"/>
    <hfield name="car_interior_height"
            nrow="{NROW}"
            ncol="{NCOL}"
            size="{bounds['half_x']:.6f} {bounds['half_y']:.6f} {bounds['z_top']:.6f} 0.10"
            elevation="{elevation}"/>
    <material name="interior_mat" rgba="0.55 0.58 0.62 0.45"/>
    <material name="hfield_mat" rgba="0.95 0.20 0.10 0.35"/>
    <material name="cube_mat" rgba="0.1 0.45 0.95 1"/>
  </asset>

  <worldbody>
    <light name="key" pos="0 -6 6" dir="0 0.7 -1" diffuse="0.8 0.8 0.8"/>
    <light name="fill" pos="-5 4 5" dir="0.6 -0.4 -1" diffuse="0.35 0.38 0.42"/>

    <body name="car_interior_visual" pos="0 0 {-bounds['z_min']:.6f}">
      <geom name="visual_only_mesh"
            type="mesh"
            mesh="car_interior"
            material="interior_mat"
            contype="0"
            conaffinity="0"/>
    </body>

    <geom name="hfield_collision"
          type="hfield"
          hfield="car_interior_height"
          pos="{bounds['x_center']:.6f} {bounds['y_center']:.6f} 0"
          material="hfield_mat"
          friction="1.0 0.01 0.001"/>

    <body name="collision_test_cube" pos="0 0 3.6">
      <freejoint name="cube_root"/>
      <geom name="cube" type="box" size="0.25 0.25 0.25" material="cube_mat" mass="0.5"/>
    </body>
  </worldbody>
</mujoco>
"""
    XML_PATH.write_text(textwrap.dedent(xml), encoding="utf-8")


def main() -> None:
    triangles = load_stl_triangles(STL_PATH)
    heights, bounds = rasterize_top_heightfield(triangles)
    write_xml(heights, bounds)
    print(f"Wrote {XML_PATH}")
    print(f"hfield: {NROW} rows x {NCOL} cols")
    print(f"size: {bounds['half_x']:.3f} {bounds['half_y']:.3f} {bounds['z_top']:.3f}")
    print(f"flip_x: {FLIP_X} flip_y: {FLIP_Y}")


if __name__ == "__main__":
    main()
