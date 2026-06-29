# Car Interior HField

This example keeps `car_interior.stl` as a visual-only mesh and uses a generated MuJoCo heightfield as the collision surface.

Regenerate the heightfield XML:

```bash
./venv/bin/python examples/car_interior_hfield/generate_hfield.py
```

Run the interactive viewer:

```bash
./venv/bin/mjpython examples/car_interior_hfield/run_viewer.py
```

The heightfield is a top-down approximation. It can avoid the STL convex-hull lid, but it cannot represent vertical walls, overhangs, or multiple heights at the same `(x, y)` position.
