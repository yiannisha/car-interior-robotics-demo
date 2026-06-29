from pathlib import Path
import importlib
import time

import mujoco


MODEL_PATH = Path(__file__).with_name("car.xml")


def drive(data: mujoco.MjData) -> None:
    """Simple throttle profile: accelerate, coast, then brake lightly."""
    if data.time < 3.0:
        data.ctrl[:] = 1.0
    elif data.time < 5.0:
        data.ctrl[:] = 0.25
    else:
        data.ctrl[:] = -0.15


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    def run_headless() -> None:
        for _ in range(3000):
            drive(data)
            mujoco.mj_step(model, data)
        print(f"Loaded {MODEL_PATH.name}; simulated {data.time:.2f}s without viewer.")

    try:
        viewer_module = importlib.import_module("mujoco.viewer")
    except Exception:
        run_headless()
        return

    try:
        with viewer_module.launch_passive(model, data) as viewer:
            viewer.cam.fixedcamid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "follow")
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED

            while viewer.is_running() and data.time < 8.0:
                step_start = time.time()
                drive(data)
                mujoco.mj_step(model, data)
                viewer.sync()

                elapsed = time.time() - step_start
                if elapsed < model.opt.timestep:
                    time.sleep(model.opt.timestep - elapsed)
    except RuntimeError as exc:
        if "mjpython" not in str(exc):
            raise
        print("MuJoCo viewer on macOS needs: ./venv/bin/mjpython examples/car_workspace/run_car.py")
        run_headless()


if __name__ == "__main__":
    main()
