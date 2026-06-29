from pathlib import Path
import importlib
import os
import sys
import time

import mujoco


MODEL_PATH = Path(__file__).with_name("car_interior.xml")
CUBE_START_POS = (0.0, 0.0, 3.2)
CUBE_START_QUAT = (1.0, 0.0, 0.0, 0.0)
RESET_INTERVAL = 5.0


def reset_cube(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_root")
    qpos_adr = model.jnt_qposadr[joint_id]
    qvel_adr = model.jnt_dofadr[joint_id]

    data.qpos[qpos_adr : qpos_adr + 7] = [*CUBE_START_POS, *CUBE_START_QUAT]
    data.qvel[qvel_adr : qvel_adr + 6] = 0.0
    mujoco.mj_forward(model, data)


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    if sys.platform == "darwin" and "MJPYTHON_BIN" not in os.environ:
        print("MuJoCo viewer on macOS needs:")
        print("./venv/bin/mjpython examples/car_interior_stl_viewer/run_viewer.py")
        for _ in range(1000):
            mujoco.mj_step(model, data)
        print(f"Loaded {MODEL_PATH.name}; simulated {data.time:.2f}s without viewer.")
        return

    try:
        viewer_module = importlib.import_module("mujoco.viewer")
        reset_cube(model, data)
        next_reset = RESET_INTERVAL

        with viewer_module.launch_passive(model, data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.0, 0.0, 1.1]
            viewer.cam.distance = 6.0
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -25

            while viewer.is_running():
                step_start = time.time()

                if data.time >= next_reset:
                    reset_cube(model, data)
                    next_reset += RESET_INTERVAL

                mujoco.mj_step(model, data)
                viewer.sync()

                elapsed = time.time() - step_start
                if elapsed < model.opt.timestep:
                    time.sleep(model.opt.timestep - elapsed)
    except RuntimeError as exc:
        if "mjpython" not in str(exc):
            raise
        print("MuJoCo viewer on macOS needs:")
        print("./venv/bin/mjpython examples/car_interior_stl_viewer/run_viewer.py")
        for _ in range(1000):
            mujoco.mj_step(model, data)
        print(f"Loaded {MODEL_PATH.name}; simulated {data.time:.2f}s without viewer.")


if __name__ == "__main__":
    main()
