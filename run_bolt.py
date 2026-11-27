import mujoco
import numpy as np
from PIL import Image

model = mujoco.MjModel.from_xml_path("bolt_scene.xml")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

W, H = 640, 480
renderer = mujoco.Renderer(model, height=H, width=W)
cam = "wrist_cam"

# 1. Render what the wrist camera sees: color, depth, and segmentation.
renderer.update_scene(data, camera=cam)
rgb = renderer.render()
Image.fromarray(rgb).save("wrist_rgb.png")

renderer.enable_depth_rendering()
renderer.update_scene(data, camera=cam)
depth = renderer.render() # meters from the camera
renderer.disable_depth_rendering()
Image.fromarray((255 * (1 - depth / depth.max())).astype(np.uint8)).save("wrist_depth.png")

renderer.enable_segmentation_rendering()
renderer.update_scene(data, camera=cam)
seg = renderer.render()[..., 0] # geom id per pixel
renderer.disable_segmentation_rendering()

# 2. "Pick" the bolt head. Here we cheat with the segmentation image.
# Later, a vision model looks at wrist_rgb.png and returns this pixel.
head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bolt_head")
ys, xs = np.nonzero(seg == head_id)
u, v = int(xs.mean()), int(ys.mean())
print(f"bolt head at pixel ({u}, {v})")

# 3. Locate: back-project that pixel with its depth into world coordinates.
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
fovy = np.deg2rad(model.cam_fovy[cam_id])
f = 0.5 * H / np.tan(fovy / 2)
z = depth[v, u]
x_cam = (u - W / 2) * z / f
y_cam = -(v - H / 2) * z / f
p_cam = np.array([x_cam, y_cam, -z]) # MuJoCo cameras look down -z
R = data.cam_xmat[cam_id].reshape(3, 3)
p_world = data.cam_xpos[cam_id] + R @ p_cam
true = data.geom_xpos[head_id]
print(f"estimated bolt head: {np.round(p_world, 4)}")
print(f"true bolt head: {np.round(true, 4)}")
print(f"error: {1000 * np.linalg.norm(p_world - true):.1f} mm (top surface vs center)")

# 4. Loosen: apply counterclockwise torque and watch the bolt back out.
turn = model.joint("bolt_turn").qposadr[0]
travel = model.joint("bolt_travel").qposadr[0]
data.ctrl[0] = 0.2 # N*m, counterclockwise = loosen
for step in range(3000):
    mujoco.mj_step(model, data)
    if step % 500 == 0:
        print(f"t={data.time:.1f}s turns={data.qpos[turn] / (2 * np.pi):.2f} "
              f"raised={1000 * data.qpos[travel]:.2f} mm")

renderer.update_scene(data, camera=cam)
Image.fromarray(renderer.render()).save("wrist_rgb_after.png")
print("saved wrist_rgb.png, wrist_depth.png, wrist_rgb_after.png")