"""Interactive-window check of the head shell: free camera aimed at the robot, then a screen grab."""
import ctypes
import os
import time

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import numpy as np
from mujoco import viewer

import config as C

model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

head = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "LINK_HEAD")
print("head body id", head, "pos", data.xpos[head])

v = viewer.launch_passive(model, data)
v.opt.geomgroup[3] = 1
v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
v.cam.lookat[:] = data.xpos[head]
v.cam.distance = 1.3
v.cam.azimuth = 35.0
v.cam.elevation = -12.0
v.sync()

time.sleep(4.0)
v.sync()
time.sleep(1.0)

out_dir = os.path.join(os.environ["TEMP"], "mj_dbg")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, "head_interactive.png")

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32


class RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


hwnd = user32.FindWindowW(None, "MuJoCo : t800pro_vision_grasp")
print("hwnd", hwnd)
user32.ShowWindow(hwnd, 9)
user32.SetForegroundWindow(hwnd)
time.sleep(1.5)
rect = RECT()
user32.GetWindowRect(hwnd, ctypes.byref(rect))
x0, y0 = rect.left, rect.top
w, h = rect.right - rect.left, rect.bottom - rect.top
hdc = user32.GetDC(hwnd)
mem = gdi32.CreateCompatibleDC(hdc)
bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
gdi32.SelectObject(mem, bmp)
gdi32.BitBlt(mem, 0, 0, w, h, hdc, 0, 0, 0x00CC0020)


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32), ("biHeight", ctypes.c_int32),
                ("biPlanes", ctypes.c_uint16), ("biBitCount", ctypes.c_uint16),
                ("biCompression", ctypes.c_uint32), ("biSizeImage", ctypes.c_uint32),
                ("biXPelsPerMeter", ctypes.c_int32), ("biYPelsPerMeter", ctypes.c_int32),
                ("biClrUsed", ctypes.c_uint32), ("biClrImportant", ctypes.c_uint32)]


info = BITMAPINFOHEADER()
info.biSize = ctypes.sizeof(BITMAPINFOHEADER)
info.biWidth, info.biHeight = w, -h
info.biPlanes, info.biBitCount = 1, 32
buf = ctypes.create_string_buffer(w * h * 4)
gdi32.GetDIBits(mem, bmp, 0, h, buf, ctypes.byref(info), 0)

import cv2

img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
cv2.imwrite(out, img[:, :, ::-1])
print("captured", w, h, "->", out)

v.close()
