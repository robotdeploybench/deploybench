"""Display the policy's RGB observations in a separate GLFW window."""

import cv2
import glfw
import numpy as np
from OpenGL import GL

VIEWS = (("wrist_l", "Left wrist"), ("overhead", "Top"), ("wrist_r", "Right wrist"))


def camera_strip(images, height=176):
    blank = np.zeros_like(images["video.overhead"])
    strip = np.hstack([images.get(f"video.{role}", blank) for role, _ in VIEWS])
    strip = cv2.resize(strip, (960, height), interpolation=cv2.INTER_AREA)
    strip = cv2.copyMakeBorder(strip, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
    for i, (_, label) in enumerate(VIEWS):
        cv2.putText(strip, label, (320 * i + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return strip


class CameraPreview:
    def __init__(self, height=176):
        self.height = height
        if not glfw.init():
            raise RuntimeError("--camera-preview requires a graphical display")
        self.window = glfw.create_window(960, height + 28, "Policy cameras", None, None)
        if not self.window:
            raise RuntimeError("Could not open the policy camera preview")
        glfw.set_window_attrib(self.window, glfw.FLOATING, glfw.TRUE)
        glfw.set_window_aspect_ratio(self.window, 960, height + 28)

    def show(self, images):
        if not self.window:
            return
        glfw.poll_events()
        if glfw.window_should_close(self.window):
            self.close()
            return
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        strip = camera_strip(images, self.height)
        # MuJoCo may have an offscreen context current on this thread.
        previous = glfw.get_current_context()
        try:
            glfw.make_context_current(self.window)
            GL.glViewport(0, 0, width, height)
            GL.glRasterPos2f(-1, -1)
            GL.glPixelZoom(width / strip.shape[1], height / strip.shape[0])
            GL.glDrawPixels(strip.shape[1], strip.shape[0], GL.GL_RGB, GL.GL_UNSIGNED_BYTE, strip[::-1].copy())
            glfw.swap_buffers(self.window)
        finally:
            glfw.make_context_current(previous)

    def close(self):
        # GLFW is shared with MuJoCo, so only destroy our own window.
        if self.window:
            glfw.destroy_window(self.window)
            self.window = None
