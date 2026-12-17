"""MJWarp 4.0.1 batch rendering of rigid poses. Never advance GPU physics here."""

from collections import Counter
from time import perf_counter

import mujoco_warp as mjw
import numpy as np
import warp as wp

from .trajectory import Playback


class WarpPlayback(Playback):
    def __init__(self, env, cameras, batch_size):
        super().__init__(env)
        if not wp.get_device().is_cuda:
            raise RuntimeError("The MJWarp collector needs a CUDA device")
        m = self.model
        if m.nflex:
            raise ValueError("Rigid trajectories cannot reproduce flex vertices")
        self.batch_size = batch_size
        self.stats = Counter()
        self.cameras = dict(cameras)
        self.device_model = mjw.put_model(m)
        # Classic GL projects the entire calibrated sensor into the viewport.
        # MJWarp 4.0.1 crops intrinsics to its aspect ratio. Preserve each axis'
        # angular extent when generating rays for the 4:3 export.
        import copy

        optics = copy.copy(m)
        for name in cameras.values():
            i = m.camera(name).id
            w, h = m.cam_sensorsize[i]
            if w and h:
                scale = np.minimum([1, 1], [h * 4 / (3 * w), w * 3 / (4 * h)])
                optics.cam_intrinsic[i] *= np.tile(scale, 2)
        self.context = mjw.create_render_context(
            optics,
            nworld=batch_size,
            cam_res=(320, 240),
            cam_active=list(cameras.values()),
            render_rgb=True,
            render_depth=False,
            render_seg=False,
            use_textures=True,
            use_shadows=True,
        )
        # No contacts or constraint rows are solved. Only pose buffers are populated.
        self.batch = mjw.make_data(m, nworld=batch_size, nconmax=1, njmax=1)
        self.host = {}
        for key in ("geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat", "light_xpos", "light_xdir"):
            shape = getattr(self.data, key).shape
            self.host[key] = np.zeros((batch_size, *shape), dtype=np.float32)

    def render(self, rows, cameras):
        if cameras != self.cameras:
            raise ValueError("Camera set changed during batch rendering")
        n = len(rows["qpos"])
        for start in range(0, n, self.batch_size):
            size = min(n - start, self.batch_size)
            t = perf_counter()
            for j in range(size):
                hidden = self.restore(rows, start + j)
                for key, values in self.host.items():
                    values[j] = getattr(self.data, key)
                # Group filtering is fixed when the BVH is built. Remove parked parts
                # from all view and shadow rays independently in every world.
                self.host["geom_xpos"][j, hidden] = (0, 0, -1000)
            self.stats["kinematics"] += perf_counter() - t
            t = perf_counter()
            for key, values in self.host.items():
                buf = getattr(self.batch, key)
                buf.assign(values.reshape(*values.shape[:2], 3, 3) if key.endswith("xmat") else values)
            wp.synchronize_device()
            self.stats["upload"] += perf_counter() - t
            t = perf_counter()
            mjw.refit_bvh(self.device_model, self.batch, self.context)
            mjw.render(self.device_model, self.batch, self.context)
            wp.synchronize_device()
            self.stats["render"] += perf_counter() - t
            t = perf_counter()
            rgba = self.context.rgb_data.numpy().reshape(self.batch_size, len(cameras), 240, 320)
            # MJWarp packs 0xAARRGGBB, with camera slots in cam_active order.
            rgb = rgba[:size].astype("<u4", copy=False).view(np.uint8).reshape(size, len(cameras), 240, 320, 4)
            rgb = np.ascontiguousarray(rgb[..., 2::-1])
            self.stats["download_unpack"] += perf_counter() - t
            for images in rgb:
                yield dict(zip(cameras, images, strict=True))
