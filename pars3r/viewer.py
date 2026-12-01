"""Local, interactive point-cloud and part viewer for a prepared ParS3R scene."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np

from .export import label_palette

if TYPE_CHECKING:
    import viser

    from .viewer_data import ViewerData


def _scene_bounds(points: np.ndarray, cameras: np.ndarray) -> tuple[np.ndarray, float]:
    # Fit to the body of the cloud, not a few dubious depths. Include camera
    # centers separately so they don't disappear among thousands of points.
    low, high = np.percentile(cameras, [2, 98], axis=0)
    if len(points):
        sample = points[:: max(1, (len(points) + 8191) // 8192)]
        p_low, p_high = np.percentile(sample, [2, 98], axis=0)
        low, high = np.minimum(low, p_low), np.maximum(high, p_high)
    return (low + high) / 2, float(np.linalg.norm(high - low) / 2) or 1.0


def populate_viewer(server: viser.ViserServer, data: ViewerData, *, max_points: int) -> None:
    """Populate an existing Viser server; filters are shared, camera movement is per-client."""
    from viser.transforms import SO3

    server.gui.configure_theme(control_layout="collapsible", show_share_button=False)
    server.gui.add_markdown("### ParS3R\nDrag to orbit. Click a camera to see its viewpoint.")

    frames = {f"{i + 1}: {Path(view.source).name}": i for i, view in enumerate(data.views)}
    levels = {}
    for i, (ratio, masks) in enumerate(data.masks.items()):
        count = int(masks.max()) + 1
        unit = "part" if count == 1 else "parts"
        levels[f"Level {i + 1} · {count} {unit} (ratio {ratio:g})"] = (
            masks.reshape(-1), label_palette(count)
        )
    mode = server.gui.add_dropdown("Color by", ("RGB", *levels), initial_value="RGB")
    frame = server.gui.add_dropdown("Frame", ("All frames", *frames), initial_value="All frames")
    cutoff = server.gui.add_slider(
        "Confidence percentile", min=0, max=100, step=1, initial_value=25,
        hint="Keep points at or above the global confidence percentile. Equal scores are kept together.",
    )
    show_cameras = server.gui.add_checkbox("Show cameras", initial_value=True)
    overview = server.gui.add_button("Return to overview", hint="Reset only your viewpoint.")

    xyz = data.points.reshape(-1, 3)
    rgb = data.rgb.reshape(-1, 3)
    selection = (frames.get(frame.value), cutoff.value)
    ids = data.indices(*selection, max_points=max_points)
    points = xyz[ids]
    rotations = data.extrinsics[:, :, :3].transpose(0, 2, 1)
    centers = -(rotations @ data.extrinsics[:, :, 3:4])[:, :, 0]
    center, radius = _scene_bounds(points, centers)
    point_size = float(radius * np.clip(2 / np.sqrt(max(len(ids), 1)), 0.002, 0.025))

    def add_cloud(positions: np.ndarray, colors: np.ndarray) -> viser.PointCloudHandle:
        return server.scene.add_point_cloud(
            "/points", points=positions, colors=colors, precision="float32",
            point_size=point_size, point_shape="circle", point_shading="flat",
        )

    cloud = add_cloud(points, rgb[ids]) if len(ids) else None
    color_mode = "RGB"

    def status_line() -> str:
        view, _ = selection
        source = "All frames" if view is None else f"Frame {view + 1}"
        unit = "point" if len(ids) == 1 else "points"
        return f"**{len(ids):,} {unit}** · {source} · {color_mode}"

    status = server.gui.add_markdown(status_line())
    draw_lock = Lock()

    @mode.on_update
    @cutoff.on_update
    @frame.on_update
    def update_cloud(_) -> None:
        nonlocal ids, cloud, selection, color_mode
        # Synchronous Viser callbacks can overlap in its worker pool. Draw one
        # consistent snapshot, always reading the latest controls under lock.
        with draw_lock:
            requested = (frames.get(frame.value), cutoff.value)
            requested_mode = mode.value
            new_geometry = requested != selection
            if not new_geometry and requested_mode == color_mode:
                return
            if new_geometry:
                ids = data.indices(*requested, max_points=max_points)
            selection, color_mode = requested, requested_mode
            with server.atomic():
                if len(ids):
                    if color_mode == "RGB":
                        colors = rgb[ids]
                    else:
                        labels, palette = levels[color_mode]
                        colors = palette[labels[ids]]
                    if cloud is None:
                        cloud = add_cloud(xyz[ids], colors)
                    else:
                        if new_geometry:
                            cloud.points = xyz[ids]
                        cloud.colors = colors
                elif cloud is not None:
                    cloud.remove()
                    cloud = None
                status.content = status_line()

    up = -rotations[0, :, 1]
    position = center + radius * (rotations[0] @ np.array([0.9, -0.55, -2.1]))
    overview_fov = float(np.deg2rad(60))
    near, far = radius * 0.001, radius * 1000
    server.scene.set_up_direction(up)
    initial = server.initial_camera
    initial.up, initial.position, initial.look_at = up, position, center
    initial.fov, initial.near, initial.far = overview_fov, near, far

    def reset(client: viser.ClientHandle) -> None:
        with client.atomic():
            camera = client.camera
            camera.position, camera.look_at, camera.up_direction = position, center, up
            camera.fov, camera.near, camera.far = overview_fov, near, far

    # Updating initial_camera alone does not move clients that arrived while
    # the server was being populated.
    for client in server.get_clients().values():
        reset(client)

    @overview.on_click
    def reset_view(event: viser.GuiEvent) -> None:
        if event.client is not None:
            reset(event.client)

    cameras = server.scene.add_frame("/cameras", show_axes=False)
    height, width = data.rgb.shape[1:3]
    frustum_depth = radius * 0.065

    def add_camera(i: int) -> None:
        rotation, eye, k = rotations[i], centers[i], data.intrinsics[i]
        # Viser supports symmetric pinholes, matching the centered model-grid
        # intrinsics. The plane aspect uses both focals, even when fx != fy.
        half_x, half_y = width / (2 * k[0, 0]), height / (2 * k[1, 1])
        fov = float(2 * np.arctan(half_y))
        # Viser volume-normalizes its frustums: choose an actual plane depth
        # in scene units so we can clip the texture when viewing from its eye.
        scale = float(frustum_depth * np.cbrt(half_x * half_y / 3))
        handle = server.scene.add_camera_frustum(
            f"/cameras/frame_{i + 1}", fov=fov, aspect=float(half_x / half_y),
            scale=scale, image=data.rgb[i], wxyz=SO3.from_matrix(rotation).wxyz,
            position=eye, color=(70, 154, 222), cast_shadow=False, receive_shadow=False,
        )

        @handle.on_click
        def go_to_camera(event: viser.SceneNodePointerEvent) -> None:
            forward = rotation[:, 2]
            distance = max(float((center - eye) @ forward), radius * 0.25)
            with event.client.atomic():
                camera = event.client.camera
                camera.position = eye
                camera.look_at = eye + forward * distance
                camera.up_direction = -rotation[:, 1]
                camera.fov = fov
                camera.near = frustum_depth * 1.01

    for i in range(len(data.views)):
        add_camera(i)

    @show_cameras.on_update
    def toggle_cameras(_) -> None:
        cameras.visible = show_cameras.value
