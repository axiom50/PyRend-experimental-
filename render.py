"""pygame-ce renderer for 2D sprites and perspective-projected 3D meshes."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .components import (
    Camera2D,
    Camera3D,
    Color,
    DirectionalLight,
    MeshRenderer,
    Sprite,
    Transform,
)
from .ecs import Scene
from .math3d import Vector3, rotate_euler

if TYPE_CHECKING:
    from pygame import Surface


def rotate(vector: Vector3, degrees: Vector3) -> Vector3:
    return rotate_euler(vector, degrees)


class Renderer:
    def __init__(self, surface: Surface, *, render_scale: float = 0.5) -> None:
        if not 0 < render_scale <= 1:
            raise ValueError("3D render scale must be greater than 0 and at most 1")
        self.surface = surface
        self.render_scale = render_scale
        self._images: dict[str, Surface] = {}
        self._depth_buffer: np.ndarray | None = None
        self._scaled_surface: Surface | None = None
        self._upscaled_surface: Surface | None = None

    def render(
        self,
        scene: Scene,
        *,
        present: bool = True,
        render_2d: bool = True,
        render_3d: bool = True,
    ) -> None:
        import pygame

        background = scene.background
        self.surface.fill(_pygame_color(background) if isinstance(background, Color) else (20, 22, 30))
        cameras_3d = [(e, c, t) for e, c, t in scene.query(Camera3D, Transform) if c.primary]
        cameras_2d = [(e, c, t) for e, c, t in scene.query(Camera2D, Transform) if c.primary]
        if render_3d and cameras_3d:
            if self.render_scale == 1:
                self._draw_3d(scene, cameras_3d[0][1], cameras_3d[0][2])
            else:
                width, height = self.surface.get_size()
                scaled_size = (
                    max(1, round(width * self.render_scale)),
                    max(1, round(height * self.render_scale)),
                )
                if self._scaled_surface is None or self._scaled_surface.get_size() != scaled_size:
                    self._scaled_surface = pygame.Surface(scaled_size)
                if self._upscaled_surface is None or self._upscaled_surface.get_size() != (width, height):
                    self._upscaled_surface = pygame.Surface((width, height))
                self._scaled_surface.fill(
                    _pygame_color(background) if isinstance(background, Color) else (20, 22, 30)
                )
                full_surface = self.surface
                self.surface = self._scaled_surface
                try:
                    self._draw_3d(scene, cameras_3d[0][1], cameras_3d[0][2])
                finally:
                    self.surface = full_surface
                pygame.transform.smoothscale(
                    self._scaled_surface, (width, height), self._upscaled_surface
                )
                full_surface.blit(self._upscaled_surface, (0, 0))
        if render_2d:
            self._draw_2d(scene, cameras_2d[0][1:] if cameras_2d else None)
        if present:
            pygame.display.flip()

    def _draw_2d(self, scene: Scene, camera: tuple[Camera2D, Transform] | None) -> None:
        import pygame

        width, height = self.surface.get_size()
        cam, cam_transform = camera if camera else (None, None)
        zoom = cam.zoom if cam else 1.0
        cam_x = cam_transform.world_position.x if cam_transform else 0
        cam_y = cam_transform.world_position.y if cam_transform else 0
        sprites = [(e, s, t) for e, s, t in scene.query(Sprite, Transform)]
        for _, sprite, transform in sorted(sprites, key=lambda item: item[1].layer):
            world_position = transform.world_position
            world_scale = transform.world_scale
            w = max(1, round(sprite.size[0] * abs(world_scale.x) * zoom))
            h = max(1, round(sprite.size[1] * abs(world_scale.y) * zoom))
            center = (
                round((world_position.x - cam_x) * zoom + width / 2),
                round(-(world_position.y - cam_y) * zoom + height / 2),
            )
            if sprite.image:
                image_path = str(Path(sprite.image).resolve())
                if image_path not in self._images:
                    self._images[image_path] = pygame.image.load(image_path).convert_alpha()
                image = pygame.transform.scale(self._images[image_path], (w, h))
                if sprite.color != Color(255, 255, 255):
                    image = image.copy()
                    image.fill(_pygame_color(sprite.color), special_flags=pygame.BLEND_RGBA_MULT)
                self.surface.blit(image, image.get_rect(center=center))
            elif sprite.shape == "circle":
                pygame.draw.ellipse(
                    self.surface, _pygame_color(sprite.color),
                    pygame.Rect(center[0] - w // 2, center[1] - h // 2, w, h),
                )
            else:
                pygame.draw.rect(
                    self.surface, _pygame_color(sprite.color),
                    pygame.Rect(center[0] - w // 2, center[1] - h // 2, w, h),
                )

    def _draw_3d(self, scene: Scene, camera: Camera3D, camera_transform: Transform) -> None:
        import pygame

        width, height = self.surface.get_size()
        focal = camera.focal_length(height)
        if self._depth_buffer is None or self._depth_buffer.shape != (width, height):
            self._depth_buffer = np.zeros((width, height), dtype=np.float32)
        else:
            self._depth_buffer.fill(0)
        camera_inverse = camera_transform.world_rotation_quaternion.conjugate()
        light_entries = [(light, transform) for _, light, transform in scene.query(DirectionalLight, Transform)]
        if light_entries:
            light, light_transform = light_entries[0]
            world_light_direction = light_transform.world_rotation_quaternion.rotate(light.direction)
            light_direction = camera_inverse.rotate(world_light_direction).normalized()
            light_color, light_intensity = light.color, light.intensity
        else:
            light_direction = Vector3(-0.4, 0.8, -0.6).normalized()
            light_color, light_intensity = Color(255, 255, 255), 1.0

        pixels = pygame.surfarray.pixels3d(self.surface)
        try:
            for _, renderer, transform in scene.query(MeshRenderer, Transform):
                mesh = renderer.mesh
                vertices: list[Vector3] = []
                world_rotation = transform.world_rotation_quaternion
                for vertex in mesh.vertices:
                    scaled = vertex.component_mul(transform.world_scale)
                    world = world_rotation.rotate(scaled) + transform.world_position
                    view = camera_inverse.rotate(world - camera_transform.world_position)
                    vertices.append(view)
                for triangle, base_color in zip(mesh.triangles, mesh.colors):
                    clipped = _clip_near([vertices[index] for index in triangle], camera.near, camera.far)
                    if len(clipped) < 3:
                        continue
                    for index in range(1, len(clipped) - 1):
                        tri = (clipped[0], clipped[index], clipped[index + 1])
                        normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalized()
                        diffuse = abs(normal.dot(light_direction))
                        brightness = 0.18 + min(1.0, diffuse * light_intensity) * 0.82
                        color = _lit_color(_tint(base_color, renderer.tint), light_color, brightness)
                        projected = tuple(
                            (
                                width / 2 + vertex.x * focal / vertex.z,
                                height / 2 - vertex.y * focal / vertex.z,
                                vertex.z,
                            )
                            for vertex in tri
                        )
                        _rasterize_triangle_numpy(
                            pixels,
                            self._depth_buffer,
                            width,
                            height,
                            projected,
                            (color.r, color.g, color.b),
                        )
        finally:
            del pixels


def _clip_near(vertices: list[Vector3], near: float, far: float) -> list[Vector3]:
    clipped = vertices
    for plane, keep_greater in ((near, True), (far, False)):
        output: list[Vector3] = []
        if not clipped:
            break
        previous = clipped[-1]
        previous_inside = previous.z >= plane if keep_greater else previous.z <= plane
        for current in clipped:
            current_inside = current.z >= plane if keep_greater else current.z <= plane
            if current_inside != previous_inside:
                denominator = current.z - previous.z
                if denominator:
                    t = (plane - previous.z) / denominator
                    intersection = previous + (current - previous) * t
                    output.append(Vector3(intersection.x, intersection.y, plane))
            if current_inside:
                output.append(current)
            previous, previous_inside = current, current_inside
        clipped = output
    return clipped


def _tint(color: Color, tint: Color) -> Color:
    return Color(
        color.r * tint.r // 255,
        color.g * tint.g // 255,
        color.b * tint.b // 255,
        color.a * tint.a // 255,
    )


def _lit_color(color: Color, light: Color, brightness: float) -> Color:
    return Color(
        min(255, round(color.r * light.r / 255 * brightness)),
        min(255, round(color.g * light.g / 255 * brightness)),
        min(255, round(color.b * light.b / 255 * brightness)),
        color.a,
    )


def _rasterize_triangle_numpy(
    pixels: np.ndarray,
    depth_buffer: np.ndarray,
    width: int,
    height: int,
    triangle: tuple[tuple[float, float, float], ...],
    color: tuple[int, int, int],
) -> None:
    x0, y0, z0 = triangle[0]
    x1, y1, z1 = triangle[1]
    x2, y2, z2 = triangle[2]
    denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denominator) < 1e-8:
        return
    min_y = max(0, int(min(y0, y1, y2) - 0.5))
    max_y = min(height - 1, int(max(y0, y1, y2) + 0.5))
    inverse_z = (1 / z0, 1 / z1, 1 / z2)
    for y in range(min_y, max_y + 1):
        sample_y = y + 0.5
        intersections = []
        for ax, ay, bx, by in ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
            if (ay <= sample_y < by) or (by <= sample_y < ay):
                intersections.append(ax + (sample_y - ay) * (bx - ax) / (by - ay))
        if len(intersections) < 2:
            continue
        start_x = max(0, int(min(intersections) - 0.5))
        end_x = min(width - 1, int(max(intersections) + 0.5))
        if start_x > end_x:
            continue
        xs = np.arange(start_x, end_x + 1, dtype=np.intp)
        sample_x = xs + 0.5
        weight_a = (
            (y1 - y2) * (sample_x - x2) + (x2 - x1) * (sample_y - y2)
        ) / denominator
        weight_b = (
            (y2 - y0) * (sample_x - x2) + (x0 - x2) * (sample_y - y2)
        ) / denominator
        weight_c = 1 - weight_a - weight_b
        inside = (weight_a >= -1e-8) & (weight_b >= -1e-8) & (weight_c >= -1e-8)
        inverse_depth_values = (
            weight_a * inverse_z[0] + weight_b * inverse_z[1] + weight_c * inverse_z[2]
        )
        visible = inside & (inverse_depth_values > depth_buffer[xs, y])
        if np.any(visible):
            visible_xs = xs[visible]
            depth_buffer[visible_xs, y] = inverse_depth_values[visible]
            pixels[visible_xs, y] = color


def _pygame_color(color: Color) -> tuple[int, int, int, int]:
    return color.r, color.g, color.b, color.a
