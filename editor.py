"""Docked visual scene editor inspired by common game-engine workflows."""

from __future__ import annotations

import argparse
from math import atan2, degrees, exp, radians, tan
from pathlib import Path

from .components import (
    AmbientLight,
    Camera2D,
    Camera3D,
    Color,
    DirectionalLight,
    MeshRenderer,
    PointLight,
    RigidBody2D,
    Sprite,
    SpotLight,
    Transform,
)
from .ecs import Entity, Scene
from .input import Input
from .math3d import Vector3, rotate_euler
from .primitives import cube, plane, sphere, cylinder
from .gpu import GpuRenderer
from .render import Renderer
from .sceneio import load_scene, save_scene, scene_to_dict, scene_from_dict

BG = (29, 31, 37)
PANEL = (37, 39, 46)
PANEL_DARK = (24, 26, 31)
LINE = (55, 58, 67)
TEXT = (218, 220, 226)
MUTED = (151, 155, 165)
ACCENT = (66, 130, 220)


def create_starter_scene() -> Scene:
    scene = Scene("Main", background=Color(31, 36, 48))
    camera_2d = Entity("Camera2D")
    camera_2d.add(Transform())
    camera_2d.add(Camera2D())
    scene.add(camera_2d)
    camera_3d = Entity("Camera3D")
    camera_3d.add(Transform(position=Vector3(0, 2, -8), rotation=Vector3(10, 0, 0)))
    camera_3d.add(Camera3D())
    scene.add(camera_3d)
    light = Entity("Sun")
    light.add(Transform())
    light.add(DirectionalLight())
    scene.add(light)
    ambient = Entity("Ambient")
    ambient.add(Transform())
    ambient.add(AmbientLight())
    scene.add(ambient)
    ground = Entity("Ground")
    ground.add(Transform(position=Vector3(0, -1, 3)))
    ground.add(MeshRenderer(plane(16, Color(65, 81, 92))))
    scene.add(ground)
    sprite = Entity("Sprite2D")
    sprite.add(Transform(position=Vector3(-100, 0, 0)))
    sprite.add(Sprite(Color(81, 176, 255), (72, 72)))
    scene.add(sprite)
    box = Entity("Cube")
    box.add(Transform(position=Vector3(-1.2, -0.2, 3)))
    box.add(MeshRenderer(cube(1.5, Color(255, 171, 82))))
    scene.add(box)
    ball = Entity("Sphere")
    ball.add(Transform(position=Vector3(1.1, -0.1, 3)))
    ball.add(MeshRenderer(sphere(0.9, Color(82, 166, 242))))
    scene.add(ball)
    return scene


class SceneEditor:
    def __init__(
        self,
        *,
        scene_path: str | Path | None = None,
        resolution: tuple[int, int] | None = None,
        target_fps: int = 0,
    ):
        if target_fps < 0:
            raise ValueError("Target FPS cannot be negative")
        self.project_dir = Path.cwd()
        self.scene_path = Path(scene_path) if scene_path else self.project_dir / "project.scene.json"
        self.scene = load_scene(self.scene_path) if self.scene_path.exists() else create_starter_scene()
        self.resolution = resolution
        self.target_fps = target_fps
        self.selected: Entity | None = self.scene.entities[0] if self.scene.entities else None
        self.mode = "3D"
        self.playing = False
        self.input = Input()
        self.messages = [
            "PyForge Editor — F6 : lancer / arrêter | Ctrl+S : sauvegarder",
            f"Projet : {self.project_dir}",
        ]
        self._play_snapshot: dict | None = None
        self._running = False
        self._accumulator = 0.0
        self._buttons: dict[str, object] = {}
        self._tree_rows: list[tuple[object, Entity]] = []
        self._file_rows: list[tuple[object, Path]] = []
        self._inspector_actions: list[tuple[object, str]] = []
        self._clock = None
        self._renderer: Renderer | None = None
        self._gpu_renderer: GpuRenderer | None = None
        self._process = None
        self._fps = 0.0
        self._ram_bytes = 0
        self._ram_sample_time = 0.0
        self._viewport_rect = None
        self._camera_drag_last: tuple[int, int] | None = None
        self._view_target = Vector3(0, 0, 3)
        self._gizmo_handles: list[tuple[Vector3, tuple[float, float], tuple[float, float], float]] = []
        self._light_markers: list[tuple[tuple[int, int], Entity]] = []
        self._gizmo_drag: tuple[
            Vector3,
            Vector3,
            tuple[int, int],
            tuple[float, float],
            float,
            float,
        ] | None = None

    def run(self) -> None:
        import pygame
        import psutil

        pygame.init()
        try:
            display = pygame.display.Info()
            fullscreen = self.resolution is None
            self.resolution = self.resolution or (
                max(1, display.current_w),
                max(1, display.current_h),
            )
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
            pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
            flags = pygame.OPENGL | pygame.DOUBLEBUF
            if fullscreen:
                flags |= pygame.FULLSCREEN
            pygame.display.set_mode(self.resolution, flags, vsync=0)
            self.resolution = pygame.display.get_window_size()
            pygame.display.set_caption("PyForge Editor — OpenGL")
            self._gpu_renderer = GpuRenderer(self.resolution)
            ui_surface = pygame.Surface(self.resolution, pygame.SRCALPHA, 32)
            clock = pygame.time.Clock()
            self._clock = clock
            self._process = psutil.Process()
            self._running = True
            ui_refresh_elapsed = 1.0
            while self._running:
                dt = min(clock.tick(self.target_fps) / 1000, 0.1)
                self._fps = clock.get_fps()
                ui_refresh_elapsed += dt
                self._ram_sample_time += dt
                if self._ram_sample_time >= 0.5:
                    self._ram_bytes = self._process.memory_info().rss
                    self._ram_sample_time = 0
                self.input.begin_frame()
                for event in pygame.event.get():
                    self.input.process(event, pygame)
                    self._handle_event(event, pygame, self.resolution)
                self._move_camera(pygame.key.get_pressed(), dt, pygame)
                if self.playing:
                    self.scene.update(dt)
                    self._accumulator += dt
                    while self._accumulator >= 1 / 60:
                        self.scene.fixed_update(1 / 60)
                        self._accumulator -= 1 / 60
                refresh_overlay = ui_refresh_elapsed >= 0.1
                if refresh_overlay:
                    self._draw(ui_surface, draw_scene=False)
                    ui_refresh_elapsed = 0.0
                viewport = tuple(self._viewport_rect)
                self._gpu_renderer.render(
                    self.scene,
                    viewport=viewport,
                    render_2d=self.mode == "2D",
                    render_3d=self.mode == "3D",
                    present=False,
                )
                self._gpu_renderer.draw_overlay(ui_surface, update_surface=refresh_overlay)
        finally:
            if self._gpu_renderer is not None:
                self._gpu_renderer.release()
                self._gpu_renderer = None
            pygame.quit()

    def _handle_event(self, event: object, pygame: object, size: tuple[int, int]) -> None:
        if event.type == pygame.QUIT:
            self._running = False
            return
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE and self.playing:
                self._toggle_play()
            elif event.key == pygame.K_F6:
                self._toggle_play()
            elif event.key == pygame.K_s and event.mod & pygame.KMOD_CTRL:
                self._save()
            elif event.key == pygame.K_DELETE and self.selected:
                if self.selected in self.scene.entities:
                    self.selected.destroy()
                    self.selected = None
                    self._log("Entité supprimée.")
            elif event.key == pygame.K_f and self.selected and self.selected.get(Transform):
                self._view_target = self.selected.require(Transform).world_position
            elif not self.playing and self.selected and event.key in (
                pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN,
            ):
                transform = self.selected.get(Transform)
                if transform:
                    step = 10 if event.mod & pygame.KMOD_SHIFT else 1
                    dx = step * (event.key == pygame.K_RIGHT) - step * (event.key == pygame.K_LEFT)
                    dy = step * (event.key == pygame.K_UP) - step * (event.key == pygame.K_DOWN)
                    transform.position = transform.position + Vector3(dx, dy, 0)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            if self.mode == "3D" and self._viewport_rect and self._viewport_rect.collidepoint(event.pos):
                self._camera_drag_last = event.pos
            return
        if event.type == pygame.MOUSEBUTTONUP and event.button == 3:
            self._camera_drag_last = None
            return
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._gizmo_drag = None
            return
        if event.type == pygame.MOUSEMOTION and self._gizmo_drag is not None:
            self._drag_gizmo(event.pos)
            return
        if event.type == pygame.MOUSEMOTION and self._camera_drag_last is not None:
            dx = event.pos[0] - self._camera_drag_last[0]
            dy = event.pos[1] - self._camera_drag_last[1]
            self._camera_drag_last = event.pos
            self._orbit_camera(dx, dy)
            return
        if event.type == pygame.MOUSEWHEEL:
            self._zoom_camera(event.y)
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            point = event.pos
            for name, rect in self._buttons.items():
                if rect.collidepoint(point):
                    self._activate(name)
                    return
            for rect, entity in self._tree_rows:
                if rect.collidepoint(point):
                    self.selected = entity
                    return
            for rect, path in self._file_rows:
                if rect.collidepoint(point):
                    if path.suffix == ".json" and path.name.endswith(".scene.json"):
                        self.scene_path = path
                        self._load()
                    else:
                        self._log(f"Ressource sélectionnée : {path.name}")
                    return
            for rect, action in self._inspector_actions:
                if rect.collidepoint(point):
                    self._nudge(action)
                    return
            if self.mode == "3D" and not self.playing and self._viewport_rect:
                if self._viewport_rect.collidepoint(point):
                    if not self._pick_gizmo_axis(point):
                        self.selected = self._pick_scene_entity(point)
                    return

    def _activate(self, name: str) -> None:
        if name == "play":
            self._toggle_play()
        elif name == "save":
            self._save()
        elif name == "add_sprite":
            entity = Entity(f"Sprite{len(self.scene.entities)}")
            entity.add(Transform())
            entity.add(Sprite(Color(90, 190, 255)))
            self.scene.add(entity)
            self.selected = entity
            self._log(f"Ajouté : {entity.name}")
        elif name == "add_cube":
            entity = Entity(f"Cube{len(self.scene.entities)}")
            entity.add(Transform(position=Vector3(0, 0, 3)))
            entity.add(MeshRenderer(cube()))
            self.scene.add(entity)
            self.selected = entity
            self._log(f"Ajouté : {entity.name}")
        elif name == "add_sphere":
            entity = Entity(f"Sphere{len(self.scene.entities)}")
            entity.add(Transform(position=Vector3(0, 0, 3)))
            entity.add(MeshRenderer(sphere()))
            self.scene.add(entity)
            self.selected = entity
            self._log(f"Ajouté : {entity.name}")
        elif name == "add_cylinder":
            entity = Entity(f"Cylinder{len(self.scene.entities)}")
            entity.add(Transform(position=Vector3(0, 0, 3)))
            entity.add(MeshRenderer(cylinder()))
            self.scene.add(entity)
            self.selected = entity
            self._log(f"Ajouté : {entity.name}")
        elif name == "mode_2d":
            self.mode = "2D"
        elif name == "mode_3d":
            self.mode = "3D"

    def _nudge(self, direction: str) -> None:
        if direction == "add_body" and self.selected and not self.selected.get(RigidBody2D):
            self.selected.add(RigidBody2D())
            self._log("RigidBody2D ajouté.")
            return
        if direction == "camera_projection" and self.selected:
            camera = self.selected.get(Camera3D)
            if camera:
                camera.projection = (
                    "orthographic" if camera.projection == "perspective" else "perspective"
                )
                self._log(f"Projection caméra : {camera.projection}.")
            return
        light_types = {
            "add_ambient": (AmbientLight, AmbientLight, "AmbientLight"),
            "add_point": (PointLight, PointLight, "PointLight"),
            "add_spot": (SpotLight, SpotLight, "SpotLight"),
            "add_directional": (DirectionalLight, DirectionalLight, "DirectionalLight"),
        }
        light_action = light_types.get(direction)
        if light_action and self.selected and self.selected.get(Transform):
            component_type, factory, label = light_action
            if not self.selected.get(component_type):
                self.selected.add(factory())
                self._log(f"{label} ajouté à {self.selected.name}.")
            return
        transform = self.selected.get(Transform) if self.selected else None
        if transform is None:
            return
        offsets = {"x-": (-1, 0, 0), "x+": (1, 0, 0), "y-": (0, -1, 0), "y+": (0, 1, 0)}
        transform.position = transform.position + Vector3(*offsets[direction])

    def _active_camera_3d(self) -> Transform | None:
        return next(
            (transform for _, camera, transform in self.scene.query(Camera3D, Transform) if camera.primary),
            None,
        )

    def _project_world(self, position: Vector3) -> tuple[float, float, float] | None:
        view_rect = self._viewport_rect
        camera_entry = next(
            ((camera, transform) for _, camera, transform in self.scene.query(Camera3D, Transform) if camera.primary),
            None,
        )
        if view_rect is None or camera_entry is None:
            return None
        camera, transform = camera_entry
        view_position = transform.world_rotation_quaternion.conjugate().rotate(
            position - transform.world_position
        )
        if not camera.near <= view_position.z <= camera.far:
            return None
        if camera.projection == "orthographic":
            pixels_per_unit = view_rect.height / camera.orthographic_size
            x = view_rect.centerx + view_position.x * pixels_per_unit
            y = view_rect.centery - view_position.y * pixels_per_unit
        else:
            focal_length = view_rect.height / (2 * tan(radians(camera.fov) / 2))
            x = view_rect.centerx + view_position.x * focal_length / view_position.z
            y = view_rect.centery - view_position.y * focal_length / view_position.z
        return x, y, view_position.z

    def _draw_3d_gizmos(self, screen: object, font: object) -> None:
        import pygame

        self._gizmo_handles = []
        self._light_markers = []
        view_rect = self._viewport_rect
        if view_rect is None or self.playing:
            return

        marker_types = (
            (PointLight, "P", (255, 190, 80)),
            (SpotLight, "S", (225, 125, 255)),
            (DirectionalLight, "D", (255, 235, 115)),
            (AmbientLight, "A", (170, 210, 255)),
            (Camera3D, "C", (85, 220, 235)),
            (Camera2D, "2", (85, 220, 235)),
        )
        for entity in self.scene.entities:
            transform = entity.get(Transform)
            marker = next(
                ((letter, color) for component_type, letter, color in marker_types if entity.get(component_type)),
                None,
            )
            if transform is None or marker is None:
                continue
            projected = self._project_world(transform.world_position)
            if projected is None:
                continue
            x, y, _ = projected
            if not view_rect.collidepoint((x, y)):
                continue
            center = (round(x), round(y))
            letter, color = marker
            pygame.draw.circle(screen, (24, 27, 34), center, 10)
            pygame.draw.circle(screen, color, center, 7)
            pygame.draw.circle(screen, (24, 27, 34), center, 2)
            self._text(screen, font, letter, (center[0] + 8, center[1] - 8), color)
            if entity is self.selected:
                pygame.draw.circle(screen, (255, 255, 255), center, 12, 1)
            self._light_markers.append((center, entity))

        if self.selected is None:
            return
        selected_transform = self.selected.get(Transform)
        if selected_transform is None:
            return
        projected = self._project_world(selected_transform.world_position)
        camera = self._active_camera_3d()
        if projected is None or camera is None:
            return
        center = (projected[0], projected[1])
        depth = projected[2]
        if not view_rect.collidepoint(center):
            return
        camera_component = next(
            (
                component for _, component, transform in self.scene.query(Camera3D, Transform)
                if component.primary and transform is camera
            ),
            None,
        )
        if camera_component is None:
            return
        if camera_component.projection == "orthographic":
            world_length = camera_component.orthographic_size * 0.12
        else:
            world_length = depth * 0.12
        world_length = max(0.5, min(2.0, world_length))
        axes = (
            (Vector3(1, 0, 0), (245, 80, 80)),
            (Vector3(0, 1, 0), (100, 235, 120)),
            (Vector3(0, 0, 1), (95, 155, 255)),
        )
        center_point = (round(center[0]), round(center[1]))
        for axis_index, (axis, color) in enumerate(axes):
            endpoint = self._project_world(
                selected_transform.world_position + axis * world_length
            )
            if endpoint is None:
                continue
            end_point = (round(endpoint[0]), round(endpoint[1]))
            pygame.draw.line(screen, color, center_point, end_point, 3)
            pygame.draw.circle(screen, color, end_point, 6)
            self._text(
                screen,
                font,
                "XYZ"[axis_index],
                (end_point[0] + 7, end_point[1] - 8),
                color,
            )
            self._gizmo_handles.append(
                (axis, center, (endpoint[0], endpoint[1]), world_length)
            )
        pygame.draw.circle(screen, (255, 255, 255), center_point, 4)

    def _pick_gizmo_axis(self, point: tuple[int, int]) -> bool:
        if self.selected is None:
            return False
        transform = self.selected.get(Transform)
        if transform is None:
            return False
        hits: list[tuple[float, tuple[Vector3, tuple[float, float], float, float]]] = []
        for axis, start, end, world_length in self._gizmo_handles:
            segment_x = end[0] - start[0]
            segment_y = end[1] - start[1]
            segment_length = (segment_x * segment_x + segment_y * segment_y) ** 0.5
            if segment_length < 1:
                continue
            relative_x = point[0] - start[0]
            relative_y = point[1] - start[1]
            amount = max(0.15, min(1.0, (
                relative_x * segment_x + relative_y * segment_y
            ) / (segment_length * segment_length)))
            closest = (start[0] + amount * segment_x, start[1] + amount * segment_y)
            distance = ((point[0] - closest[0]) ** 2 + (point[1] - closest[1]) ** 2) ** 0.5
            if distance <= 9:
                hits.append((
                    distance,
                    (axis, (segment_x / segment_length, segment_y / segment_length), segment_length, world_length),
                ))
        if not hits:
            return False
        _, (axis, screen_direction, pixel_length, world_length) = min(hits, key=lambda hit: hit[0])
        self._gizmo_drag = (
            axis,
            transform.world_position,
            point,
            screen_direction,
            pixel_length,
            world_length,
        )
        return True

    def _drag_gizmo(self, point: tuple[int, int]) -> None:
        if self._gizmo_drag is None or self.selected is None:
            return
        axis, start_position, start_mouse, screen_direction, pixel_length, world_length = self._gizmo_drag
        transform = self.selected.get(Transform)
        if transform is None:
            self._gizmo_drag = None
            return
        mouse_delta = (point[0] - start_mouse[0], point[1] - start_mouse[1])
        projected_delta = mouse_delta[0] * screen_direction[0] + mouse_delta[1] * screen_direction[1]
        distance = projected_delta * world_length / pixel_length
        transform.world_position = start_position + axis * distance

    def _pick_scene_entity(self, point: tuple[int, int]) -> Entity | None:
        view_rect = self._viewport_rect
        if view_rect is None or not view_rect.collidepoint(point):
            return None
        marker_hit = next(
            (entity for center, entity in reversed(self._light_markers)
             if (point[0] - center[0]) ** 2 + (point[1] - center[1]) ** 2 <= 12 ** 2),
            None,
        )
        if marker_hit is not None:
            return marker_hit

        camera_entry = next(
            (
                (camera, camera_transform)
                for _, camera, camera_transform in self.scene.query(Camera3D, Transform)
                if camera.primary
            ),
            None,
        )
        if camera_entry is None:
            return None
        camera, _ = camera_entry
        candidates: list[tuple[float, Entity]] = []
        for entity, mesh_renderer, transform in self.scene.query(MeshRenderer, Transform):
            projected = self._project_world(transform.world_position)
            if projected is None:
                continue
            x, y, depth = projected
            mesh_radius = max((vertex.length() for vertex in mesh_renderer.mesh.vertices), default=0.5)
            scale = transform.world_scale
            mesh_radius *= max(abs(scale.x), abs(scale.y), abs(scale.z))
            if camera.projection == "orthographic":
                radius_pixels = mesh_radius * view_rect.height / camera.orthographic_size
            else:
                focal_length = view_rect.height / (2 * tan(radians(camera.fov) / 2))
                radius_pixels = mesh_radius * focal_length / depth
            radius_pixels = max(14, min(90, radius_pixels))
            if (point[0] - x) ** 2 + (point[1] - y) ** 2 <= radius_pixels ** 2:
                candidates.append((depth, entity))
        return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None

    def _orbit_camera(self, dx: int, dy: int) -> None:
        camera = self._active_camera_3d()
        if camera is None:
            return
        offset = camera.world_position - self._view_target
        distance = max(offset.length(), 0.5)
        yaw = degrees(atan2(-offset.x, -offset.z)) + dx * 0.3
        pitch = degrees(atan2(offset.y, Vector3(offset.x, 0, offset.z).length()))
        pitch = max(-85.0, min(85.0, pitch + dy * 0.3))
        camera.world_position = self._view_target + rotate_euler(
            Vector3(0, 0, -distance), Vector3(pitch, yaw, 0)
        )
        camera.rotation = Vector3(pitch, yaw, 0)

    def _move_camera(self, keys: object, dt: float, pygame: object) -> None:
        if self.mode != "3D" or self.playing or dt <= 0:
            return
        camera = self._active_camera_3d()
        if camera is None:
            return
        forward = bool(keys[pygame.K_z] or keys[pygame.K_w]) - bool(keys[pygame.K_s])
        right = bool(keys[pygame.K_d]) - bool(keys[pygame.K_q] or keys[pygame.K_a])
        local_direction = Vector3(right, 0, forward)
        if local_direction.length() == 0:
            return
        speed = 6.0 * (3.0 if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] else 1.0)
        displacement = camera.world_rotation_quaternion.rotate(
            local_direction.normalized()
        ) * (speed * dt)
        camera.world_position = camera.world_position + displacement
        self._view_target = self._view_target + displacement

    def _zoom_camera(self, wheel_delta: int) -> None:
        if self.mode == "2D":
            camera = next(
                (component for _, component, _ in self.scene.query(Camera2D, Transform) if component.primary),
                None,
            )
            if camera is not None:
                camera.zoom = max(0.1, min(8.0, camera.zoom * exp(wheel_delta * 0.12)))
            return
        camera = self._active_camera_3d()
        if camera is None:
            return
        offset = camera.world_position - self._view_target
        distance = max(0.5, min(500.0, offset.length() * exp(-wheel_delta * 0.12)))
        direction = offset.normalized()
        camera.world_position = self._view_target + direction * distance

    def _toggle_play(self) -> None:
        if self.playing:
            if self._play_snapshot is not None:
                self.scene = scene_from_dict(self._play_snapshot)
                self.selected = self.scene.find(self.selected.name) if self.selected else None
            self._play_snapshot = None
            self.playing = False
            self._log("Exécution arrêtée — modifications du jeu annulées.")
        else:
            try:
                self._play_snapshot = scene_to_dict(self.scene)
            except ValueError as exc:
                self._log(f"Impossible de lancer : {exc}")
                return
            self.scene.start()
            self._accumulator = 0
            self.playing = True
            self._log("Scène lancée (F6 pour arrêter).")

    def _save(self) -> None:
        try:
            save_scene(self.scene, self.scene_path)
        except (OSError, ValueError, TypeError) as exc:
            self._log(f"Erreur de sauvegarde : {exc}")
        else:
            self._log(f"Scène sauvegardée : {self.scene_path.name}")

    def _load(self) -> None:
        try:
            self.scene = load_scene(self.scene_path)
        except (OSError, ValueError, TypeError) as exc:
            self._log(f"Erreur de chargement : {exc}")
            return
        self.selected = self.scene.entities[0] if self.scene.entities else None
        self.playing = False
        self._log(f"Scène chargée : {self.scene_path.name}")

    def _log(self, message: str) -> None:
        self.messages.append(message)
        self.messages = self.messages[-5:]

    def _draw(self, screen: object, *, draw_scene: bool = True) -> None:
        import pygame

        width, height = screen.get_size()
        screen.fill(BG)
        font = pygame.font.Font(None, 20)
        small = pygame.font.Font(None, 17)
        self._buttons = {}
        self._tree_rows = []
        self._file_rows = []
        self._inspector_actions = []

        pygame.draw.rect(screen, PANEL_DARK, (0, 0, width, 54))
        self._text(screen, font, "PYFORGE", (17, 18), ACCENT)
        self._text(screen, small, "SCÈNE", (110, 21), MUTED)
        self._button(screen, small, "add_sprite", "+ Sprite 2D", (171, 10, 112, 33))
        self._button(screen, small, "add_cube", "+ Cube 3D", (290, 10, 104, 33))
        self._button(screen, small, "mode_2d", "2D", (411, 10, 42, 33), selected=self.mode == "2D")
        self._button(screen, small, "mode_3d", "3D", (457, 10, 42, 33), selected=self.mode == "3D")
        self._button(screen, small, "add_sphere", "+ Sphère", (510, 10, 82, 33))
        self._button(screen, small, "add_cylinder", "+ Cylindre", (597, 10, 88, 33))
        self._button(
            screen, small, "play", "■  Arrêter" if self.playing else "▶  Lancer",
            (width - 228, 10, 96, 33), selected=self.playing,
        )
        self._button(screen, small, "save", "Sauvegarder", (width - 123, 10, 108, 33))

        left, right, bottom, top = 220, 275, max(150, height - 177), 54
        center_width = max(300, width - left - right)
        self._panel(screen, (0, top, left, height - top), "SCÈNE")
        self._draw_tree(screen, small, left, top, bottom)
        self._panel(screen, (0, bottom, left, height - bottom), "FICHIERS")
        self._draw_files(screen, small, left, bottom, height)
        self._panel(screen, (width - right, top, right, height - top), "INSPECTEUR")
        self._draw_inspector(screen, small, width - right, top, right)

        view_rect = pygame.Rect(left + 8, top + 8, center_width - 16, bottom - top - 16)
        self._viewport_rect = view_rect
        viewport = screen.subsurface(view_rect)
        if draw_scene:
            pygame.draw.rect(screen, PANEL_DARK, view_rect)
            if self._renderer is None:
                self._renderer = Renderer(viewport)
            else:
                self._renderer.surface = viewport
            self._renderer.render(
                self.scene,
                present=False,
                render_2d=self.mode == "2D",
                render_3d=self.mode == "3D",
            )
        else:
            screen.fill((0, 0, 0, 0), view_rect)
        if self.mode == "2D":
            self._draw_grid(viewport)
        else:
            self._draw_3d_gizmos(screen, small)
            self._text(
                screen, small,
                "Cliquer : sélectionner · Gizmo : déplacer · Clic droit : orbiter · Molette : zoom",
                (view_rect.x + 10, view_rect.bottom - 20), MUTED,
            )
        hud = pygame.Rect(view_rect.x + 8, view_rect.y + 8, 300, 25)
        pygame.draw.rect(screen, (17, 19, 24), hud, border_radius=4)
        ram_mb = self._ram_bytes / (1024 * 1024)
        if self._gpu_renderer is not None:
            vram_text = f"VRAM ~{self._gpu_renderer.vram_bytes / (1024 * 1024):.0f} MB"
        else:
            vram_text = "VRAM 0 MB (CPU)"
        self._text(
            screen,
            small,
            f"{self._fps:4.0f} FPS  RAM {ram_mb:.0f} MB  {vram_text}",
            (hud.x + 7, hud.y + 5),
            TEXT,
        )
        pygame.draw.rect(screen, LINE, view_rect, 1)
        status_rect = pygame.Rect(left, bottom, center_width, height - bottom)
        self._panel(screen, status_rect, "SORTIE")
        for index, message in enumerate(self.messages[-4:]):
            self._text(screen, small, message, (left + 14, bottom + 27 + index * 19), MUTED)
        self._text(screen, small, self.scene_path.name, (left + 12, height - 23), MUTED)

    def _draw_tree(self, screen: object, font: object, width: int, top: int, bottom: int) -> None:
        import pygame

        self._text(screen, font, self.scene.name, (12, top + 30), TEXT)
        y = top + 54
        for entity, depth in self.scene.iter_tree():
            if y + 25 >= bottom:
                break
            rect = pygame.Rect(7, y, width - 14, 25)
            if entity is self.selected:
                pygame.draw.rect(screen, (50, 79, 119), rect, border_radius=3)
            self._text(
                screen, font, f"{'  ' * depth}▣  {entity.name}",
                (17 + depth * 10, y + 5), TEXT if entity is self.selected else MUTED,
            )
            self._tree_rows.append((rect, entity))
            y += 27

    def _draw_files(self, screen: object, font: object, width: int, top: int, height: int) -> None:
        import pygame

        self._file_rows = []
        candidates = sorted(
            (path for path in self.project_dir.iterdir()
             if path.is_file() and (path.suffix in {".json", ".png", ".jpg", ".jpeg", ".wav", ".ogg", ".py"})),
            key=lambda path: path.name.lower(),
        )
        y = top + 28
        for path in candidates[:max(1, (height - top - 32) // 20)]:
            rect = pygame.Rect(8, y, width - 16, 20)
            self._text(screen, font, f"  {path.name}", (13, y + 2), MUTED)
            self._file_rows.append((rect, path))
            y += 20

    def _draw_inspector(self, screen: object, font: object, left: int, top: int, width: int) -> None:
        import pygame

        self._inspector_actions = []
        entity = self.selected
        if entity is None:
            self._text(screen, font, "Aucune sélection", (left + 14, top + 34), MUTED)
            return
        self._text(screen, font, entity.name, (left + 14, top + 34), TEXT)
        self._text(screen, font, f"Tag : {entity.tag}", (left + 14, top + 59), MUTED)
        y = top + 92
        for component in entity.components:
            name = type(component).__name__
            pygame.draw.rect(screen, PANEL_DARK, (left + 9, y, width - 18, 26), border_radius=3)
            self._text(screen, font, f"▾  {name}", (left + 18, y + 5), ACCENT)
            y += 32
            if isinstance(component, Transform):
                position = component.position
                self._text(screen, font, f"Position  {position.x:.1f}, {position.y:.1f}, {position.z:.1f}", (left + 17, y), TEXT)
                y += 22
                self._text(screen, font, f"Rotation  {component.rotation.x:.1f}, {component.rotation.y:.1f}, {component.rotation.z:.1f}", (left + 17, y), MUTED)
                y += 22
                self._text(screen, font, f"Échelle    {component.scale.x:.1f}, {component.scale.y:.1f}, {component.scale.z:.1f}", (left + 17, y), MUTED)
                y += 25
                for label, action, x in (("X−", "x-", 12), ("X+", "x+", 56), ("Y−", "y-", 100), ("Y+", "y+", 144)):
                    rect = pygame.Rect(left + x, y, 39, 24)
                    pygame.draw.rect(screen, PANEL, rect, border_radius=3)
                    self._text(screen, font, label, (rect.x + 12, rect.y + 4), TEXT)
                    self._inspector_actions.append((rect, action))
                y += 35
            elif isinstance(component, Sprite):
                self._text(screen, font, f"Sprite  {component.shape} {component.size[0]}×{component.size[1]}", (left + 17, y), MUTED)
                y += 26
            elif isinstance(component, Camera2D):
                self._text(screen, font, f"Zoom   {component.zoom:.2f}", (left + 17, y), MUTED)
                y += 25
            elif isinstance(component, Camera3D):
                self._text(screen, font, f"{component.projection} · FOV {component.fov:.0f}°", (left + 17, y), MUTED)
                y += 25
                rect = pygame.Rect(left + 12, y, width - 24, 24)
                pygame.draw.rect(screen, PANEL_DARK, rect, border_radius=3)
                self._text(screen, font, "Basculer projection", (rect.x + 8, rect.y + 4), ACCENT)
                self._inspector_actions.append((rect, "camera_projection"))
                y += 29
            elif isinstance(component, DirectionalLight):
                self._text(screen, font, f"Lumière directionnelle   {component.intensity:.1f}", (left + 17, y), MUTED)
                y += 25
            elif isinstance(component, AmbientLight):
                self._text(screen, font, f"Lumière ambiante   {component.intensity:.2f}", (left + 17, y), MUTED)
                y += 25
            elif isinstance(component, PointLight):
                self._text(screen, font, f"Point   portée {component.range:.1f} · {component.intensity:.1f}", (left + 17, y), MUTED)
                y += 25
            elif isinstance(component, SpotLight):
                self._text(screen, font, f"Spot   portée {component.range:.1f} · {component.outer_angle:.0f}°", (left + 17, y), MUTED)
                y += 25
            elif isinstance(component, MeshRenderer):
                self._text(screen, font, f"Mesh   {component.mesh.pyforge_primitive or 'personnalisé'}", (left + 17, y), MUTED)
                y += 25
                self._text(screen, font, f"Rugosité {component.roughness:.2f} · Métal {component.metallic:.2f}", (left + 17, y), MUTED)
                y += 22
            elif isinstance(component, RigidBody2D):
                self._text(screen, font, f"Masse   {component.mass:.2f}", (left + 17, y), MUTED)
                y += 20
                self._text(screen, font, f"Vitesse   {component.velocity.x:.1f}, {component.velocity.y:.1f}", (left + 17, y), MUTED)
                y += 25
        if entity.get(Transform) and not entity.get(RigidBody2D):
            rect = pygame.Rect(left + 12, y + 4, width - 24, 27)
            pygame.draw.rect(screen, PANEL_DARK, rect, border_radius=3)
            self._text(screen, font, "+ Ajouter RigidBody2D", (rect.x + 8, rect.y + 6), ACCENT)
            self._inspector_actions.append((rect, "add_body"))
            y += 34
        if entity.get(Transform):
            for component_type, action, label in (
                (AmbientLight, "add_ambient", "+ Lumière ambiante"),
                (DirectionalLight, "add_directional", "+ Lumière directionnelle"),
                (PointLight, "add_point", "+ Lumière ponctuelle"),
                (SpotLight, "add_spot", "+ Projecteur (spot)"),
            ):
                if entity.get(component_type):
                    continue
                rect = pygame.Rect(left + 12, y + 3, width - 24, 25)
                pygame.draw.rect(screen, PANEL_DARK, rect, border_radius=3)
                self._text(screen, font, label, (rect.x + 8, rect.y + 5), ACCENT)
                self._inspector_actions.append((rect, action))
                y += 29

    def _draw_grid(self, surface: object) -> None:
        import pygame

        width, height = surface.get_size()
        center_x, center_y = width // 2, height // 2
        for x in range(center_x % 32, width, 32):
            pygame.draw.line(surface, (44, 47, 56), (x, 0), (x, height))
        for y in range(center_y % 32, height, 32):
            pygame.draw.line(surface, (44, 47, 56), (0, y), (width, y))
        pygame.draw.line(surface, (92, 65, 65), (0, center_y), (width, center_y))
        pygame.draw.line(surface, (62, 89, 113), (center_x, 0), (center_x, height))

    def _panel(self, screen: object, rect: object, title: str) -> None:
        import pygame

        rect = pygame.Rect(rect)
        pygame.draw.rect(screen, PANEL, rect)
        pygame.draw.line(screen, LINE, rect.topleft, rect.topright)
        self._text(screen, pygame.font.Font(None, 17), title, (rect.x + 10, rect.y + 9), MUTED)

    def _button(self, screen: object, font: object, name: str, label: str, rect: tuple[int, int, int, int], *, selected: bool = False) -> None:
        import pygame

        area = pygame.Rect(rect)
        pygame.draw.rect(screen, ACCENT if selected else PANEL, area, border_radius=4)
        self._text(screen, font, label, (area.x + 9, area.y + 9), TEXT)
        self._buttons[name] = area

    @staticmethod
    def _text(screen: object, font: object, value: str, position: tuple[int, int], color: tuple[int, int, int]) -> None:
        screen.blit(font.render(value, True, color), position)


def main() -> None:
    parser = argparse.ArgumentParser(description="PyForge visual scene editor")
    parser.add_argument("scene", nargs="?", help="Path to a .scene.json scene file")
    args = parser.parse_args()
    SceneEditor(scene_path=args.scene).run()


if __name__ == "__main__":
    main()
