import unittest
import tempfile
from pathlib import Path

import numpy as np

from pyforge import (
    Collider2D,
    Component,
    Entity,
    RigidBody2D,
    Scene,
    Transform,
    Vector2,
    Vector3,
)
from pyforge.components import (
    AmbientLight,
    Camera3D,
    PointLight,
    SpotLight,
)
from pyforge.events import EventBus
from pyforge.editor import SceneEditor
from pyforge.render import _clip_near, _rasterize_triangle_numpy
from pyforge.sceneio import load_scene, save_scene, scene_from_dict, scene_to_dict
from pyforge.components import Color, DirectionalLight, MeshRenderer, Sprite
from pyforge.primitives import cube, cylinder, plane, sphere


class Lifecycle(Component):
    def __init__(self):
        self.calls = []

    def on_start(self):
        self.calls.append("start")

    def update(self, dt):
        self.calls.append(("update", dt))

    def on_destroy(self):
        self.calls.append("destroy")


class CollisionProbe(Component):
    def __init__(self):
        self.collisions = []

    def on_collision(self, other):
        self.collisions.append(other.name)

    def on_collision_stay(self, other):
        self.collisions.append(f"stay:{other.name}")

    def on_collision_exit(self, other):
        self.collisions.append(f"exit:{other.name}")

    def on_trigger_enter(self, other):
        self.collisions.append(f"trigger:{other.name}")


class _PressedKeys:
    def __init__(self, pressed: dict[int, bool]):
        self.pressed = pressed

    def __getitem__(self, key: int) -> bool:
        return self.pressed.get(key, False)


class EngineTests(unittest.TestCase):
    def test_editor_camera_moves_with_zqsd_relative_to_view(self):
        import pygame

        with tempfile.TemporaryDirectory() as directory:
            editor = SceneEditor(scene_path=Path(directory) / "missing.scene.json")
            camera = editor._active_camera_3d()
            self.assertIsNotNone(camera)
            camera.rotation = Vector3()
            camera.position = Vector3()
            editor._view_target = Vector3()
            keys = {pygame.K_z: True}
            editor._move_camera(_PressedKeys(keys), 0.5, pygame)
            self.assertEqual(camera.position, Vector3(0, 0, 3))
            self.assertEqual(editor._view_target, Vector3(0, 0, 3))

            keys = {pygame.K_q: True}
            editor._move_camera(_PressedKeys(keys), 0.5, pygame)
            self.assertEqual(camera.position, Vector3(-3, 0, 3))

    def test_editor_camera_diagonal_movement_is_normalized_and_shift_speeds_up(self):
        import pygame

        with tempfile.TemporaryDirectory() as directory:
            editor = SceneEditor(scene_path=Path(directory) / "missing.scene.json")
            camera = editor._active_camera_3d()
            self.assertIsNotNone(camera)
            camera.rotation = Vector3()
            camera.position = Vector3()
            editor._view_target = Vector3()
            editor._move_camera(
                _PressedKeys({pygame.K_z: True, pygame.K_d: True}),
                0.5,
                pygame,
            )
            self.assertAlmostEqual(camera.position.length(), 3)
            camera.position = Vector3()
            editor._view_target = Vector3()
            editor._move_camera(
                _PressedKeys({pygame.K_z: True, pygame.K_LSHIFT: True}),
                0.5,
                pygame,
            )
            self.assertAlmostEqual(camera.position.length(), 9)

    def test_editor_renders_and_drags_transform_gizmo_and_selects_light_marker(self):
        import pygame

        pygame.init()
        try:
            with tempfile.TemporaryDirectory() as directory:
                editor = SceneEditor(scene_path=Path(directory) / "missing.scene.json")
                editor._viewport_rect = pygame.Rect(100, 100, 800, 600)
                editor.selected = editor.scene.find("Cube")
                point_light = Entity("PointLight")
                point_light.add(Transform(position=Vector3(3, 3, 4)))
                point_light.add(PointLight())
                editor.scene.add(point_light)

                surface = pygame.Surface((1000, 800), pygame.SRCALPHA, 32)
                editor._draw_3d_gizmos(surface, pygame.font.Font(None, 17))
                self.assertEqual(len(editor._gizmo_handles), 3)
                self.assertTrue(editor._light_markers)

                marker = next(center for center, entity in editor._light_markers if entity is point_light)
                editor._handle_event(
                    pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=marker),
                    pygame,
                    (1000, 800),
                )
                self.assertIs(editor.selected, point_light)

                editor.selected = editor.scene.find("Cube")
                editor._draw_3d_gizmos(surface, pygame.font.Font(None, 17))
                _, _, end, _ = editor._gizmo_handles[0]
                handle_point = (round(end[0]), round(end[1]))
                start_position = editor.selected.require(Transform).world_position
                editor._handle_event(
                    pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=handle_point),
                    pygame,
                    (1000, 800),
                )
                self.assertIsNotNone(editor._gizmo_drag)
                screen_direction = editor._gizmo_drag[3]
                pixel_length = editor._gizmo_drag[4]
                drag_point = (
                    round(handle_point[0] + screen_direction[0] * pixel_length * 0.25),
                    round(handle_point[1] + screen_direction[1] * pixel_length * 0.25),
                )
                editor._handle_event(
                    pygame.event.Event(pygame.MOUSEMOTION, pos=drag_point),
                    pygame,
                    (1000, 800),
                )
                end_position = editor.selected.require(Transform).world_position
                self.assertGreater((end_position - start_position).length(), 0)
                editor._handle_event(
                    pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=drag_point),
                    pygame,
                    (1000, 800),
                )
                self.assertIsNone(editor._gizmo_drag)
        finally:
            pygame.quit()

    def test_editor_orbit_mouse_drag_directions(self):
        with tempfile.TemporaryDirectory() as directory:
            editor = SceneEditor(scene_path=Path(directory) / "missing.scene.json")
            camera = editor._active_camera_3d()
            self.assertIsNotNone(camera)
            before = camera.world_rotation
            editor._orbit_camera(dx=10, dy=20)
            after = camera.world_rotation
        self.assertGreater(after.y, before.y)
        self.assertGreater(after.x, before.x)

    def test_editor_camera_completes_full_yaw_orbit_without_position_jump(self):
        with tempfile.TemporaryDirectory() as directory:
            editor = SceneEditor(scene_path=Path(directory) / "missing.scene.json")
            camera = editor._active_camera_3d()
            self.assertIsNotNone(camera)
            start = camera.world_position
            distance = (start - editor._view_target).length()
            previous = start
            for _ in range(120):
                editor._orbit_camera(dx=10, dy=0)
                current = camera.world_position
                self.assertAlmostEqual((current - editor._view_target).length(), distance, places=6)
                self.assertLess((current - previous).length(), 1)
                previous = current
            self.assertAlmostEqual((camera.world_position - start).length(), 0, places=6)

    def test_components_start_and_update_once(self):
        scene = Scene()
        entity = Entity("actor")
        component = entity.add(Lifecycle())
        scene.add(entity)
        scene.start()
        scene.update(0.1)
        self.assertEqual(component.calls, ["start", ("update", 0.1)])

    def test_added_component_to_started_entity_starts_immediately(self):
        scene = Scene()
        entity = scene.add(Entity())
        scene.start()
        component = entity.add(Lifecycle())
        self.assertEqual(component.calls, ["start"])

    def test_duplicate_component_rejected(self):
        entity = Entity()
        entity.add(Transform())
        with self.assertRaises(ValueError):
            entity.add(Transform())

    def test_parent_transform_propagates_position_rotation_and_scale(self):
        scene = Scene()
        parent = Entity("parent")
        parent.add(Transform(
            position=Vector3(10, 0, 0),
            rotation=Vector3(0, 0, 90),
            scale=Vector3(2, 2, 2),
        ))
        child = Entity("child")
        child_transform = child.add(Transform(position=Vector3(1, 0, 0)))
        parent.add_child(child)
        scene.add(parent)
        self.assertEqual(len(scene.entities), 2)
        self.assertEqual(tuple(depth for _, depth in scene.iter_tree()), (0, 1))
        self.assertAlmostEqual(child_transform.world_position.x, 10)
        self.assertAlmostEqual(child_transform.world_position.y, 2)
        self.assertAlmostEqual(child_transform.world_scale.x, 2)
        self.assertAlmostEqual(child_transform.world_rotation.z, 90)
        child_transform.world_position = Vector3(14, 2, 0)
        self.assertAlmostEqual(child_transform.world_position.x, 14)
        self.assertAlmostEqual(child_transform.world_position.y, 2)

    def test_scene_tree_rejects_cycles_and_destroys_children(self):
        scene = Scene()
        parent, child = Entity("parent"), Entity("child")
        parent.add_child(child)
        scene.add(parent)
        with self.assertRaises(ValueError):
            child.add_child(parent)
        parent.destroy()
        self.assertEqual(scene.entities, ())
        self.assertTrue(child._destroyed)

    def test_aabb_collision_enter_only_once_while_overlapping(self):
        scene = Scene()
        first, second = Entity("first"), Entity("second")
        probe_a, probe_b = first.add(CollisionProbe()), second.add(CollisionProbe())
        first.add(Transform())
        first.add(Collider2D(Vector2(2, 2)))
        second.add(Transform(position=Vector3(1, 0, 0)))
        second.add(Collider2D(Vector2(2, 2)))
        scene.add(first)
        scene.add(second)
        scene.fixed_update(1 / 60)
        scene.fixed_update(1 / 60)
        self.assertEqual(probe_a.collisions, ["second", "stay:second"])
        self.assertEqual(probe_b.collisions, ["first", "stay:first"])

    def test_collision_exits_then_reenters(self):
        scene = Scene()
        first, second = Entity("a"), Entity("b")
        probe = first.add(CollisionProbe())
        first.add(Transform())
        first.add(Collider2D(Vector2(2, 2)))
        second_transform = second.add(Transform(position=Vector3(1, 0, 0)))
        second.add(Collider2D(Vector2(2, 2)))
        scene.add(first)
        scene.add(second)
        scene.fixed_update(0.01)
        second_transform.position = Vector3(10, 0, 0)
        scene.fixed_update(0.01)
        second_transform.position = Vector3(1, 0, 0)
        scene.fixed_update(0.01)
        self.assertEqual(probe.collisions, ["b", "exit:b", "b"])

    def test_event_bus_snapshot_and_unsubscribe(self):
        bus = EventBus()
        seen = []
        unsubscribe = bus.subscribe("tick", lambda value: seen.append(value))
        bus.emit("tick", value=1)
        unsubscribe()
        bus.emit("tick", value=2)
        self.assertEqual(seen, [1])

    def test_camera_rejects_invalid_clipping_planes(self):
        with self.assertRaises(ValueError):
            Camera3D(near=2, far=1)
        with self.assertRaises(ValueError):
            Camera3D(projection="fisheye")
        with self.assertRaises(ValueError):
            Camera3D(projection="orthographic", orthographic_size=0)

    def test_material_and_light_parameters_are_validated(self):
        with self.assertRaises(ValueError):
            MeshRenderer(cube(), roughness=1.1)
        with self.assertRaises(ValueError):
            MeshRenderer(cube(), metallic=-0.1)
        with self.assertRaises(ValueError):
            PointLight(range=0)
        with self.assertRaises(ValueError):
            SpotLight(inner_angle=35, outer_angle=25)
        with self.assertRaises(ValueError):
            SpotLight(inner_angle=25, outer_angle=25)

    def test_triangle_clips_at_near_plane(self):
        clipped = _clip_near(
            [Vector3(0, 0, 0.05), Vector3(1, 0, 1), Vector3(0, 1, 1)],
            0.1,
            10,
        )
        self.assertEqual(len(clipped), 4)
        self.assertTrue(all(vertex.z >= 0.1 for vertex in clipped))

    def test_vectorized_triangle_rasterizer_culls_occluded_pixels(self):
        width, height = 960, 540
        pixels = np.zeros((width, height, 3), dtype=np.uint8)
        depth = np.zeros((width, height), dtype=np.float32)
        _rasterize_triangle_numpy(
            pixels,
            depth,
            width,
            height,
            ((0.0, 500.0, 4.0), (959.0, 500.0, 4.0), (480.0, 0.0, 4.0)),
            (255, 0, 0),
        )
        _rasterize_triangle_numpy(
            pixels,
            depth,
            width,
            height,
            ((200.0, 450.0, 2.0), (760.0, 450.0, 2.0), (480.0, 50.0, 2.0)),
            (0, 0, 255),
        )
        self.assertTrue(np.array_equal(pixels[850, 400], (255, 0, 0)))
        self.assertTrue(np.array_equal(pixels[480, 250], (0, 0, 255)))
    def test_scene_json_round_trip_preserves_builtin_components(self):
        scene = Scene("roundtrip", background=Color(10, 20, 30), gravity=Vector2(0, -12))
        entity = Entity("object", tag="props")
        entity.add(Transform(position=Vector3(1, 2, 3)))
        entity.add(MeshRenderer(cube(2, Color(40, 80, 120)), roughness=0.3, metallic=0.7))
        entity.add(Camera3D(projection="orthographic", orthographic_size=18))
        entity.add(AmbientLight(Color(120, 130, 140), intensity=0.25))
        entity.add(RigidBody2D(mass=3, velocity=Vector2(4, 5), restitution=0.25))
        entity.add(DirectionalLight(intensity=0.7))
        child = Entity("child")
        child.add(Transform(position=Vector3(0, 2, 0)))
        child.add(MeshRenderer(sphere(0.75, Color(50, 80, 110))))
        child.add(PointLight(Color(255, 180, 90), intensity=3, range=12))
        child.add(SpotLight(inner_angle=12, outer_angle=25, direction=Vector3(0, -1, 1)))
        entity.add_child(child)
        column = Entity("column")
        column.add(Transform())
        column.add(MeshRenderer(cylinder(0.4, 2, Color(90, 100, 110))))
        scene.add(entity)
        scene.add(column)
        restored = scene_from_dict(scene_to_dict(scene))
        loaded = restored.find("object")
        self.assertIsNotNone(loaded)
        self.assertEqual(restored.name, "roundtrip")
        self.assertEqual(restored.gravity, Vector2(0, -12))
        self.assertEqual(loaded.tag, "props")
        self.assertEqual(loaded.require(Transform).position, Vector3(1, 2, 3))
        self.assertEqual(loaded.require(MeshRenderer).mesh.pyforge_color, Color(40, 80, 120))
        self.assertAlmostEqual(loaded.require(MeshRenderer).roughness, 0.3)
        self.assertAlmostEqual(loaded.require(MeshRenderer).metallic, 0.7)
        self.assertEqual(loaded.require(Camera3D).projection, "orthographic")
        self.assertAlmostEqual(loaded.require(Camera3D).orthographic_size, 18)
        self.assertEqual(loaded.require(AmbientLight).color, Color(120, 130, 140))
        self.assertEqual(loaded.require(RigidBody2D).velocity, Vector2(4, 5))
        self.assertAlmostEqual(loaded.require(DirectionalLight).intensity, 0.7)
        self.assertEqual(loaded.children[0].name, "child")
        self.assertEqual(loaded.children[0].require(Transform).world_position, Vector3(1, 4, 3))
        self.assertEqual(loaded.children[0].require(MeshRenderer).mesh.pyforge_size, 0.75)
        self.assertAlmostEqual(loaded.children[0].require(PointLight).range, 12)
        self.assertAlmostEqual(loaded.children[0].require(SpotLight).outer_angle, 25)
        self.assertAlmostEqual(
            restored.find("column").require(MeshRenderer).mesh.pyforge_radius, 0.4
        )

    def test_sphere_and_cylinder_create_triangle_meshes(self):
        ball = sphere(1, segments=8, rings=4)
        column = cylinder(0.5, 2, segments=8)
        self.assertEqual(len(ball.vertices), 40)
        self.assertEqual(len(ball.triangles), 64)
        self.assertEqual(len(column.triangles), 32)

    def test_builtin_mesh_normals_face_outward(self):
        for mesh in (cube(), sphere(segments=8, rings=4), cylinder(segments=8)):
            for triangle in mesh.triangles:
                a, b, c = (mesh.vertices[index] for index in triangle)
                normal = (b - a).cross(c - a)
                center = (a + b + c) * (1 / 3)
                if normal.length() > 1e-8:
                    self.assertGreater(normal.dot(center), 0)
        floor = plane()
        a, b, c = (floor.vertices[index] for index in floor.triangles[0])
        self.assertGreater((b - a).cross(c - a).y, 0)

    def test_scene_file_save_and_load(self):
        scene = Scene("disk")
        entity = Entity("sprite")
        entity.add(Transform())
        entity.add(Sprite(Color(1, 2, 3), (16, 24)))
        scene.add(entity)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "main.scene.json"
            save_scene(scene, path)
            restored = load_scene(path)
        self.assertEqual(restored.find("sprite").require(Sprite).size, (16, 24))

    def test_rigidbody_gravity_changes_velocity_and_position(self):
        scene = Scene(gravity=Vector2(0, -10))
        entity = Entity("falling")
        transform = entity.add(Transform())
        body = entity.add(RigidBody2D())
        scene.add(entity)
        scene.fixed_update(0.5)
        self.assertAlmostEqual(body.velocity.y, -5)
        self.assertAlmostEqual(transform.position.y, -2.5)

    def test_static_collider_stops_falling_rigidbody(self):
        scene = Scene(gravity=Vector2(0, -10))
        floor = Entity("floor")
        floor.add(Transform(position=Vector3(0, -1, 0)))
        floor.add(Collider2D(Vector2(10, 2)))
        scene.add(floor)
        player = Entity("player")
        player_transform = player.add(Transform(position=Vector3(0, 0.4, 0)))
        player.add(Collider2D(Vector2(1, 1)))
        player_body = player.add(RigidBody2D())
        scene.add(player)
        scene.fixed_update(0.1)
        self.assertGreaterEqual(player_transform.position.y, -0.001)
        self.assertAlmostEqual(player_body.velocity.y, 0)

    def test_force_is_accumulated_and_consumed_per_fixed_step(self):
        scene = Scene(gravity=Vector2())
        entity = Entity("mover")
        entity.add(Transform())
        body = entity.add(RigidBody2D(mass=2))
        scene.add(entity)
        body.apply_force(Vector2(8, 0))
        scene.fixed_update(0.5)
        self.assertAlmostEqual(body.velocity.x, 2)
        scene.fixed_update(0.5)
        self.assertAlmostEqual(body.velocity.x, 2)

    def test_collision_stay_and_exit_notifications(self):
        scene = Scene()
        first, second = Entity("a"), Entity("b")
        probe = first.add(CollisionProbe())
        first.add(Transform())
        first.add(Collider2D(Vector2(2, 2)))
        second_transform = second.add(Transform(position=Vector3(1, 0, 0)))
        second.add(Collider2D(Vector2(2, 2)))
        scene.add(first)
        scene.add(second)
        scene.fixed_update(0.01)
        scene.fixed_update(0.01)
        second_transform.position = Vector3(5, 0, 0)
        scene.fixed_update(0.01)
        self.assertEqual(probe.collisions, ["b", "stay:b", "exit:b"])

    def test_trigger_does_not_resolve_physics_but_emits_trigger_event(self):
        scene = Scene(gravity=Vector2())
        first, second = Entity("sensor"), Entity("body")
        probe = first.add(CollisionProbe())
        first_transform = first.add(Transform())
        first.add(Collider2D(Vector2(2, 2), is_trigger=True))
        second_transform = second.add(Transform(position=Vector3(0.5, 0, 0)))
        second.add(Collider2D(Vector2(2, 2)))
        second.add(RigidBody2D())
        scene.add(first)
        scene.add(second)
        scene.fixed_update(0.01)
        self.assertEqual(first_transform.position, Vector3())
        self.assertEqual(second_transform.position, Vector3(0.5, 0, 0))
        self.assertIn("trigger:body", probe.collisions)


if __name__ == "__main__":
    unittest.main()
