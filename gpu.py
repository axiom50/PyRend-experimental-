"""ModernGL renderer for native-resolution 2D and 3D scenes."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .components import (
    AmbientLight,
    Camera2D,
    Camera3D,
    Color,
    DirectionalLight,
    MeshRenderer,
    PointLight,
    Sprite,
    SpotLight,
    Transform,
)
from .ecs import Scene
from .math3d import Quaternion, Vector3

if TYPE_CHECKING:
    from pygame import Surface


_VERTEX_SHADER = """#version 330
in vec3 in_position;
in vec3 in_normal;
in vec4 in_color;
in vec2 in_uv;
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat3 u_normal_matrix;
out vec3 vertex_normal;
out vec3 vertex_world_position;
out vec4 vertex_color;
out vec2 vertex_uv;
void main() {
    gl_Position = u_mvp * vec4(in_position, 1.0);
    vertex_normal = normalize(u_normal_matrix * in_normal);
    vertex_world_position = (u_model * vec4(in_position, 1.0)).xyz;
    vertex_color = in_color;
    vertex_uv = in_uv;
}
"""

_FRAGMENT_SHADER = """#version 330
const int MAX_POINT_LIGHTS = 8;
const int MAX_SPOT_LIGHTS = 8;
uniform vec4 u_tint;
uniform vec3 u_light_direction;
uniform vec3 u_light_color;
uniform float u_light_intensity;
uniform vec3 u_ambient_color;
uniform float u_ambient_intensity;
uniform vec3 u_view_position;
uniform int u_point_count;
uniform vec3 u_point_positions[MAX_POINT_LIGHTS];
uniform vec3 u_point_colors[MAX_POINT_LIGHTS];
uniform float u_point_intensities[MAX_POINT_LIGHTS];
uniform float u_point_ranges[MAX_POINT_LIGHTS];
uniform int u_spot_count;
uniform vec3 u_spot_positions[MAX_SPOT_LIGHTS];
uniform vec3 u_spot_directions[MAX_SPOT_LIGHTS];
uniform vec3 u_spot_colors[MAX_SPOT_LIGHTS];
uniform float u_spot_intensities[MAX_SPOT_LIGHTS];
uniform float u_spot_ranges[MAX_SPOT_LIGHTS];
uniform float u_spot_inner_cos[MAX_SPOT_LIGHTS];
uniform float u_spot_outer_cos[MAX_SPOT_LIGHTS];
uniform float u_roughness;
uniform float u_metallic;
uniform bool u_lit;
uniform bool u_textured;
uniform bool u_circle;
uniform sampler2D u_texture;
in vec3 vertex_normal;
in vec3 vertex_world_position;
in vec4 vertex_color;
in vec2 vertex_uv;
out vec4 fragment_color;
vec3 evaluate_light(vec3 radiance, vec3 light_direction, vec3 normal, vec3 view_direction, vec3 albedo) {
    float ndotl = max(dot(normal, light_direction), 0.0);
    if (ndotl <= 0.0) {
        return vec3(0.0);
    }
    vec3 half_vector = normalize(light_direction + view_direction);
    float specular_power = mix(128.0, 2.0, u_roughness);
    float specular = pow(max(dot(normal, half_vector), 0.0), specular_power);
    vec3 f0 = mix(vec3(0.04), albedo, u_metallic);
    vec3 diffuse = albedo * (1.0 - u_metallic) * ndotl;
    return (diffuse + f0 * specular * (1.0 - u_roughness * 0.5)) * radiance;
}
void main() {
    if (u_circle && length(vertex_uv - vec2(0.5)) > 0.5) {
        discard;
    }
    vec4 texel = u_textured ? texture(u_texture, vertex_uv) : vec4(1.0);
    vec4 surface_color = vertex_color * texel * u_tint;
    vec3 lit_color = surface_color.rgb;
    if (u_lit) {
        vec3 normal = normalize(vertex_normal);
        vec3 view_direction = normalize(u_view_position - vertex_world_position);
        lit_color = surface_color.rgb * u_ambient_color * u_ambient_intensity;
        lit_color += evaluate_light(
            u_light_color * u_light_intensity,
            normalize(u_light_direction),
            normal,
            view_direction,
            surface_color.rgb
        );
        for (int i = 0; i < u_point_count; ++i) {
            vec3 delta = u_point_positions[i] - vertex_world_position;
            float distance_to_light = length(delta);
            float falloff = pow(max(1.0 - distance_to_light / u_point_ranges[i], 0.0), 2.0);
            vec3 radiance = u_point_colors[i] * u_point_intensities[i] * falloff;
            lit_color += evaluate_light(radiance, normalize(delta), normal, view_direction, surface_color.rgb);
        }
        for (int i = 0; i < u_spot_count; ++i) {
            vec3 from_light = vertex_world_position - u_spot_positions[i];
            float distance_to_light = length(from_light);
            float falloff = pow(max(1.0 - distance_to_light / u_spot_ranges[i], 0.0), 2.0);
            float cone = dot(normalize(from_light), normalize(u_spot_directions[i]));
            float spot = smoothstep(u_spot_outer_cos[i], u_spot_inner_cos[i], cone);
            vec3 radiance = u_spot_colors[i] * u_spot_intensities[i] * falloff * spot;
            lit_color += evaluate_light(radiance, normalize(-from_light), normal, view_direction, surface_color.rgb);
        }
    }
    fragment_color = vec4(lit_color, surface_color.a);
}
"""

_UI_VERTEX_SHADER = """#version 330
in vec2 in_position;
in vec2 in_uv;
out vec2 vertex_uv;
void main() {
    gl_Position = vec4(in_position, 0.0, 1.0);
    vertex_uv = in_uv;
}
"""

_UI_FRAGMENT_SHADER = """#version 330
uniform sampler2D u_texture;
in vec2 vertex_uv;
out vec4 fragment_color;
void main() {
    fragment_color = texture(u_texture, vertex_uv);
}
"""


class GpuRenderer:
    """OpenGL 3.3 scene renderer; requires a current pygame OpenGL window."""

    def __init__(self, size: tuple[int, int]) -> None:
        import moderngl

        self.ctx = moderngl.create_context(require=330)
        self.width, self.height = size
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.scene_program = self.ctx.program(
            vertex_shader=_VERTEX_SHADER,
            fragment_shader=_FRAGMENT_SHADER,
        )
        self._mesh_cache: dict[int, tuple[object, object, object, int]] = {}
        self._textures: dict[str, tuple[object, int]] = {}
        self._sprite_vao = self._create_sprite_vao()
        self._ui_program = self.ctx.program(
            vertex_shader=_UI_VERTEX_SHADER,
            fragment_shader=_UI_FRAGMENT_SHADER,
        )
        ui_vertices = np.array(
            (
                (-1, -1, 0, 0), (1, -1, 1, 0), (1, 1, 1, 1),
                (-1, -1, 0, 0), (1, 1, 1, 1), (-1, 1, 0, 1),
            ),
            dtype="f4",
        )
        self._ui_buffer = self.ctx.buffer(ui_vertices.tobytes())
        self._ui_vao = self.ctx.vertex_array(
            self._ui_program,
            [(self._ui_buffer, "2f 2f", "in_position", "in_uv")],
        )
        self._ui_texture = self.ctx.texture(size, 4)
        self._ui_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._vram_bytes = (
            self._ui_texture.size[0] * self._ui_texture.size[1] * 4
            + self._ui_buffer.size
            + self._sprite_buffer.size
        )
        self._ui_uploaded = False
        self._set_default_uniforms()

    @property
    def vram_bytes(self) -> int:
        mesh_bytes = sum(entry[3] for entry in self._mesh_cache.values())
        texture_bytes = sum(entry[1] for entry in self._textures.values())
        return self._vram_bytes + mesh_bytes + texture_bytes

    def render(
        self,
        scene: Scene,
        *,
        viewport: tuple[int, int, int, int] | None = None,
        render_2d: bool = True,
        render_3d: bool = True,
        present: bool = True,
    ) -> None:
        import moderngl
        import pygame

        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.scissor = None
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)
        background = scene.background
        clear_color = (
            (background.r / 255, background.g / 255, background.b / 255, background.a / 255)
            if isinstance(background, Color)
            else (20 / 255, 22 / 255, 30 / 255, 1)
        )
        self.ctx.clear(*clear_color, depth=1.0)
        if viewport is not None:
            x, y, width, height = viewport
            gl_viewport = (x, self.height - y - height, width, height)
            self.ctx.viewport = gl_viewport
            self.ctx.scissor = gl_viewport
            self.ctx.clear(*clear_color, depth=1.0)
            self.ctx.scissor = None

        camera_3d = next(
            ((camera, transform) for _, camera, transform in scene.query(Camera3D, Transform) if camera.primary),
            None,
        )
        if render_3d and camera_3d:
            self._draw_3d(scene, camera_3d[0], camera_3d[1], viewport)
        if render_2d:
            camera_2d = next(
                ((camera, transform) for _, camera, transform in scene.query(Camera2D, Transform) if camera.primary),
                None,
            )
            self._draw_2d(scene, camera_2d, viewport)
        self.ctx.viewport = (0, 0, self.width, self.height)
        if present:
            pygame.display.flip()

    def draw_overlay(
        self,
        surface: Surface,
        *,
        present: bool = True,
        update_surface: bool = True,
    ) -> None:
        import moderngl
        import pygame

        if surface.get_size() != (self.width, self.height):
            raise ValueError("Overlay surface size must match the OpenGL window")
        if update_surface:
            self._ui_texture.write(pygame.image.tostring(surface, "RGBA", True))
            self._ui_uploaded = True
        elif not self._ui_uploaded:
            raise RuntimeError("The overlay texture must be initialized before it can be reused")
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self._ui_texture.use(location=0)
        self._ui_program["u_texture"].value = 0
        self._ui_vao.render(moderngl.TRIANGLES)
        if present:
            pygame.display.flip()

    def release(self) -> None:
        for _, buffer, vertex_array, _ in self._mesh_cache.values():
            vertex_array.release()
            buffer.release()
        for texture, _ in self._textures.values():
            texture.release()
        self._mesh_cache.clear()
        self._textures.clear()
        self._sprite_vao.release()
        self._sprite_buffer.release()
        self._ui_vao.release()
        self._ui_buffer.release()
        self._ui_texture.release()
        self._ui_program.release()
        self.scene_program.release()
        self.ctx.release()

    def _draw_3d(
        self,
        scene: Scene,
        camera: Camera3D,
        camera_transform: Transform,
        viewport: tuple[int, int, int, int] | None,
    ) -> None:
        import moderngl

        width, height = self._viewport_size(viewport)
        if camera.projection == "orthographic":
            projection = _orthographic(
                camera.orthographic_size,
                width / height,
                camera.near,
                camera.far,
            )
        else:
            projection = _perspective(camera.fov, width / height, camera.near, camera.far)
        camera_rotation = _rotation_matrix(camera_transform.world_rotation_quaternion)
        view = np.eye(4, dtype="f4")
        view[:3, :3] = camera_rotation.T
        camera_position = _vec3(camera_transform.world_position)
        view[:3, 3] = -camera_rotation.T @ camera_position
        light = next(iter(scene.query(DirectionalLight, Transform)), None)
        if light:
            _, light_component, light_transform = light
            light_direction = light_transform.world_rotation_quaternion.rotate(light_component.direction)
            light_color = light_component.color
            intensity = light_component.intensity
        else:
            light_direction = Vector3(-0.4, 0.8, -0.6).normalized()
            light_color = Color(255, 255, 255)
            intensity = 0.0
        ambient = next(iter(scene.query(AmbientLight)), None)
        if ambient:
            ambient_color = ambient[1].color
            ambient_intensity = ambient[1].intensity
        else:
            ambient_color = Color(255, 255, 255)
            ambient_intensity = 0.18
        program = self.scene_program
        program["u_light_direction"].value = tuple(_vec3(light_direction))
        program["u_light_color"].value = _rgb(light_color)
        program["u_light_intensity"].value = intensity
        program["u_ambient_color"].value = _rgb(ambient_color)
        program["u_ambient_intensity"].value = ambient_intensity
        program["u_view_position"].value = tuple(camera_position)
        program["u_lit"].value = True
        program["u_textured"].value = False
        program["u_circle"].value = False
        program["u_texture"].value = 0

        point_lights = sorted(
            scene.query(PointLight, Transform),
            key=lambda entry: (entry[2].world_position - camera_transform.world_position).length(),
        )[:8]
        program["u_point_count"].value = len(point_lights)
        if point_lights:
            point_positions = np.zeros((8, 3), dtype="f4")
            point_colors = np.zeros((8, 3), dtype="f4")
            point_intensities = np.zeros(8, dtype="f4")
            point_ranges = np.ones(8, dtype="f4")
            for index, (_, component, transform) in enumerate(point_lights):
                point_positions[index] = _vec3(transform.world_position)
                point_colors[index] = _rgb(component.color)
                point_intensities[index] = component.intensity
                point_ranges[index] = component.range
            program["u_point_positions"].write(point_positions.tobytes())
            program["u_point_colors"].write(point_colors.tobytes())
            program["u_point_intensities"].write(point_intensities.tobytes())
            program["u_point_ranges"].write(point_ranges.tobytes())

        spot_lights = sorted(
            scene.query(SpotLight, Transform),
            key=lambda entry: (entry[2].world_position - camera_transform.world_position).length(),
        )[:8]
        program["u_spot_count"].value = len(spot_lights)
        if spot_lights:
            spot_positions = np.zeros((8, 3), dtype="f4")
            spot_directions = np.zeros((8, 3), dtype="f4")
            spot_colors = np.zeros((8, 3), dtype="f4")
            spot_intensities = np.zeros(8, dtype="f4")
            spot_ranges = np.ones(8, dtype="f4")
            spot_inner_cos = np.zeros(8, dtype="f4")
            spot_outer_cos = np.zeros(8, dtype="f4")
            for index, (_, component, transform) in enumerate(spot_lights):
                direction = transform.world_rotation_quaternion.rotate(component.direction)
                spot_positions[index] = _vec3(transform.world_position)
                spot_directions[index] = _vec3(direction)
                spot_colors[index] = _rgb(component.color)
                spot_intensities[index] = component.intensity
                spot_ranges[index] = component.range
                spot_inner_cos[index] = np.cos(np.deg2rad(component.inner_angle))
                spot_outer_cos[index] = np.cos(np.deg2rad(component.outer_angle))
            program["u_spot_positions"].write(spot_positions.tobytes())
            program["u_spot_directions"].write(spot_directions.tobytes())
            program["u_spot_colors"].write(spot_colors.tobytes())
            program["u_spot_intensities"].write(spot_intensities.tobytes())
            program["u_spot_ranges"].write(spot_ranges.tobytes())
            program["u_spot_inner_cos"].write(spot_inner_cos.tobytes())
            program["u_spot_outer_cos"].write(spot_outer_cos.tobytes())

        meshes: list[object] = []
        for _, mesh_renderer, transform in scene.query(MeshRenderer, Transform):
            mesh = mesh_renderer.mesh
            meshes.append(mesh)
            vao = self._mesh_vao(mesh)
            model, normal = _model_matrix(transform)
            program["u_model"].write(model.T.astype("f4").tobytes())
            program["u_mvp"].write((projection @ view @ model).T.astype("f4").tobytes())
            program["u_normal_matrix"].write(normal.T.astype("f4").tobytes())
            program["u_tint"].value = _rgba(mesh_renderer.tint)
            program["u_roughness"].value = mesh_renderer.roughness
            program["u_metallic"].value = mesh_renderer.metallic
            vao.render(moderngl.TRIANGLES)
        self._prune_mesh_cache(meshes)

    def _draw_2d(
        self,
        scene: Scene,
        camera: tuple[Camera2D, Transform] | None,
        viewport: tuple[int, int, int, int] | None,
    ) -> None:
        import moderngl

        width, height = self._viewport_size(viewport)
        camera_component, camera_transform = camera if camera else (None, None)
        zoom = camera_component.zoom if camera_component else 1.0
        camera_position = camera_transform.world_position if camera_transform else Vector3()
        projection = np.eye(4, dtype="f4")
        projection[0, 0] = 2 * zoom / width
        projection[0, 3] = -2 * camera_position.x * zoom / width
        projection[1, 1] = 2 * zoom / height
        projection[1, 3] = -2 * camera_position.y * zoom / height
        program = self.scene_program
        program["u_lit"].value = False
        program["u_textured"].value = False
        program["u_light_color"].value = (1, 1, 1)
        program["u_tint"].value = (1, 1, 1, 1)
        program["u_roughness"].value = 1.0
        program["u_metallic"].value = 0.0
        program["u_normal_matrix"].write(np.eye(3, dtype="f4").tobytes())
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        for _, sprite, transform in sorted(
            scene.query(Sprite, Transform), key=lambda entry: entry[1].layer
        ):
            world_scale = transform.world_scale
            scale = Vector3(sprite.size[0] * world_scale.x, sprite.size[1] * world_scale.y, 1)
            model, _ = _model_matrix(transform, scale=scale)
            program["u_model"].write(model.T.astype("f4").tobytes())
            program["u_mvp"].write((projection @ model).T.astype("f4").tobytes())
            program["u_circle"].value = sprite.shape == "circle"
            program["u_tint"].value = _rgba(sprite.color)
            if sprite.image:
                texture = self._image_texture(sprite.image)
                texture.use(location=0)
                program["u_textured"].value = True
            else:
                program["u_textured"].value = False
            self._sprite_vao.render(moderngl.TRIANGLES)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)

    def _mesh_vao(self, mesh: object) -> object:
        key = id(mesh)
        cached = self._mesh_cache.get(key)
        if cached is not None and cached[0] is mesh:
            return cached[2]
        import moderngl

        data: list[float] = []
        for triangle, color in zip(mesh.triangles, mesh.colors):
            a, b, c = (mesh.vertices[index] for index in triangle)
            normal = (b - a).cross(c - a).normalized()
            rgba = _rgba(color)
            for vertex, uv in zip((a, b, c), ((0, 0), (1, 0), (1, 1))):
                data.extend((*_vec3(vertex), *_vec3(normal), *rgba, *uv))
        packed = np.asarray(data, dtype="f4")
        buffer = self.ctx.buffer(packed.tobytes())
        vertex_array = self.ctx.vertex_array(
            self.scene_program,
            [(buffer, "3f 3f 4f 2f", "in_position", "in_normal", "in_color", "in_uv")],
        )
        previous = self._mesh_cache.pop(key, None)
        if previous is not None:
            previous[2].release()
            previous[1].release()
        self._mesh_cache[key] = (mesh, buffer, vertex_array, packed.nbytes)
        return vertex_array

    def _prune_mesh_cache(self, meshes: list[object]) -> None:
        active = {id(mesh) for mesh in meshes}
        for key in tuple(self._mesh_cache):
            if key not in active:
                _, buffer, vertex_array, _ = self._mesh_cache.pop(key)
                vertex_array.release()
                buffer.release()

    def _image_texture(self, path: str) -> object:
        cached = self._textures.get(path)
        if cached:
            return cached[0]
        import moderngl
        import pygame

        image = pygame.image.load(str(Path(path).resolve())).convert_alpha()
        texture = self.ctx.texture(image.get_size(), 4, pygame.image.tostring(image, "RGBA", True))
        texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        texture_bytes = image.get_width() * image.get_height() * 4
        self._textures[path] = (texture, texture_bytes)
        return texture

    def _create_sprite_vao(self) -> object:
        import moderngl

        vertices = np.asarray(
            (
                (-0.5, -0.5, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0),
                (0.5, -0.5, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0),
                (0.5, 0.5, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1),
                (-0.5, -0.5, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0),
                (0.5, 0.5, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1),
                (-0.5, 0.5, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1),
            ),
            dtype="f4",
        )
        self._sprite_buffer = self.ctx.buffer(vertices.tobytes())
        return self.ctx.vertex_array(
            self.scene_program,
            [(self._sprite_buffer, "3f 3f 4f 2f", "in_position", "in_normal", "in_color", "in_uv")],
        )

    def _set_default_uniforms(self) -> None:
        program = self.scene_program
        program["u_texture"].value = 0
        self._ui_program["u_texture"].value = 0

    def _viewport_size(self, viewport: tuple[int, int, int, int] | None) -> tuple[int, int]:
        return (viewport[2], viewport[3]) if viewport else (self.width, self.height)


def _vec3(value: Vector3) -> np.ndarray:
    return np.asarray((value.x, value.y, value.z), dtype="f4")


def _rgb(color: Color) -> tuple[float, float, float]:
    return color.r / 255, color.g / 255, color.b / 255


def _rgba(color: Color) -> tuple[float, float, float, float]:
    return color.r / 255, color.g / 255, color.b / 255, color.a / 255


def _rotation_matrix(rotation: Quaternion) -> np.ndarray:
    q = rotation.normalized()
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype="f4",
    )


def _model_matrix(
    transform: Transform,
    *,
    scale: Vector3 | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rotation = _rotation_matrix(transform.world_rotation_quaternion)
    world_scale = scale or transform.world_scale
    linear = rotation @ np.diag(_vec3(world_scale))
    model = np.eye(4, dtype="f4")
    model[:3, :3] = linear
    model[:3, 3] = _vec3(transform.world_position)
    try:
        normal_matrix = np.linalg.inv(linear).T.astype("f4")
    except np.linalg.LinAlgError:
        normal_matrix = rotation
    return model, normal_matrix


def _perspective(fov: float, aspect: float, near: float, far: float) -> np.ndarray:
    focal = 1 / np.tan(np.deg2rad(fov) / 2)
    return np.asarray(
        (
            (focal / aspect, 0, 0, 0),
            (0, focal, 0, 0),
            (0, 0, (far + near) / (far - near), -(2 * far * near) / (far - near)),
            (0, 0, 1, 0),
        ),
        dtype="f4",
    )


def _orthographic(height: float, aspect: float, near: float, far: float) -> np.ndarray:
    width = height * aspect
    return np.asarray(
        (
            (2 / width, 0, 0, 0),
            (0, 2 / height, 0, 0),
            (0, 0, 2 / (far - near), -(far + near) / (far - near)),
            (0, 0, 0, 1),
        ),
        dtype="f4",
    )
