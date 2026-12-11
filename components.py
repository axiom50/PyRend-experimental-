"""Built-in engine components."""

from __future__ import annotations

from dataclasses import dataclass
from math import tan, radians

from .ecs import Component
from .math3d import Quaternion, Vector2, Vector3


@dataclass(frozen=True, slots=True)
class Color:
    r: int
    g: int
    b: int
    a: int = 255

    def __post_init__(self) -> None:
        if any(channel < 0 or channel > 255 for channel in (self.r, self.g, self.b, self.a)):
            raise ValueError("Color channels must be between 0 and 255")


class Transform(Component):
    def __init__(
        self,
        position: Vector3 | None = None,
        rotation: Vector3 | None = None,
        scale: Vector3 | None = None,
    ) -> None:
        self.position = position or Vector3()
        self.rotation = rotation or Vector3()
        self.scale = scale or Vector3(1, 1, 1)

    @property
    def world_position(self) -> Vector3:
        parent_transform = self._parent_transform()
        if parent_transform is None:
            return self.position
        offset = parent_transform.world_rotation_quaternion.rotate(
            self.position.component_mul(parent_transform.world_scale),
        )
        return parent_transform.world_position + offset

    @world_position.setter
    def world_position(self, value: Vector3) -> None:
        parent_transform = self._parent_transform()
        if parent_transform is None:
            self.position = value
            return
        offset = parent_transform.world_rotation_quaternion.conjugate().rotate(
            value - parent_transform.world_position
        )
        scale = parent_transform.world_scale
        if scale.x == 0 or scale.y == 0 or scale.z == 0:
            raise ValueError("Cannot set world position under a zero-scaled parent")
        self.position = Vector3(offset.x / scale.x, offset.y / scale.y, offset.z / scale.z)

    @property
    def world_rotation(self) -> Vector3:
        return self.world_rotation_quaternion.to_euler()

    @property
    def world_rotation_quaternion(self) -> Quaternion:
        parent_transform = self._parent_transform()
        local = Quaternion.from_euler(self.rotation)
        return parent_transform.world_rotation_quaternion * local if parent_transform else local

    @property
    def world_scale(self) -> Vector3:
        parent_transform = self._parent_transform()
        return self.scale.component_mul(parent_transform.world_scale) if parent_transform else self.scale

    def _parent_transform(self) -> Transform | None:
        parent = self.entity.parent
        while parent is not None:
            transform = parent.get(Transform)
            if transform is not None:
                return transform
            parent = parent.parent
        return None


class Sprite(Component):
    def __init__(
        self,
        color: Color = Color(255, 255, 255),
        size: tuple[int, int] = (32, 32),
        *,
        shape: str = "rect",
        image: str | None = None,
        layer: int = 0,
    ) -> None:
        if shape not in {"rect", "circle"}:
            raise ValueError("Sprite shape must be 'rect' or 'circle'")
        if size[0] <= 0 or size[1] <= 0:
            raise ValueError("Sprite dimensions must be positive")
        self.color = color
        self.size = size
        self.shape = shape
        self.image = image
        self.layer = layer
        self._surface = None


class Camera2D(Component):
    def __init__(self, *, zoom: float = 1.0, primary: bool = True) -> None:
        if zoom <= 0:
            raise ValueError("Camera zoom must be positive")
        self.zoom = zoom
        self.primary = primary


class Camera3D(Component):
    def __init__(
        self,
        *,
        fov: float = 70.0,
        near: float = 0.1,
        far: float = 1000.0,
        projection: str = "perspective",
        orthographic_size: float = 10.0,
        primary: bool = True,
    ) -> None:
        if not 1 <= fov < 179:
            raise ValueError("Camera field of view must be between 1 and 179 degrees")
        if near <= 0 or far <= near:
            raise ValueError("Camera planes must satisfy 0 < near < far")
        if projection not in {"perspective", "orthographic"}:
            raise ValueError("Camera projection must be 'perspective' or 'orthographic'")
        if orthographic_size <= 0:
            raise ValueError("Orthographic camera size must be positive")
        self.fov = fov
        self.near = near
        self.far = far
        self.projection = projection
        self.orthographic_size = orthographic_size
        self.primary = primary

    def focal_length(self, viewport_height: int) -> float:
        return viewport_height / (2 * tan(radians(self.fov) / 2))


class MeshRenderer(Component):
    def __init__(
        self,
        mesh: object,
        *,
        tint: Color = Color(255, 255, 255),
        roughness: float = 0.8,
        metallic: float = 0.0,
    ) -> None:
        if not 0 <= roughness <= 1 or not 0 <= metallic <= 1:
            raise ValueError("Material roughness and metallic values must be between 0 and 1")
        self.mesh = mesh
        self.tint = tint
        self.roughness = roughness
        self.metallic = metallic


class DirectionalLight(Component):
    def __init__(
        self,
        direction: Vector3 = Vector3(-0.4, 0.8, -0.6),
        *,
        color: Color = Color(255, 245, 225),
        intensity: float = 1.0,
    ) -> None:
        if intensity < 0:
            raise ValueError("Light intensity cannot be negative")
        if direction.length() == 0:
            raise ValueError("Light direction cannot be zero")
        self.direction = direction.normalized()
        self.color = color
        self.intensity = intensity


class AmbientLight(Component):
    def __init__(
        self,
        color: Color = Color(255, 255, 255),
        *,
        intensity: float = 0.18,
    ) -> None:
        if intensity < 0:
            raise ValueError("Ambient light intensity cannot be negative")
        self.color = color
        self.intensity = intensity


class PointLight(Component):
    def __init__(
        self,
        color: Color = Color(255, 255, 255),
        *,
        intensity: float = 2.0,
        range: float = 10.0,
    ) -> None:
        if intensity < 0:
            raise ValueError("Point light intensity cannot be negative")
        if range <= 0:
            raise ValueError("Point light range must be positive")
        self.color = color
        self.intensity = intensity
        self.range = range


class SpotLight(Component):
    def __init__(
        self,
        color: Color = Color(255, 255, 255),
        *,
        intensity: float = 4.0,
        range: float = 15.0,
        inner_angle: float = 20.0,
        outer_angle: float = 30.0,
        direction: Vector3 = Vector3(0, 0, 1),
    ) -> None:
        if intensity < 0:
            raise ValueError("Spot light intensity cannot be negative")
        if range <= 0:
            raise ValueError("Spot light range must be positive")
        if not 0 <= inner_angle < outer_angle < 90:
            raise ValueError("Spot angles must satisfy 0 <= inner < outer < 90")
        if direction.length() == 0:
            raise ValueError("Spot light direction cannot be zero")
        self.color = color
        self.intensity = intensity
        self.range = range
        self.inner_angle = inner_angle
        self.outer_angle = outer_angle
        self.direction = direction.normalized()


class Collider2D(Component):
    def __init__(
        self,
        size: Vector2 = Vector2(32, 32),
        *,
        offset: Vector2 = Vector2(),
        is_trigger: bool = False,
        enabled: bool = True,
    ) -> None:
        if size.x <= 0 or size.y <= 0:
            raise ValueError("Collider dimensions must be positive")
        self.size = size
        self.offset = offset
        self.is_trigger = is_trigger
        self.enabled = enabled


class RigidBody2D(Component):
    """A basic AABB physics body driven by the scene's fixed-step physics."""

    def __init__(
        self,
        *,
        mass: float = 1.0,
        velocity: Vector2 = Vector2(),
        gravity_scale: float = 1.0,
        linear_drag: float = 0.0,
        restitution: float = 0.0,
        is_static: bool = False,
    ) -> None:
        if mass <= 0:
            raise ValueError("Rigid body mass must be positive")
        if linear_drag < 0:
            raise ValueError("Linear drag cannot be negative")
        if not 0 <= restitution <= 1:
            raise ValueError("Restitution must be between 0 and 1")
        self.mass = mass
        self.velocity = velocity
        self.gravity_scale = gravity_scale
        self.linear_drag = linear_drag
        self.restitution = restitution
        self.is_static = is_static
        self._force = Vector2()

    def apply_force(self, force: Vector2) -> None:
        if not self.is_static:
            self._force = self._force + force

    def apply_impulse(self, impulse: Vector2) -> None:
        if not self.is_static:
            self.velocity = self.velocity + impulse * (1 / self.mass)

    def _consume_force(self) -> Vector2:
        force = self._force
        self._force = Vector2()
        return force
