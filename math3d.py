"""Small dependency-free vector types used by the engine."""

from __future__ import annotations

from dataclasses import dataclass
from math import asin, atan2, cos, degrees, radians, sin, sqrt


@dataclass(frozen=True, slots=True)
class Vector2:
    x: float = 0.0
    y: float = 0.0

    def __add__(self, other: Vector2) -> Vector2:
        return Vector2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vector2) -> Vector2:
        return Vector2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Vector2:
        return Vector2(self.x * scalar, self.y * scalar)

    __rmul__ = __mul__

    def length(self) -> float:
        return sqrt(self.x * self.x + self.y * self.y)


@dataclass(frozen=True, slots=True)
class Vector3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, other: Vector3) -> Vector3:
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vector3) -> Vector3:
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: float) -> Vector3:
        return Vector3(self.x * scalar, self.y * scalar, self.z * scalar)

    __rmul__ = __mul__

    def dot(self, other: Vector3) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vector3) -> Vector3:
        return Vector3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def length(self) -> float:
        return sqrt(self.dot(self))

    def normalized(self) -> Vector3:
        magnitude = self.length()
        return self * (1.0 / magnitude) if magnitude else Vector3()

    def component_mul(self, other: Vector3) -> Vector3:
        return Vector3(self.x * other.x, self.y * other.y, self.z * other.z)


@dataclass(frozen=True, slots=True)
class Quaternion:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 1.0

    def __mul__(self, other: Quaternion) -> Quaternion:
        return Quaternion(
            self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
            self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
            self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w,
            self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
        )

    @classmethod
    def from_euler(cls, degrees: Vector3) -> Quaternion:
        half_x, half_y, half_z = (radians(value) / 2 for value in (degrees.x, degrees.y, degrees.z))
        qx = cls(sin(half_x), 0, 0, cos(half_x))
        qy = cls(0, sin(half_y), 0, cos(half_y))
        qz = cls(0, 0, sin(half_z), cos(half_z))
        return qz * qy * qx

    def normalized(self) -> Quaternion:
        length = sqrt(self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w)
        if length == 0:
            return Quaternion()
        return Quaternion(self.x / length, self.y / length, self.z / length, self.w / length)

    def conjugate(self) -> Quaternion:
        return Quaternion(-self.x, -self.y, -self.z, self.w)

    def rotate(self, vector: Vector3) -> Vector3:
        q = self.normalized()
        axis = Vector3(q.x, q.y, q.z)
        twice_cross = axis.cross(vector) * 2
        return vector + twice_cross * q.w + axis.cross(twice_cross)

    def to_euler(self) -> Vector3:
        q = self.normalized()
        sin_x_cos_y = 2 * (q.w * q.x + q.y * q.z)
        cos_x_cos_y = 1 - 2 * (q.x * q.x + q.y * q.y)
        sin_y = max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x)))
        sin_z_cos_y = 2 * (q.w * q.z + q.x * q.y)
        cos_z_cos_y = 1 - 2 * (q.y * q.y + q.z * q.z)
        return Vector3(
            degrees(atan2(sin_x_cos_y, cos_x_cos_y)),
            degrees(asin(sin_y)),
            degrees(atan2(sin_z_cos_y, cos_z_cos_y)),
        )


def rotate_euler(vector: Vector3, degrees: Vector3) -> Vector3:
    """Rotate a vector in X, then Y, then Z Euler order."""
    return Quaternion.from_euler(degrees).rotate(vector)


def inverse_rotate_euler(vector: Vector3, degrees: Vector3) -> Vector3:
    """Apply the inverse of :func:`rotate_euler`."""
    return Quaternion.from_euler(degrees).conjugate().rotate(vector)
