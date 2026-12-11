"""Procedural meshes for common 3D shapes."""

from __future__ import annotations

from dataclasses import dataclass

from .components import Color
from .math3d import Vector3


@dataclass(frozen=True, slots=True)
class Mesh:
    vertices: tuple[Vector3, ...]
    triangles: tuple[tuple[int, int, int], ...]
    colors: tuple[Color, ...]
    pyforge_primitive: str | None = None
    pyforge_size: float | None = None
    pyforge_color: Color | None = None
    pyforge_radius: float | None = None

    def __post_init__(self) -> None:
        if len(self.triangles) != len(self.colors):
            raise ValueError("Each triangle must have exactly one color")
        if any(index < 0 or index >= len(self.vertices) for tri in self.triangles for index in tri):
            raise ValueError("Triangle vertex index is out of range")


def cube(size: float = 1.0, color: Color = Color(180, 190, 220)) -> Mesh:
    if size <= 0:
        raise ValueError("Cube size must be positive")
    half = size / 2
    vertices = (
        Vector3(-half, -half, -half), Vector3(half, -half, -half),
        Vector3(half, half, -half), Vector3(-half, half, -half),
        Vector3(-half, -half, half), Vector3(half, -half, half),
        Vector3(half, half, half), Vector3(-half, half, half),
    )
    faces = (
        (0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7),
        (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0),
    )
    factors = (0.55, 0.85, 0.65, 1.0, 0.9, 0.45)
    triangles: list[tuple[int, int, int]] = []
    colors: list[Color] = []
    for face, factor in zip(faces, factors):
        face_color = Color(
            round(color.r * factor),
            round(color.g * factor),
            round(color.b * factor),
            color.a,
        )
        triangles.extend(((face[0], face[2], face[1]), (face[0], face[3], face[2])))
        colors.extend((face_color, face_color))
    return Mesh(vertices, tuple(triangles), tuple(colors), "cube", size, color)


def plane(size: float = 10.0, color: Color = Color(90, 150, 100)) -> Mesh:
    if size <= 0:
        raise ValueError("Plane size must be positive")
    half = size / 2
    vertices = (
        Vector3(-half, 0, -half), Vector3(half, 0, -half),
        Vector3(half, 0, half), Vector3(-half, 0, half),
    )
    return Mesh(vertices, ((0, 2, 1), (0, 3, 2)), (color, color), "plane", size, color)


def sphere(
    radius: float = 1.0,
    color: Color = Color(120, 180, 240),
    *,
    segments: int = 12,
    rings: int = 8,
) -> Mesh:
    from math import cos, pi, sin

    if radius <= 0:
        raise ValueError("Sphere radius must be positive")
    if segments < 3 or rings < 2:
        raise ValueError("A sphere needs at least 3 segments and 2 rings")
    vertices: list[Vector3] = []
    for ring in range(rings + 1):
        latitude = pi * ring / rings
        y = radius * cos(latitude)
        ring_radius = radius * sin(latitude)
        for segment in range(segments):
            longitude = 2 * pi * segment / segments
            vertices.append(Vector3(
                ring_radius * cos(longitude),
                y,
                ring_radius * sin(longitude),
            ))
    triangles: list[tuple[int, int, int]] = []
    for ring in range(rings):
        for segment in range(segments):
            next_segment = (segment + 1) % segments
            top_left = ring * segments + segment
            top_right = ring * segments + next_segment
            bottom_left = (ring + 1) * segments + segment
            bottom_right = (ring + 1) * segments + next_segment
            triangles.extend(((top_left, top_right, bottom_left), (top_right, bottom_right, bottom_left)))
    return Mesh(tuple(vertices), tuple(triangles), (color,) * len(triangles), "sphere", radius, color)


def cylinder(
    radius: float = 0.5,
    height: float = 1.0,
    color: Color = Color(130, 170, 140),
    *,
    segments: int = 20,
) -> Mesh:
    from math import cos, pi, sin

    if radius <= 0 or height <= 0:
        raise ValueError("Cylinder dimensions must be positive")
    if segments < 3:
        raise ValueError("A cylinder needs at least 3 segments")
    half_height = height / 2
    vertices: list[Vector3] = []
    for y in (-half_height, half_height):
        for segment in range(segments):
            angle = 2 * pi * segment / segments
            vertices.append(Vector3(radius * cos(angle), y, radius * sin(angle)))
    bottom_center = len(vertices)
    vertices.append(Vector3(0, -half_height, 0))
    top_center = len(vertices)
    vertices.append(Vector3(0, half_height, 0))
    triangles: list[tuple[int, int, int]] = []
    for segment in range(segments):
        next_segment = (segment + 1) % segments
        bottom, bottom_next = segment, next_segment
        top, top_next = segments + segment, segments + next_segment
        triangles.extend((
            (bottom, top, bottom_next),
            (bottom_next, top, top_next),
            (bottom_center, bottom, bottom_next),
            (top_center, top_next, top),
        ))
    return Mesh(
        tuple(vertices), tuple(triangles), (color,) * len(triangles),
        "cylinder", height, color, radius,
    )
