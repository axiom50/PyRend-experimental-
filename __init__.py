"""PyForge: a compact 2D and 3D game engine."""

from .components import (
    AmbientLight,
    Camera2D,
    Camera3D,
    Collider2D,
    Color,
    DirectionalLight,
    MeshRenderer,
    PointLight,
    RigidBody2D,
    Sprite,
    SpotLight,
    Transform,
)
from .ecs import Component, Entity, Scene
from .engine import Engine
from .math3d import Vector2, Vector3

__all__ = [
    "AmbientLight",
    "Camera2D",
    "Camera3D",
    "Collider2D",
    "Color",
    "Component",
    "DirectionalLight",
    "Engine",
    "Entity",
    "MeshRenderer",
    "PointLight",
    "RigidBody2D",
    "Scene",
    "Sprite",
    "SpotLight",
    "Transform",
    "Vector2",
    "Vector3",
]
