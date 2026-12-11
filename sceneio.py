"""JSON scene persistence for the built-in PyForge components."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
from .ecs import Entity, Scene
from .math3d import Vector2, Vector3
from .primitives import cube, cylinder, plane, sphere


def scene_to_dict(scene: Scene) -> dict[str, Any]:
    background = scene.background
    data: dict[str, Any] = {
        "format": "pyforge-scene",
        "version": 1,
        "name": scene.name,
        "background": _color_to_list(background) if isinstance(background, Color) else [20, 22, 30, 255],
        "gravity": [scene.gravity.x, scene.gravity.y],
        "entities": [],
    }
    entity_indices = {id(entity): index for index, entity in enumerate(scene.entities)}
    for entity in scene.entities:
        components: list[dict[str, Any]] = []
        for component in entity.components:
            if isinstance(component, Transform):
                components.append({
                    "type": "Transform",
                    "position": _vector3_to_list(component.position),
                    "rotation": _vector3_to_list(component.rotation),
                    "scale": _vector3_to_list(component.scale),
                })
            elif isinstance(component, Sprite):
                components.append({
                    "type": "Sprite",
                    "color": _color_to_list(component.color),
                    "size": list(component.size),
                    "shape": component.shape,
                    "image": component.image,
                    "layer": component.layer,
                })
            elif isinstance(component, Camera2D):
                components.append({"type": "Camera2D", "zoom": component.zoom, "primary": component.primary})
            elif isinstance(component, Camera3D):
                components.append({
                    "type": "Camera3D", "fov": component.fov, "near": component.near,
                    "far": component.far, "projection": component.projection,
                    "orthographic_size": component.orthographic_size, "primary": component.primary,
                })
            elif isinstance(component, DirectionalLight):
                components.append({
                    "type": "DirectionalLight",
                    "direction": _vector3_to_list(component.direction),
                    "color": _color_to_list(component.color),
                    "intensity": component.intensity,
                })
            elif isinstance(component, AmbientLight):
                components.append({
                    "type": "AmbientLight",
                    "color": _color_to_list(component.color),
                    "intensity": component.intensity,
                })
            elif isinstance(component, PointLight):
                components.append({
                    "type": "PointLight",
                    "color": _color_to_list(component.color),
                    "intensity": component.intensity,
                    "range": component.range,
                })
            elif isinstance(component, SpotLight):
                components.append({
                    "type": "SpotLight",
                    "color": _color_to_list(component.color),
                    "intensity": component.intensity,
                    "range": component.range,
                    "inner_angle": component.inner_angle,
                    "outer_angle": component.outer_angle,
                    "direction": _vector3_to_list(component.direction),
                })
            elif isinstance(component, Collider2D):
                components.append({
                    "type": "Collider2D",
                    "size": [component.size.x, component.size.y],
                    "offset": [component.offset.x, component.offset.y],
                    "is_trigger": component.is_trigger,
                    "enabled": component.enabled,
                })
            elif isinstance(component, RigidBody2D):
                components.append({
                    "type": "RigidBody2D",
                    "mass": component.mass,
                    "velocity": [component.velocity.x, component.velocity.y],
                    "gravity_scale": component.gravity_scale,
                    "linear_drag": component.linear_drag,
                    "restitution": component.restitution,
                    "is_static": component.is_static,
                })
            elif isinstance(component, MeshRenderer):
                mesh = component.mesh
                mesh_type = getattr(mesh, "pyforge_primitive", None)
                mesh_size = getattr(mesh, "pyforge_size", None)
                if mesh_type not in {"cube", "plane", "sphere", "cylinder"} or mesh_size is None:
                    raise ValueError(f"Mesh on entity {entity.name!r} is not a serializable built-in primitive")
                components.append({
                    "type": "MeshRenderer", "primitive": mesh_type, "size": mesh_size,
                    "radius": mesh.pyforge_radius,
                    "color": _color_to_list(mesh.pyforge_color or Color(255, 255, 255)),
                    "tint": _color_to_list(component.tint),
                    "roughness": component.roughness,
                    "metallic": component.metallic,
                })
            else:
                raise ValueError(
                    f"Component {type(component).__name__} on entity {entity.name!r} "
                    "does not support scene serialization"
                )
        parent_index = entity_indices.get(id(entity.parent)) if entity.parent else None
        data["entities"].append({
            "name": entity.name,
            "tag": entity.tag,
            "parent": parent_index,
            "components": components,
        })
    return data


def scene_from_dict(data: dict[str, Any]) -> Scene:
    if data.get("format") != "pyforge-scene" or data.get("version") != 1:
        raise ValueError("Unsupported or invalid PyForge scene file")
    gravity = _vector2_from_list(data.get("gravity", [0, -9.81]))
    scene = Scene(
        str(data.get("name", "Scene")),
        background=_color_from_list(data.get("background", [20, 22, 30, 255])),
        gravity=gravity,
    )
    entities = data.get("entities")
    if not isinstance(entities, list):
        raise ValueError("Scene entities must be a list")
    created: list[Entity] = []
    for item in entities:
        if not isinstance(item, dict) or not isinstance(item.get("components"), list):
            raise ValueError("Each scene entity must contain a component list")
        entity = Entity(str(item.get("name", "Entity")), tag=str(item.get("tag", "untagged")))
        for spec in item["components"]:
            if not isinstance(spec, dict):
                raise ValueError("Scene component entries must be objects")
            kind = spec.get("type")
            if kind == "Transform":
                entity.add(Transform(
                    position=_vector3_from_list(spec.get("position", [0, 0, 0])),
                    rotation=_vector3_from_list(spec.get("rotation", [0, 0, 0])),
                    scale=_vector3_from_list(spec.get("scale", [1, 1, 1])),
                ))
            elif kind == "Sprite":
                entity.add(Sprite(
                    color=_color_from_list(spec.get("color", [255, 255, 255, 255])),
                    size=tuple(spec.get("size", [32, 32])),
                    shape=str(spec.get("shape", "rect")),
                    image=spec.get("image"),
                    layer=int(spec.get("layer", 0)),
                ))
            elif kind == "Camera2D":
                entity.add(Camera2D(zoom=float(spec.get("zoom", 1)), primary=bool(spec.get("primary", True))))
            elif kind == "Camera3D":
                entity.add(Camera3D(
                    fov=float(spec.get("fov", 70)),
                    near=float(spec.get("near", 0.1)),
                    far=float(spec.get("far", 1000)),
                    projection=str(spec.get("projection", "perspective")),
                    orthographic_size=float(spec.get("orthographic_size", 10)),
                    primary=bool(spec.get("primary", True)),
                ))
            elif kind == "DirectionalLight":
                entity.add(DirectionalLight(
                    direction=_vector3_from_list(spec.get("direction", [-0.4, 0.8, -0.6])),
                    color=_color_from_list(spec.get("color", [255, 245, 225, 255])),
                    intensity=float(spec.get("intensity", 1)),
                ))
            elif kind == "AmbientLight":
                entity.add(AmbientLight(
                    color=_color_from_list(spec.get("color", [255, 255, 255, 255])),
                    intensity=float(spec.get("intensity", 0.18)),
                ))
            elif kind == "PointLight":
                entity.add(PointLight(
                    color=_color_from_list(spec.get("color", [255, 255, 255, 255])),
                    intensity=float(spec.get("intensity", 2)),
                    range=float(spec.get("range", 10)),
                ))
            elif kind == "SpotLight":
                entity.add(SpotLight(
                    color=_color_from_list(spec.get("color", [255, 255, 255, 255])),
                    intensity=float(spec.get("intensity", 4)),
                    range=float(spec.get("range", 15)),
                    inner_angle=float(spec.get("inner_angle", 20)),
                    outer_angle=float(spec.get("outer_angle", 30)),
                    direction=_vector3_from_list(spec.get("direction", [0, 0, 1])),
                ))
            elif kind == "Collider2D":
                entity.add(Collider2D(
                    size=_vector2_from_list(spec.get("size", [32, 32])),
                    offset=_vector2_from_list(spec.get("offset", [0, 0])),
                    is_trigger=bool(spec.get("is_trigger", False)),
                    enabled=bool(spec.get("enabled", True)),
                ))
            elif kind == "RigidBody2D":
                entity.add(RigidBody2D(
                    mass=float(spec.get("mass", 1)),
                    velocity=_vector2_from_list(spec.get("velocity", [0, 0])),
                    gravity_scale=float(spec.get("gravity_scale", 1)),
                    linear_drag=float(spec.get("linear_drag", 0)),
                    restitution=float(spec.get("restitution", 0)),
                    is_static=bool(spec.get("is_static", False)),
                ))
            elif kind == "MeshRenderer":
                primitive = spec.get("primitive")
                size = float(spec.get("size", 1))
                color = _color_from_list(spec.get("color", [255, 255, 255, 255]))
                if primitive == "cube":
                    mesh = cube(size, color)
                elif primitive == "plane":
                    mesh = plane(size, color)
                elif primitive == "sphere":
                    mesh = sphere(size, color)
                elif primitive == "cylinder":
                    mesh = cylinder(float(spec.get("radius", 0.5)), size, color)
                else:
                    raise ValueError(f"Unknown built-in mesh primitive: {primitive!r}")
                entity.add(MeshRenderer(
                    mesh,
                    tint=_color_from_list(spec.get("tint", [255, 255, 255, 255])),
                    roughness=float(spec.get("roughness", 0.8)),
                    metallic=float(spec.get("metallic", 0)),
                ))
            else:
                raise ValueError(f"Unknown scene component type: {kind!r}")
        created.append(entity)
    for index, item in enumerate(entities):
        parent_index = item.get("parent")
        if parent_index is None:
            continue
        if not isinstance(parent_index, int) or isinstance(parent_index, bool):
            raise ValueError(f"Entity {index} has an invalid parent index")
        if not 0 <= parent_index < len(created) or parent_index == index:
            raise ValueError(f"Entity {index} references an invalid parent")
        created[parent_index].add_child(created[index])
    for entity in created:
        if entity.parent is None:
            scene.add(entity)
    return scene


def save_scene(scene: Scene, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(scene_to_dict(scene), indent=2) + "\n", encoding="utf-8")


def load_scene(path: str | Path) -> Scene:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Scene file must contain a JSON object")
    return scene_from_dict(data)


def _vector3_to_list(value: Vector3) -> list[float]:
    return [value.x, value.y, value.z]


def _vector3_from_list(value: Any) -> Vector3:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("Expected a three-value vector")
    return Vector3(*(float(part) for part in value))


def _vector2_from_list(value: Any) -> Vector2:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("Expected a two-value vector")
    return Vector2(*(float(part) for part in value))


def _color_to_list(value: Color) -> list[int]:
    return [value.r, value.g, value.b, value.a]


def _color_from_list(value: Any) -> Color:
    if not isinstance(value, list) or len(value) not in (3, 4):
        raise ValueError("Expected an RGB or RGBA color")
    channels = [int(channel) for channel in value]
    return Color(*channels) if len(channels) == 4 else Color(*channels)
