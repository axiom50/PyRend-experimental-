"""Entity-component-system primitives and scene lifecycle."""

from __future__ import annotations

from collections.abc import Iterator
from math import exp
from typing import TypeVar

from .math3d import Vector2
from .events import EventBus


class Component:
    """Base class for attachable behavior and data."""

    entity: Entity
    scene: Scene

    def on_start(self) -> None:
        pass

    def update(self, dt: float) -> None:
        pass

    def fixed_update(self, dt: float) -> None:
        pass

    def on_destroy(self) -> None:
        pass

    def on_collision(self, other: Entity) -> None:
        pass

    def on_collision_stay(self, other: Entity) -> None:
        pass

    def on_collision_exit(self, other: Entity) -> None:
        pass

    def on_trigger_enter(self, other: Entity) -> None:
        pass

    def on_trigger_exit(self, other: Entity) -> None:
        pass


C = TypeVar("C", bound=Component)


class Entity:
    def __init__(self, name: str = "Entity", *, tag: str = "untagged") -> None:
        self.name = name
        self.tag = tag
        self.scene: Scene | None = None
        self._parent: Entity | None = None
        self._children: list[Entity] = []
        self._components: list[Component] = []
        self._started = False
        self._destroyed = False

    @property
    def parent(self) -> Entity | None:
        return self._parent

    @property
    def children(self) -> tuple[Entity, ...]:
        return tuple(self._children)

    @property
    def components(self) -> tuple[Component, ...]:
        return tuple(self._components)

    def add(self, component: C) -> C:
        if self._destroyed:
            raise RuntimeError("Cannot add a component to a destroyed entity")
        if any(type(existing) is type(component) for existing in self._components):
            raise ValueError(f"{type(component).__name__} is already attached")
        component.entity = self
        if self.scene is not None:
            component.scene = self.scene
        self._components.append(component)
        if self._started:
            component.on_start()
        return component

    def get(self, component_type: type[C]) -> C | None:
        return next((c for c in self._components if isinstance(c, component_type)), None)  # type: ignore[return-value]

    def require(self, component_type: type[C]) -> C:
        component = self.get(component_type)
        if component is None:
            raise LookupError(f"{self.name} has no {component_type.__name__}")
        return component

    def add_child(self, child: Entity) -> Entity:
        if child is self:
            raise ValueError("An entity cannot be its own parent")
        if self._destroyed or child._destroyed:
            raise RuntimeError("Destroyed entities cannot be parented")
        ancestor: Entity | None = self
        while ancestor is not None:
            if ancestor is child:
                raise ValueError("Parenting would create a scene-tree cycle")
            ancestor = ancestor.parent
        if self.scene is None and child.scene is not None:
            raise ValueError("A scene-owned entity cannot be parented under a detached entity")
        if self.scene is not None and child.scene not in (None, self.scene):
            raise ValueError("Parent and child must belong to the same scene")
        if child.parent is self:
            return child
        if child.parent is not None:
            child.parent._children.remove(child)
        child._parent = self
        self._children.append(child)
        if self.scene is not None:
            self.scene._add_subtree(child)
        return child

    def remove_child(self, child: Entity) -> None:
        if child.parent is not self:
            return
        self._children.remove(child)
        child._parent = None

    def set_parent(self, parent: Entity | None) -> None:
        if parent is self._parent:
            return
        if parent is None:
            if self._parent is not None:
                self._parent.remove_child(self)
            return
        parent.add_child(self)

    def remove(self, component_type: type[Component]) -> Component | None:
        component = self.get(component_type)
        if component is not None:
            component.on_destroy()
            self._components.remove(component)
        return component

    def destroy(self) -> None:
        if self._destroyed:
            return
        for child in tuple(self._children):
            child.destroy()
        for component in reversed(self._components):
            component.on_destroy()
        self._components.clear()
        self._destroyed = True
        if self._parent is not None:
            self._parent.remove_child(self)
        if self.scene is not None:
            self.scene.remove(self)

    def notify_collision(self, other: Entity) -> None:
        for component in self._components:
            component.on_collision(other)

    def notify_collision_stay(self, other: Entity) -> None:
        for component in self._components:
            component.on_collision_stay(other)

    def notify_collision_exit(self, other: Entity) -> None:
        for component in self._components:
            component.on_collision_exit(other)

    def notify_trigger_enter(self, other: Entity) -> None:
        for component in self._components:
            component.on_trigger_enter(other)

    def notify_trigger_exit(self, other: Entity) -> None:
        for component in self._components:
            component.on_trigger_exit(other)

    def _start(self, scene: Scene) -> None:
        self.scene = scene
        for component in self._components:
            component.scene = scene
        if self._started:
            return
        self._started = True
        for component in tuple(self._components):
            component.on_start()


class Scene:
    def __init__(
        self,
        name: str = "Scene",
        *,
        background: object | None = None,
        gravity: Vector2 = Vector2(0, -9.81),
    ) -> None:
        self.name = name
        self.background = background
        self.gravity = gravity
        self.events = EventBus()
        self._entities: list[Entity] = []
        self._started = False
        self._previous_collisions: dict[tuple[int, int], tuple[Entity, Entity, bool]] = {}

    @property
    def entities(self) -> tuple[Entity, ...]:
        return tuple(self._entities)

    @property
    def roots(self) -> tuple[Entity, ...]:
        return tuple(entity for entity in self._entities if entity.parent is None)

    def iter_tree(self) -> Iterator[tuple[Entity, int]]:
        def visit(entity: Entity, depth: int) -> Iterator[tuple[Entity, int]]:
            yield entity, depth
            for child in entity.children:
                if child.scene is self:
                    yield from visit(child, depth + 1)

        for root in self.roots:
            yield from visit(root, 0)

    def add(self, entity: Entity) -> Entity:
        root = entity
        while root.parent is not None:
            root = root.parent
        if root.scene is not None and root.scene is not self:
            raise ValueError("Entity already belongs to another scene")
        self._add_subtree(root)
        return entity

    def _add_subtree(self, entity: Entity) -> None:
        if entity._destroyed:
            raise RuntimeError("Cannot add a destroyed entity")
        if entity.scene is not None and entity.scene is not self:
            raise ValueError("Entity already belongs to another scene")
        if entity not in self._entities:
            self._entities.append(entity)
        entity.scene = self
        if self._started and not entity._started:
            entity._start(self)
        for child in entity.children:
            self._add_subtree(child)

    def remove(self, entity: Entity) -> None:
        if entity not in self._entities:
            return
        if entity.parent is not None:
            entity.parent.remove_child(entity)

        def remove_tree(node: Entity) -> None:
            for child in node.children:
                remove_tree(child)
            if node in self._entities:
                self._entities.remove(node)
            node.scene = None

        remove_tree(entity)

    def find(self, name: str) -> Entity | None:
        return next((entity for entity in self._entities if entity.name == name), None)

    def find_by_tag(self, tag: str) -> tuple[Entity, ...]:
        return tuple(entity for entity in self._entities if entity.tag == tag)

    def query(self, *component_types: type[Component]) -> Iterator[tuple[Entity, ...]]:
        for entity in tuple(self._entities):
            components = tuple(entity.get(kind) for kind in component_types)
            if all(component is not None for component in components):
                yield (entity, *components)  # type: ignore[misc]

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for entity, _ in tuple(self.iter_tree()):
            entity._start(self)

    def update(self, dt: float) -> None:
        for entity, _ in tuple(self.iter_tree()):
            for component in tuple(entity.components):
                component.update(dt)

    def fixed_update(self, dt: float) -> None:
        if dt < 0:
            raise ValueError("Fixed timestep cannot be negative")
        for entity, _ in tuple(self.iter_tree()):
            for component in tuple(entity.components):
                component.fixed_update(dt)
        self._integrate_bodies(dt)
        self._update_collisions()

    def _integrate_bodies(self, dt: float) -> None:
        from .components import RigidBody2D, Transform

        for entity, body, transform in self.query(RigidBody2D, Transform):
            if body.is_static:
                body.velocity = Vector2()
                continue
            if body.mass <= 0 or body.linear_drag < 0:
                raise ValueError(f"Invalid physics settings on entity {entity.name!r}")
            acceleration = self.gravity * body.gravity_scale + body._consume_force() * (1 / body.mass)
            velocity = body.velocity + acceleration * dt
            velocity = velocity * exp(-body.linear_drag * dt)
            body.velocity = velocity
            from .math3d import Vector3

            transform.world_position = transform.world_position + Vector3(velocity.x * dt, velocity.y * dt, 0)

    def _update_collisions(self) -> None:
        from .components import Collider2D, Transform

        colliders: list[tuple[Entity, Collider2D, Transform]] = []
        for entity, collider, transform in self.query(Collider2D, Transform):
            if collider.enabled:
                colliders.append((entity, collider, transform))
        bounds = sorted(
            ((_bounds(collider, transform), entity, collider, transform)
             for entity, collider, transform in colliders),
            key=lambda item: item[0][0],
        )
        candidates: list[tuple[Entity, Collider2D, Transform, Entity, Collider2D, Transform]] = []
        for index, (bounds_a, first, collider_a, transform_a) in enumerate(bounds):
            for bounds_b, second, collider_b, transform_b in bounds[index + 1 :]:
                if bounds_b[0] >= bounds_a[2]:
                    break
                if bounds_a[1] < bounds_b[3] and bounds_b[1] < bounds_a[3]:
                    candidates.append((first, collider_a, transform_a, second, collider_b, transform_b))

        current: dict[tuple[int, int], tuple[Entity, Entity, bool]] = {}
        for first, collider_a, transform_a, second, collider_b, transform_b in candidates:
            contact = _contact(collider_a, transform_a, collider_b, transform_b)
            if contact is None:
                continue
            pair = tuple(sorted((id(first), id(second))))
            is_trigger = collider_a.is_trigger or collider_b.is_trigger
            current[pair] = (first, second, is_trigger)
            previous = pair in self._previous_collisions
            if not is_trigger:
                _resolve_contact(first, transform_a, second, transform_b, contact)
            if not previous:
                first.notify_collision(second)
                second.notify_collision(first)
                self.events.emit("collision_enter", first=first, second=second)
                if is_trigger:
                    first.notify_trigger_enter(second)
                    second.notify_trigger_enter(first)
                    self.events.emit("trigger_enter", first=first, second=second)
            else:
                first.notify_collision_stay(second)
                second.notify_collision_stay(first)
                self.events.emit("collision_stay", first=first, second=second)

        for pair, (first, second, was_trigger) in self._previous_collisions.items():
            if pair not in current:
                first.notify_collision_exit(second)
                second.notify_collision_exit(first)
                self.events.emit("collision_exit", first=first, second=second)
                if was_trigger:
                    first.notify_trigger_exit(second)
                    second.notify_trigger_exit(first)
                    self.events.emit("trigger_exit", first=first, second=second)
        self._previous_collisions = current


def _bounds(collider: object, transform: object) -> tuple[float, float, float, float]:
    from .components import Collider2D, Transform

    assert isinstance(collider, Collider2D) and isinstance(transform, Transform)
    center_x = transform.world_position.x + collider.offset.x
    center_y = transform.world_position.y + collider.offset.y
    half_width = abs(collider.size.x * transform.world_scale.x) / 2
    half_height = abs(collider.size.y * transform.world_scale.y) / 2
    return (
        center_x - half_width, center_y - half_height,
        center_x + half_width, center_y + half_height,
    )


def _contact(
    collider_a: object, transform_a: object, collider_b: object, transform_b: object
) -> tuple[Vector2, float] | None:
    from .components import Collider2D, Transform

    assert isinstance(collider_a, Collider2D) and isinstance(collider_b, Collider2D)
    assert isinstance(transform_a, Transform) and isinstance(transform_b, Transform)
    a = _bounds(collider_a, transform_a)
    b = _bounds(collider_b, transform_b)
    overlap_x = min(a[2], b[2]) - max(a[0], b[0])
    overlap_y = min(a[3], b[3]) - max(a[1], b[1])
    if overlap_x <= 0 or overlap_y <= 0:
        return None
    center_a_x = (a[0] + a[2]) / 2
    center_a_y = (a[1] + a[3]) / 2
    center_b_x = (b[0] + b[2]) / 2
    center_b_y = (b[1] + b[3]) / 2
    if overlap_x <= overlap_y:
        return Vector2(1 if center_b_x >= center_a_x else -1, 0), overlap_x
    return Vector2(0, 1 if center_b_y >= center_a_y else -1), overlap_y


def _resolve_contact(
    first: Entity,
    transform_a: object,
    second: Entity,
    transform_b: object,
    contact: tuple[Vector2, float],
) -> None:
    from .components import RigidBody2D, Transform
    from .math3d import Vector3

    assert isinstance(transform_a, Transform) and isinstance(transform_b, Transform)
    body_a = first.get(RigidBody2D)
    body_b = second.get(RigidBody2D)
    inverse_a = 1 / body_a.mass if body_a and not body_a.is_static else 0
    inverse_b = 1 / body_b.mass if body_b and not body_b.is_static else 0
    inverse_sum = inverse_a + inverse_b
    if inverse_sum == 0:
        return
    normal, penetration = contact
    correction = normal * (max(penetration - 0.001, 0) * 0.8 / inverse_sum)
    transform_a.world_position = transform_a.world_position - Vector3(
        correction.x * inverse_a, correction.y * inverse_a, 0
    )
    transform_b.world_position = transform_b.world_position + Vector3(
        correction.x * inverse_b, correction.y * inverse_b, 0
    )
    velocity_a = body_a.velocity if body_a and not body_a.is_static else Vector2()
    velocity_b = body_b.velocity if body_b and not body_b.is_static else Vector2()
    relative_velocity = velocity_b - velocity_a
    normal_speed = relative_velocity.x * normal.x + relative_velocity.y * normal.y
    if normal_speed >= 0:
        return
    restitution_a = body_a.restitution if body_a and not body_a.is_static else 0
    restitution_b = body_b.restitution if body_b and not body_b.is_static else 0
    impulse_size = -(1 + min(restitution_a, restitution_b)) * normal_speed / inverse_sum
    impulse = normal * impulse_size
    if body_a and not body_a.is_static:
        body_a.velocity = body_a.velocity - impulse * inverse_a
    if body_b and not body_b.is_static:
        body_b.velocity = body_b.velocity + impulse * inverse_b

