"""Game loop, pygame window, timing and scene management."""

from __future__ import annotations

from .ecs import Scene
from .gpu import GpuRenderer
from .input import Input


class Engine:
    def __init__(
        self,
        scene: Scene,
        *,
        title: str = "PyForge",
        resolution: tuple[int, int] = (960, 540),
        target_fps: int = 0,
        fixed_delta: float = 1 / 60,
        max_frame_delta: float = 0.25,
    ) -> None:
        if resolution[0] <= 0 or resolution[1] <= 0:
            raise ValueError("Resolution dimensions must be positive")
        if target_fps < 0 or fixed_delta <= 0 or max_frame_delta <= 0:
            raise ValueError("Target frame rate cannot be negative and time steps must be positive")
        self.scene = scene
        self.title = title
        self.resolution = resolution
        self.target_fps = target_fps
        self.fixed_delta = fixed_delta
        self.max_frame_delta = max_frame_delta
        self.input = Input()
        self.running = False
        self._next_scene: Scene | None = None
        self._pygame = None
        self._renderer: GpuRenderer | None = None
        self._clock = None

    def change_scene(self, scene: Scene) -> None:
        self._next_scene = scene

    def _activate_pending_scene(self) -> None:
        if self._next_scene is None:
            return
        self.scene = self._next_scene
        self._next_scene = None
        self.scene.start()

    def run(self) -> None:
        import pygame

        self._pygame = pygame
        pygame.init()
        try:
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
            pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
            pygame.display.set_mode(
                self.resolution,
                pygame.OPENGL | pygame.DOUBLEBUF,
                vsync=0,
            )
            self.resolution = pygame.display.get_window_size()
            pygame.display.set_caption(self.title)
            self._renderer = GpuRenderer(self.resolution)
            self._clock = pygame.time.Clock()
            self.scene.start()
            self.running = True
            accumulator = 0.0
            while self.running:
                self.input.begin_frame()
                for event in pygame.event.get():
                    self.input.process(event, pygame)
                if self.input.quit_requested:
                    self.running = False
                    break
                dt = min(self._clock.tick(self.target_fps) / 1000.0, self.max_frame_delta)
                accumulator += dt
                self.scene.update(dt)
                while accumulator >= self.fixed_delta:
                    self.scene.fixed_update(self.fixed_delta)
                    accumulator -= self.fixed_delta
                self._activate_pending_scene()
                self._renderer.render(self.scene)
        finally:
            self.running = False
            if self._renderer is not None:
                self._renderer.release()
                self._renderer = None
            pygame.quit()

    def stop(self) -> None:
        self.running = False
