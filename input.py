"""Frame-based keyboard and mouse state."""

from __future__ import annotations


class Input:
    def __init__(self) -> None:
        self._keys: set[int] = set()
        self._pressed: set[int] = set()
        self._released: set[int] = set()
        self._mouse_buttons: set[int] = set()
        self._mouse_pressed: set[int] = set()
        self._mouse_released: set[int] = set()
        self.mouse_position = (0, 0)
        self.quit_requested = False

    def begin_frame(self) -> None:
        self._pressed.clear()
        self._released.clear()
        self._mouse_pressed.clear()
        self._mouse_released.clear()

    def process(self, event: object, pygame: object) -> None:
        if event.type == pygame.QUIT:
            self.quit_requested = True
        elif event.type == pygame.KEYDOWN:
            if event.key not in self._keys:
                self._pressed.add(event.key)
            self._keys.add(event.key)
        elif event.type == pygame.KEYUP:
            self._keys.discard(event.key)
            self._released.add(event.key)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button not in self._mouse_buttons:
                self._mouse_pressed.add(event.button)
            self._mouse_buttons.add(event.button)
        elif event.type == pygame.MOUSEBUTTONUP:
            self._mouse_buttons.discard(event.button)
            self._mouse_released.add(event.button)
        self.mouse_position = pygame.mouse.get_pos()

    @staticmethod
    def _keycode(key: str) -> int:
        import pygame

        try:
            return pygame.key.key_code(key.lower())
        except ValueError as exc:
            raise ValueError(f"Unknown key name: {key}") from exc

    def key_down(self, key: str) -> bool:
        return self._keycode(key) in self._keys

    def key_pressed(self, key: str) -> bool:
        return self._keycode(key) in self._pressed

    def key_released(self, key: str) -> bool:
        return self._keycode(key) in self._released

    def mouse_down(self, button: int = 1) -> bool:
        return button in self._mouse_buttons

    def mouse_pressed(self, button: int = 1) -> bool:
        return button in self._mouse_pressed

    def mouse_released(self, button: int = 1) -> bool:
        return button in self._mouse_released
