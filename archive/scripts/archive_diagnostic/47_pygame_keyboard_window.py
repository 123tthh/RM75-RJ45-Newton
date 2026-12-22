#!/usr/bin/env python3
# Local documentation references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/gui/reference_keyboard_shortcuts.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""Small pygame keyboard-focus window for the RJ45 Isaac Lab manual probe."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame


PROTOCOL_PREFIX = "RJ45_INPUT "
WINDOW_SIZE = (700, 520)
MOTION_KEYS = {
    pygame.K_UP: "UP",
    pygame.K_DOWN: "DOWN",
    pygame.K_LEFT: "LEFT",
    pygame.K_RIGHT: "RIGHT",
    pygame.K_PAGEUP: "PAGEUP",
    pygame.K_PAGEDOWN: "PAGEDOWN",
    pygame.K_1: "1",
    pygame.K_2: "2",
    pygame.K_3: "3",
    pygame.K_4: "4",
    pygame.K_5: "5",
    pygame.K_6: "6",
    pygame.K_SPACE: "SPACE",
}
COMMAND_KEYS = {
    pygame.K_BACKSPACE: "reset",
    pygame.K_RETURN: "snapshot",
    pygame.K_p: "snapshot",
    pygame.K_ESCAPE: "exit",
}
CONTROL_ROWS = (
    ("UP / DOWN", "plug world +X / -X"),
    ("LEFT / RIGHT", "plug world +Y / -Y"),
    ("PGUP / PGDN", "up +Z / down -Z (insert)"),
    ("1 / 2", "rotate world +X / -X"),
    ("3 / 4", "rotate world +Y / -Y"),
    ("5 / 6", "rotate world +Z / -Z"),
    ("SPACE", "zero action / hold"),
    ("BACKSPACE", "reset pre-insert pose"),
    ("P / ENTER", "save diagnostic snapshot"),
    ("ESC", "exit both windows"),
)


def _emit(message_type: str, **fields: object) -> None:
    payload = {"type": message_type, **fields}
    print(PROTOCOL_PREFIX + json.dumps(payload, separators=(",", ":")), flush=True)


def _emit_state(pressed: set[str]) -> None:
    _emit("state", pressed=sorted(pressed))


def _draw(screen: pygame.Surface, font: pygame.font.Font, small_font: pygame.font.Font, pressed: set[str]) -> None:
    background = (15, 18, 23)
    normal = (218, 224, 232)
    muted = (145, 157, 171)
    active = (74, 222, 128)
    warning = (255, 190, 80)
    screen.fill(background)

    title = font.render("RJ45 MANUAL CONTROL", True, normal)
    screen.blit(title, (24, 18))
    focus_text = "FOCUSED - keys control the plug" if pygame.key.get_focused() else "CLICK THIS WINDOW TO CONTROL"
    focus_color = active if pygame.key.get_focused() else warning
    screen.blit(small_font.render(focus_text, True, focus_color), (24, 54))

    y = 94
    for keys, description in CONTROL_ROWS:
        row_keys = {part.strip() for part in keys.split("/")}
        if keys == "PGUP / PGDN":
            row_keys = {"PAGEUP", "PAGEDOWN"}
        is_active = bool(row_keys & pressed) or (keys == "SPACE" and "SPACE" in pressed)
        key_color = active if is_active else normal
        screen.blit(font.render(keys, True, key_color), (30, y))
        screen.blit(small_font.render(description, True, muted), (175, y + 3))
        y += 37

    active_text = "ACTIVE: " + (" ".join(sorted(pressed)) if pressed else "none")
    screen.blit(small_font.render(active_text, True, active if pressed else muted), (24, 472))
    pygame.display.flip()


def main() -> int:
    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode(WINDOW_SIZE)
        pygame.display.set_caption("RJ45 Keyboard Control")
        font = pygame.font.SysFont("DejaVu Sans Mono", 24, bold=True)
        small_font = pygame.font.SysFont("DejaVu Sans Mono", 19)
        clock = pygame.time.Clock()
        pressed: set[str] = set()
        running = True
        _emit("ready", pygame_version=pygame.version.ver)
        _emit_state(pressed)

        while running:
            state_changed = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    _emit("command", command="exit")
                    running = False
                elif event.type == pygame.WINDOWFOCUSLOST:
                    if pressed:
                        pressed.clear()
                        state_changed = True
                elif event.type == pygame.KEYDOWN:
                    if event.key in COMMAND_KEYS:
                        command = COMMAND_KEYS[event.key]
                        _emit("command", command=command)
                        if command == "exit":
                            running = False
                    elif event.key in MOTION_KEYS:
                        key_name = MOTION_KEYS[event.key]
                        if key_name not in pressed:
                            pressed.add(key_name)
                            state_changed = True
                elif event.type == pygame.KEYUP and event.key in MOTION_KEYS:
                    key_name = MOTION_KEYS[event.key]
                    if key_name in pressed:
                        pressed.discard(key_name)
                        state_changed = True
            if state_changed:
                _emit_state(pressed)
            _draw(screen, font, small_font, pressed)
            clock.tick(60)
    except Exception as error:
        _emit("error", message=repr(error))
        return 1
    finally:
        pygame.font.quit()
        pygame.display.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
