from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol


@dataclass(frozen=True)
class Rect:
    left: int
    top: int
    width: int
    height: int


class ScreenImage(Protocol):
    @property
    def rgb(self) -> bytes: ...

    @property
    def size(self) -> tuple[int, int]: ...


@dataclass(frozen=True)
class Frame:
    bounds: Rect
    image: ScreenImage
    sequence: int


class Activity(Enum):
    UNKNOWN = auto()
    IDLE = auto()
    MOVING = auto()
    CHOPPING = auto()


@dataclass(frozen=True)
class Observation:
    # Rectangles are relative to the captured client area, never screen coordinates.
    inventory_full: bool | None = None
    bank_open: bool | None = None
    at_bank: bool | None = None
    at_trees: bool | None = None
    deposit_verified: bool | None = None
    log_count: int | None = None
    bank_log_count: int | None = None
    bank_log_candidate: int | None = None
    hover: str | None = None
    scene_candidate: str | None = None
    minimap_position: tuple[int, int] | None = None
    tree_candidate: tuple[int, int] | None = None
    bank_candidate: tuple[int, int] | None = None
    # Bank inventory must classify all 28 slots; unsupported labels prevent deposit.
    inventory_slots: tuple[str, ...] | None = None
    activity: Activity = Activity.UNKNOWN
    tree: Rect | None = None
    waypoint: Rect | None = None
    waypoint_id: str | None = None
    waypoint_reached: bool | None = None
    waypoint_distance: float | None = None
    waypoint_is_final: bool | None = None
    bank: Rect | None = None
    deposit: Rect | None = None
    close_bank: Rect | None = None
