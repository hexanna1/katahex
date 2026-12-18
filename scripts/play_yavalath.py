#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
import math

from play_common import GRID, SCRIPT_DIR, BoardGUI, run_gui


@dataclass(frozen=True)
class YavalathTopology:
    tensor_len: int
    playable: tuple[int, ...]


class YavalathGUI(BoardGUI):
    name = "Yavalath"
    allow_pass = False
    allow_swap = False
    supported_sizes = tuple(range(2, 12))

    @staticmethod
    def build_topology(size: int) -> YavalathTopology:
        n = 2 * size - 1
        radius = size - 1
        playable = tuple(
            y * n + x
            for y in range(n) for x in range(n)
            if radius <= x + y <= 3 * radius
        )
        return YavalathTopology(n, playable)

    @staticmethod
    def display_positions(topology: YavalathTopology) -> dict[int, tuple[float, float]]:
        n = topology.tensor_len
        radius = (n - 1) / 2
        return {
            pos: (
                (pos % n + 0.5 * (pos // n) - 1.5 * radius) / radius,
                math.sqrt(3) / 2 * (pos // n - radius) / radius,
            )
            for pos in topology.playable
        }

    def layout(self) -> tuple[dict[int, tuple[float, float]], float]:
        canvas_width = max(300, self.canvas.winfo_width())
        canvas_height = max(300, self.canvas.winfo_height())
        sq3 = math.sqrt(3.0)
        board_w_units = sq3 * (2 * self.size - 1)
        board_h_units = 3 * (self.size - 1) + 2
        radius = min((canvas_width - 80) / board_w_units, (canvas_height - 80) / board_h_units)
        radius = max(8.0, min(radius, 42.0))
        scale = sq3 * (self.size - 1) * radius
        positions = {
            pos: (canvas_width / 2 + x * scale, canvas_height / 2 + y * scale)
            for pos, (x, y) in self.normalized_positions.items()
        }
        return positions, radius

    def _poly(self, cx: float, cy: float, radius: float) -> list[float]:
        pts: list[float] = []
        for deg in (90, 30, -30, -90, -150, 150):
            angle = math.radians(deg)
            pts.extend([cx + radius * math.cos(angle), cy + radius * math.sin(angle)])
        return pts

    def draw_board(self, positions, radius, occupied, visit_denom) -> None:
        for pos in self.topology.playable:
            x, y = positions[pos]
            player = occupied.get(pos)
            fill = self.player_colors[player] if player else self.analysis_fill(pos, visit_denom)
            self.canvas.create_polygon(self._poly(x, y, radius), fill=fill, outline=GRID, width=1)

    @staticmethod
    def position_finished(moves, topology) -> bool:
        if not moves:
            return False
        move = moves[-1]
        if move.pos is None:
            return False
        occupied = {move.pos: move.player for move in moves if move.pos is not None}
        if len(occupied) == len(topology.playable):
            return True
        n = topology.tensor_len
        x, y = move.pos % n, move.pos // n
        for dx, dy in ((1, 0), (0, 1), (1, -1)):
            length = 1
            for sign in (-1, 1):
                xx, yy = x + sign * dx, y + sign * dy
                while 0 <= xx < n and 0 <= yy < n and occupied.get(yy * n + xx) == move.player:
                    length += 1
                    xx, yy = xx + sign * dx, yy + sign * dy
            if length >= 3:
                return True
        return False


if __name__ == "__main__":
    raise SystemExit(run_gui(YavalathGUI, 5, "yavalath-t4", SCRIPT_DIR / "../build-engine-y/katago"))
