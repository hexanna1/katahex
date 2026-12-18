#!/usr/bin/env python3
from __future__ import annotations

import math
import sys
import tkinter as tk

from play_common import GRID, SCRIPT_DIR, BoardGUI, parse_args


sys.path.insert(0, str((SCRIPT_DIR / "../python").resolve()))
import benty


Y_SIDE = "#525252"


class BentYGUI(BoardGUI):
    name = "Bent-Y"
    size_label = "width"
    text_scale = 2.0 / math.sqrt(3.0)
    supported_sizes = (5, 9, 13)
    display_positions = staticmethod(benty.display_positions)

    @staticmethod
    def build_topology(size: int) -> benty.BentYTopology:
        return benty.build_topology(benty.tensor_len_for_width(size))

    def layout(self) -> tuple[dict[int, tuple[float, float]], float]:
        canvas_width = max(320, self.canvas.winfo_width())
        canvas_height = max(320, self.canvas.winfo_height())
        margin = 40
        xs = [point[0] for point in self.normalized_positions.values()]
        ys = [point[1] for point in self.normalized_positions.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        scale = min(
            (canvas_width - 2 * margin) / (max_x - min_x),
            (canvas_height - 2 * margin) / (max_y - min_y),
        )
        center_x = canvas_width / 2
        center_y = canvas_height / 2
        board_center_x = (min_x + max_x) / 2
        board_center_y = (min_y + max_y) / 2
        positions = {
            pos: (
                center_x + (x - board_center_x) * scale,
                center_y + (y - board_center_y) * scale,
            )
            for pos, (x, y) in self.normalized_positions.items()
        }
        radius = max(7.0, min(42.0, scale * 26.0 / (63.0 * self.size)))
        return positions, radius

    def draw_board(self, positions, radius, occupied, visit_denom) -> None:
        for a, b in self.topology.edges:
            common_sides = self.topology.side_masks[a] & self.topology.side_masks[b]
            color = GRID
            line_width = max(1.0, radius * 0.12)
            if common_sides:
                color = Y_SIDE
                line_width = max(2.0, radius * 0.19)
            self.canvas.create_line(*positions[a], *positions[b], fill=color, width=line_width)

        for pos in self.topology.playable:
            x, y = positions[pos]
            player = occupied.get(pos)
            fill = self.player_colors[player] if player else self.analysis_fill(pos, visit_denom)
            self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=fill, outline=GRID, width=1)


def main() -> int:
    args = parse_args("Bent-Y", BentYGUI.supported_sizes, 9, "by-t4", size_label="width")
    args.engine = args.engine.expanduser().resolve()
    args.config = args.config.expanduser().resolve()
    args.model = args.model.expanduser().resolve()
    root = tk.Tk()
    BentYGUI(root, args)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
