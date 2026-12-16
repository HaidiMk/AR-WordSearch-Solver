"""Cell Map and 8-Neighbor Graph for Task T2.

Each cell stores:
- (row, col) indices
- center in the warped square-cell grid
- center projected back to the full-resolution camera frame via H_inv
- its valid 8-connected neighbors (used later by T3 search and T5 AR drawing)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

# 8 search directions: (name, d_row, d_col)
DIRECTIONS_8: Tuple[Tuple[str, int, int], ...] = (
    ("N", -1, 0),
    ("NE", -1, 1),
    ("E", 0, 1),
    ("SE", 1, 1),
    ("S", 1, 0),
    ("SW", 1, -1),
    ("W", 0, -1),
    ("NW", -1, -1),
)


@dataclass(frozen=True)
class Cell:
    """Single cell in the detected word-search grid."""

    row: int
    col: int
    warped_center: Tuple[float, float]
    image_center: Tuple[float, float]
    neighbors: Tuple[Tuple[int, int], ...]
    neighbor_by_dir: Dict[str, Tuple[int, int]]


@dataclass
class GridMap:
    """2D cell map with inverse-projected centers and 8-connected neighbors."""

    rows: int
    cols: int
    cell_size: int
    cells: List[List[Cell]]
    image_centers: np.ndarray  # shape (rows, cols, 2), float32

    def cell(self, row: int, col: int) -> Cell:
        return self.cells[row][col]

    def get_neighbors(self, row: int, col: int) -> Tuple[Tuple[int, int], ...]:
        return self.cells[row][col].neighbors

    def extract_cell_image(
        self,
        warped: np.ndarray,
        row: int,
        col: int,
        margin_frac: float = 0.0,
    ) -> np.ndarray:
        """Crop cell (row, col) from the warped grid (optional inner margin for T3)."""
        cs = self.cell_size
        pad = int(round(cs * margin_frac))
        y0 = row * cs + pad
        y1 = (row + 1) * cs - pad
        x0 = col * cs + pad
        x1 = (col + 1) * cs - pad
        return warped[y0:y1, x0:x1]


def build_grid_map(
    rows: int,
    cols: int,
    cell_size: int,
    H_inv: np.ndarray,
) -> GridMap:
    """Construct GridMap by projecting all warped cell centers back via H_inv."""
    if rows <= 0 or cols <= 0 or cell_size <= 0:
        raise ValueError("rows, cols, and cell_size must be positive integers.")

    xs = (np.arange(cols, dtype=np.float32) + 0.5) * float(cell_size)
    ys = (np.arange(rows, dtype=np.float32) + 0.5) * float(cell_size)
    grid_x, grid_y = np.meshgrid(xs, ys)
    warped_pts = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 1, 2)

    projected = cv2.perspectiveTransform(warped_pts, H_inv.astype(np.float64))
    image_centers = projected.reshape(rows, cols, 2).astype(np.float32)

    cells: List[List[Cell]] = []
    for r in range(rows):
        row_cells: List[Cell] = []
        for c in range(cols):
            neigh_list: List[Tuple[int, int]] = []
            neigh_map: Dict[str, Tuple[int, int]] = {}
            for dname, dr, dc in DIRECTIONS_8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    neigh_list.append((nr, nc))
                    neigh_map[dname] = (nr, nc)

            row_cells.append(
                Cell(
                    row=r,
                    col=c,
                    warped_center=(float(grid_x[r, c]), float(grid_y[r, c])),
                    image_center=(
                        float(image_centers[r, c, 0]),
                        float(image_centers[r, c, 1]),
                    ),
                    neighbors=tuple(neigh_list),
                    neighbor_by_dir=neigh_map,
                )
            )
        cells.append(row_cells)

    return GridMap(
        rows=rows,
        cols=cols,
        cell_size=cell_size,
        cells=cells,
        image_centers=image_centers,
    )
