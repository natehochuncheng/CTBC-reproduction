"""Isaac Lab approximation of the CTBC paper's mixed terrain curriculum.

The paper describes an 8 m square terrain, ten difficulty rows and ten type
columns (1 smooth slope, 1 rough slope, 6 stairs, 2 obstacles). It does not
fully specify geometry for each tile. This module interprets 8 m as each
sub-terrain size, and uses Isaac Lab's pyramid geometry, random grid and
explicitly chosen roughness/slope values. Those choices are approximations.
"""
import numpy as np

from isaaclab.terrains import (
    HfPyramidSlopedTerrainCfg,
    MeshPyramidStairsTerrainCfg,
    MeshRandomGridTerrainCfg,
    TerrainGeneratorCfg,
)
from isaaclab.terrains.height_field import hf_terrains
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.terrains.trimesh import mesh_terrains
from isaaclab.utils import configclass


def variable_width_stairs(difficulty, cfg):
    """Paper Fig. 7: 8–20 cm rise, 50–28 cm tread over curriculum."""
    if not 0.0 <= difficulty <= 1.0:
        raise ValueError("difficulty must lie in [0, 1]")
    local = cfg.copy()
    local.step_width = 0.50 + difficulty * (0.28 - 0.50)
    return mesh_terrains.pyramid_stairs_terrain(difficulty, local)


@configclass
class CTBCStairsCfg(MeshPyramidStairsTerrainCfg):
    function = variable_width_stairs


@height_field_to_mesh
def rough_pyramid_slope(difficulty, cfg):
    """Pyramid slope with seeded height noise; exact paper roughness unknown."""
    raw = hf_terrains.pyramid_sloped_terrain.__wrapped__(difficulty, cfg).astype(np.int32)
    roughness_pixels = int(cfg.roughness_m / cfg.vertical_scale)
    rng = np.random.default_rng(cfg.noise_seed + int(round(difficulty * 1_000_000)))
    raw += rng.integers(-roughness_pixels, roughness_pixels + 1, size=raw.shape)
    return np.clip(raw, np.iinfo(np.int16).min, np.iinfo(np.int16).max).astype(np.int16)


@configclass
class CTBCRoughSlopeCfg(HfPyramidSlopedTerrainCfg):
    function = rough_pyramid_slope
    roughness_m: float = 0.02
    noise_seed: int = 42


def make_terrain_cfg():
    """Return a new independent configuration for a full 10x10 curriculum."""
    return TerrainGeneratorCfg(
        seed=42,
        size=(8.0, 8.0),  # assumption: 8 m applies to each tile
        border_width=2.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.10,
        vertical_scale=0.005,
        slope_threshold=0.75,
        curriculum=True,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        sub_terrains={
            "smooth_slope": HfPyramidSlopedTerrainCfg(
                proportion=0.1, slope_range=(0.0, 0.4), platform_width=1.5, border_width=0.25),
            "rough_slope": CTBCRoughSlopeCfg(
                proportion=0.1, slope_range=(0.0, 0.4), platform_width=1.5,
                border_width=0.25, roughness_m=0.02),
            "stairs": CTBCStairsCfg(
                proportion=0.6, step_height_range=(0.08, 0.20), step_width=0.50,
                platform_width=1.5, border_width=0.25, holes=False),
            "obstacles": MeshRandomGridTerrainCfg(
                proportion=0.2, grid_width=0.35, grid_height_range=(0.02, 0.20), platform_width=1.5),
        },
    )
