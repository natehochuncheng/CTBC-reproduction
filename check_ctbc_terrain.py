"""Generate and inspect the proposed paper-shaped mixed terrain, without training."""
import json
import os
import sys
import time
import traceback

import h5py  # noqa: F401
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "extra_args": [
    "--/app/vulkan=false",
    "--/persistent/isaac/asset_root/cloud=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1",
]})
try:
    import numpy as np
    from isaaclab.terrains import TerrainGenerator
    from ctbc_paper_terrain import make_terrain_cfg

    cfg = make_terrain_cfg()
    start = time.perf_counter()
    terrain = TerrainGenerator(cfg=cfg, device="cpu")
    origins = terrain.terrain_origins
    vertices = terrain.terrain_mesh.vertices
    if origins.shape != (10, 10, 3) or not np.isfinite(origins).all() or not np.isfinite(vertices).all():
        raise RuntimeError("Invalid terrain origins or mesh vertices")
    print("CTBC_TERRAIN_OK", json.dumps({
        "rows": cfg.num_rows, "columns": cfg.num_cols, "tile_size_m": cfg.size,
        "type_proportions": {name: sub.proportion for name, sub in cfg.sub_terrains.items()},
        "vertices": len(vertices), "faces": len(terrain.terrain_mesh.faces),
        "generation_seconds": round(time.perf_counter() - start, 3),
        "bounds_m": terrain.terrain_mesh.bounds.tolist(),
        "note": "Isaac Lab approximation; 8 m per tile, geometry and roughness assumptions are unverified.",
    }), flush=True)
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    app.close(wait_for_replicator=False, skip_cleanup=True)
