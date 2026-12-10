"""Procedural terrain (legged_gym style): a grid of num_rows difficulty levels x num_cols terrain types."""
import numpy as np
from isaacgym import terrain_utils


class Terrain:
    def __init__(self, cfg, num_robots: int) -> None:
        self.cfg = cfg
        self.num_robots = num_robots
        self.type = cfg.mesh_type
        if self.type in ["none", "plane"]:
            return
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        self.proportions = [np.sum(cfg.terrain_proportions[:i + 1]) for i in range(len(cfg.terrain_proportions))]
        self.cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols
        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))
        self.terrain_type_ids = np.zeros((cfg.num_rows, cfg.num_cols), dtype=np.int64)

        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)
        self.border = int(cfg.border_size / self.cfg.horizontal_scale)
        self.tot_cols = int(cfg.num_cols * self.width_per_env_pixels) + 2 * self.border
        self.tot_rows = int(cfg.num_rows * self.length_per_env_pixels) + 2 * self.border
        self.height_field_raw = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)

        if cfg.curriculum:
            self.curriculum()
        else:
            self.randomized_terrain()
        self.heightsamples = self.height_field_raw
        if self.type == "trimesh":
            self.vertices, self.triangles = terrain_utils.convert_heightfield_to_trimesh(
                self.height_field_raw, self.cfg.horizontal_scale, self.cfg.vertical_scale, self.cfg.slope_treshold)

    def randomized_terrain(self):
        for k in range(self.cfg.num_sub_terrains):
            i, j = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))
            choice = np.random.uniform(0, 1)
            difficulty = np.random.choice([0.5, 0.75, 0.9])
            terrain, tid = self.make_terrain(choice, difficulty)
            self.add_terrain_to_map(terrain, i, j, tid)

    def curriculum(self):
        for j in range(self.cfg.num_cols):
            for i in range(self.cfg.num_rows):
                difficulty = i / max(self.cfg.num_rows - 1, 1)
                choice = j / self.cfg.num_cols + 0.001
                terrain, tid = self.make_terrain(choice, difficulty)
                self.add_terrain_to_map(terrain, i, j, tid)

    def make_terrain(self, choice, difficulty):
        # SubTerrain allocates (width, length); the map is indexed [x (length), y (width)] -> pass them swapped so that
        # non-square cells work (identical to legged_gym for square cells)
        terrain = terrain_utils.SubTerrain("terrain", width=self.length_per_env_pixels, length=self.width_per_env_pixels,
                                           vertical_scale=self.cfg.vertical_scale, horizontal_scale=self.cfg.horizontal_scale)
        slope = difficulty * self.cfg.max_slope
        step_height = 0.05 + (self.cfg.max_step_height - 0.05) * difficulty
        obstacle_height = 0.05 + (self.cfg.max_obstacle_height - 0.05) * difficulty
        step_width = 0.31
        if choice < self.proportions[0]:          # smooth slope (half of them inverted)
            if choice < self.proportions[0] / 2:
                slope *= -1
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.0)
            tid = 0
        elif choice < self.proportions[1]:        # rough slope
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.0)
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.05, max_height=0.05, step=0.005, downsampled_scale=0.2)
            tid = 1
        elif choice < self.proportions[2]:        # stairs: the centre platform is the lowest -> the robot climbs up
            terrain_utils.pyramid_stairs_terrain(terrain, step_width=step_width, step_height=-step_height, platform_size=3.0)
            tid = 2
        elif choice < self.proportions[3]:        # stairs: the centre platform is the highest -> the robot climbs down
            terrain_utils.pyramid_stairs_terrain(terrain, step_width=step_width, step_height=step_height, platform_size=3.0)
            tid = 3
        elif choice < self.proportions[4]:        # discrete obstacles (boxes)
            terrain_utils.discrete_obstacles_terrain(terrain, obstacle_height, 1.0, 2.0, 20, platform_size=3.0)
            tid = 4
        elif len(self.proportions) > 5 and choice < self.proportions[5]:   # continuous rough ground
            amp = 0.02 + (getattr(self.cfg, "max_rough_height", 0.06) - 0.02) * difficulty
            terrain_utils.random_uniform_terrain(terrain, min_height=-amp, max_height=amp, step=0.005, downsampled_scale=0.25)
            tid = 5
        elif len(self.proportions) > 6 and choice < self.proportions[6]:   # evaluation corridor: flat -> stairs up -> flat
            self.corridor_terrain(terrain, step_height)
            tid = 6
        else:                                     # flat
            tid = 7
        return terrain, tid

    def corridor_terrain(self, terrain, step_height: float, num_steps: int = 4, step_width: float = 0.31):
        """Flat approach, ``num_steps`` steps up, flat plateau (the robot starts at the cell centre heading +x)."""
        hs = self.cfg.horizontal_scale
        x0 = int((self.env_length / 2 + 2.5) / hs)                 # stairs start 2.5 m ahead of the centre
        w = int(round(step_width / hs - 0.05))
        h = 0.0
        for k in range(num_steps):
            h += step_height / self.cfg.vertical_scale
            a = x0 + k * w
            terrain.height_field_raw[a:, :] = int(h)
        return terrain

    def add_terrain_to_map(self, terrain, row, col, tid):
        i, j = row, col
        start_x = self.border + i * self.length_per_env_pixels
        end_x = self.border + (i + 1) * self.length_per_env_pixels
        start_y = self.border + j * self.width_per_env_pixels
        end_y = self.border + (j + 1) * self.width_per_env_pixels
        self.height_field_raw[start_x:end_x, start_y:end_y] = terrain.height_field_raw

        env_origin_x = (i + 0.5) * self.env_length
        env_origin_y = (j + 0.5) * self.env_width
        x1 = int((self.env_length / 2.0 - 1) / terrain.horizontal_scale)
        x2 = int((self.env_length / 2.0 + 1) / terrain.horizontal_scale)
        y1 = int((self.env_width / 2.0 - 1) / terrain.horizontal_scale)
        y2 = int((self.env_width / 2.0 + 1) / terrain.horizontal_scale)
        env_origin_z = np.max(terrain.height_field_raw[x1:x2, y1:y2]) * terrain.vertical_scale
        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]
        self.terrain_type_ids[i, j] = tid
