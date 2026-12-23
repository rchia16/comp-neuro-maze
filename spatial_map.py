"""Small allocentric occupancy belief built from estimated egocentric rays.

The origin is the first pose; no world map or true pose enters this class.
A shared-map particle filter is an approximate Bayesian baseline, not a
full joint SLAM posterior. Three-ray scans can be insufficient to localise.
"""
import numpy as np

ANGLES = np.array([np.pi / 2, 0., -np.pi / 2])


def wrap(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi


def move_pose(pose, movement):
    """Metres and radians, previous body frame, vectorised over poses."""
    forward, left, turn = np.moveaxis(np.asarray(movement), -1, 0)
    theta = pose[..., 2]
    x = pose[..., 0] + forward * np.cos(theta) - left * np.sin(theta)
    y = pose[..., 1] + forward * np.sin(theta) + left * np.cos(theta)
    return np.stack([x, y, wrap(theta + turn)], axis=-1)


class SpatialMap:
    def __init__(self, resolution=.25, extent=24., particles=1, seed=0,
                 movement_sd=(.03, .03, .025), cap=8.):
        self.resolution = float(resolution)
        self.size = 2 * int(np.ceil(extent / resolution)) + 1
        self.center = self.size // 2
        self.logodds = np.zeros((self.size, self.size), dtype=np.float32)
        self.visits = np.zeros_like(self.logodds, dtype=np.int32)
        self.particles = np.zeros((particles, 3))
        self.pose = np.zeros(3)
        self.rng = np.random.default_rng(seed)
        self.movement_sd = np.asarray(movement_sd)
        self.cap = cap
        self.map_reads = 0
        self.map_writes = 0
        self.pose_updates = 0

    def cell(self, point):
        return (np.floor(np.asarray(point) / self.resolution + .5)
                .astype(int) + self.center)

    def point(self, cell):
        return (np.asarray(cell) - self.center) * self.resolution

    def valid(self, cell):
        return ((cell >= 0) & (cell < self.size)).all(axis=-1)

    def query(self, points):
        cell = self.cell(points)
        valid = self.valid(cell)
        values = np.zeros(valid.shape, dtype=float)
        known = np.zeros(valid.shape, dtype=bool)
        c = cell[valid]
        values[valid] = self.logodds[c[:, 0], c[:, 1]]
        known[valid] = self.visits[c[:, 0], c[:, 1]] > 0
        self.map_reads += 2 * len(c)
        return values, known

    def propagate(self, movement, ranges):
        if len(self.particles) == 1:
            self.particles = move_pose(self.particles, movement)
        else:
            noise = self.rng.normal(0, self.movement_sd,
                                    size=self.particles.shape)
            # No artificial drift for a stationary update.
            if np.allclose(movement, 0):
                noise[:] = 0
            self.particles = move_pose(self.particles, movement + noise)
        self.pose_updates += len(self.particles)
        if len(self.particles) > 1 and np.any(self.visits):
            # Likelihood uses map evidence BEFORE incorporating this scan.
            # Unseen cells are uninformative; endpoint/free samples penalise
            # inconsistency. This is a heuristic shared-map likelihood.
            theta = self.particles[:, 2, None] + ANGLES
            directions = np.stack([np.cos(theta), np.sin(theta)], -1)
            origin = self.particles[:, None, :2]
            hit = (ranges < self.cap - .1) & np.isfinite(ranges)
            distances = np.nan_to_num(ranges, nan=0.)
            endpoint = distances + self.resolution / 2
            points = origin + directions * endpoint[None, :, None]
            odds, known = self.query(points)
            weights = (np.tanh(odds) * known * hit).sum(-1)
            middle = origin + directions * (distances / 2)[None, :, None]
            free, known = self.query(middle)
            weights -= (np.tanh(free) * known * np.isfinite(ranges)).sum(-1)
            weights = np.exp(2 * (weights - weights.max()))
            weights /= weights.sum()
            cumulative = np.cumsum(weights)
            samples = (self.rng.random() + np.arange(len(weights)))
            samples /= len(weights)
            indices = np.searchsorted(cumulative, samples)
            indices = indices.clip(0, len(weights) - 1)
            self.particles = self.particles[indices]
        self.pose[:2] = self.particles[:, :2].mean(0)
        theta = self.particles[:, 2]
        self.pose[2] = np.arctan2(np.sin(theta).mean(), np.cos(theta).mean())
        return self.pose.copy()

    def update(self, ranges, confidence=1.):
        """Integrate a scan at the estimated pose; capped rays have no hit."""
        for angle, distance in zip(ANGLES + self.pose[2], ranges):
            if not np.isfinite(distance):
                continue
            d = float(np.clip(distance, 0, self.cap))
            unit = np.array([np.cos(angle), np.sin(angle)])
            sample = np.arange(0., max(0., d - .1 * self.resolution),
                               self.resolution / 2)
            cells = self.cell(self.pose[:2] + sample[:, None] * unit)
            cells = np.unique(cells[self.valid(cells)], axis=0)
            for cell in cells:
                self.add(cell, -.7 * confidence)
            if d < self.cap - .1:
                endpoint = self.pose[:2] + (d + self.resolution / 2) * unit
                cell = self.cell(endpoint)
                if self.valid(cell):
                    self.add(cell, 1.2 * confidence)

    def add(self, cell, delta):
        x, y = cell
        self.logodds[x, y] = np.clip(self.logodds[x, y] + delta, -5, 5)
        self.visits[x, y] += 1
        self.map_reads += 2
        self.map_writes += 2

    def predict_scan(self):
        """Predict remembered ranges only where a known wall is supported.

        Unknown cells stop a prediction; report coverage separately to
        prevent a sparse map appearing perfectly accurate.
        """
        result = np.full(3, np.nan)
        distance = np.arange(self.resolution / 2, self.cap,
                             self.resolution / 2)
        for i, theta in enumerate(ANGLES + self.pose[2]):
            unit = np.array([np.cos(theta), np.sin(theta)])
            points = self.pose[:2] + distance[:, None] * unit
            odds, known = self.query(points)
            for j in range(len(distance)):
                if not known[j]:
                    break
                if odds[j] > .5:
                    result[i] = distance[j]
                    break
        return result
