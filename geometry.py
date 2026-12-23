"""Metric 2-D replay geometry. Heading in radians, counter-clockwise from +x.
Rays are left (+90), forward (0), right (-90). True map is analysis-only.
"""
from dataclasses import dataclass, replace
import numpy as np
from shapely.geometry import LineString, Point, Polygon

# M/W are paired by vertical reflection; they share a structural family.
BASE = {
    'L': [(0,0),(0,6),(6,6)],
    'S': [(0,0),(0,6),(6,6),(6,12)],
    'U': [(0,0),(0,6),(6,6),(6,0)],
    'M': [(0,0),(0,8),(4,4),(8,8),(8,0)],
    'W': [(0,8),(0,0),(4,4),(8,0),(8,8)],
}
FAMILY = {'L':'single_turn','S':'opposite_turns','U':'same_turns','M':'zigzag','W':'zigzag'}

@dataclass(frozen=True)
class WidthFeature:
    """One symmetric width change on a straight segment, in metres."""

    condition: str
    segment: int
    center_m: float
    width_m: float
    length_m: float
    ramp_m: float

    @property
    def start_m(self) -> float:
        return self.center_m - self.length_m / 2

    @property
    def end_m(self) -> float:
        return self.center_m + self.length_m / 2

    def width_at(self, station_m: float, base_width_m: float) -> float:
        if not self.start_m <= station_m <= self.end_m:
            return base_width_m
        if self.ramp_m == 0:
            return self.width_m
        fraction = min(1., (station_m - self.start_m) / self.ramp_m,
                       (self.end_m - station_m) / self.ramp_m)
        return base_width_m + fraction * (self.width_m - base_width_m)


@dataclass(frozen=True)
class Maze:
    shape: str
    parent: str
    family: str
    width: float
    split: str
    line: LineString
    polygon: object
    feature: WidthFeature | None = None

    @property
    def condition(self) -> str:
        return 'uniform' if self.feature is None else self.feature.condition

    @property
    def maze_id(self) -> str:
        return f'{self.parent}_{self.condition}'

    def profile_width(self, segment: int, station_m: float) -> float:
        """Nominal width profile; not actual lateral span at a corner."""
        if self.feature is None or segment != self.feature.segment:
            return self.width
        return self.feature.width_at(station_m, self.width)


def make_maze(shape, variant, rng, n_variants=12, heldout='zigzag',
              *, width_m=None):
    p = np.asarray(BASE[shape], dtype=float)
    # Stretch, rotate, translate whole independent parent geometries.
    p *= rng.uniform(.9, 1.2, size=2)
    theta = rng.uniform(-np.pi, np.pi)
    rot = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    p = p @ rot.T + rng.uniform(-2,2,size=2)
    # Draw even when overriding width so parent poses keep the old RNG sequence.
    sampled_width = float(rng.uniform(1.2, 2.6))
    w = sampled_width if width_m is None else float(width_m)
    if not np.isfinite(w) or w <= 0:
        raise ValueError('Corridor width must be positive')
    line = LineString(p)
    poly = line.buffer(w/2, cap_style=2, join_style=2)
    if not line.is_simple or not poly.is_valid or poly.geom_type != 'Polygon' or poly.interiors:
        raise ValueError('Invalid maze geometry')
    family=FAMILY[shape]
    split = 'test_family' if family == heldout else ('test_parent' if variant >= n_variants-2 else 'validation' if variant >= n_variants-4 else 'train')
    return Maze(shape,f'{shape}_{variant:03d}',family,w,split,line,poly)


def with_width_feature(maze: Maze, feature: WidthFeature) -> Maze:
    """Modify the straight corridor locally; retain original bends and caps.

    Narrowing removes two wall-side strips. Widening adds a local polygon.
    A zero-ramp feature is an abrupt doorway. All changes are symmetric about
    the centerline, which remains identical to the parent maze.
    """
    if maze.feature is not None:
        raise ValueError('Width features must be applied to a uniform parent')
    if feature.condition not in ('narrowing', 'widening', 'doorway'):
        raise ValueError('Unknown width feature')
    values = (feature.center_m, feature.width_m, feature.length_m,
              feature.ramp_m)
    if (not np.isfinite(values).all() or feature.width_m <= 0
            or feature.length_m <= 0
            or not 0 <= feature.ramp_m < feature.length_m / 2):
        raise ValueError('Invalid width profile')
    if feature.condition == 'doorway' and feature.ramp_m != 0:
        raise ValueError('Doorway must have abrupt edges')
    if feature.condition != 'doorway' and feature.ramp_m <= 0:
        raise ValueError('Tapered profiles require a positive ramp')
    if ((feature.condition == 'widening') != (feature.width_m > maze.width)
            or feature.width_m == maze.width):
        raise ValueError('Width change does not match its condition')

    vertices = np.asarray(maze.line.coords)
    if not 0 <= feature.segment < len(vertices) - 1:
        raise ValueError('Invalid feature segment')
    a, b = vertices[feature.segment:feature.segment + 2]
    length = np.linalg.norm(b - a)
    unit = (b - a) / length
    normal = np.array([-unit[1], unit[0]])
    start, end = feature.start_m, feature.end_m
    if not 0 < start < end < length:
        raise ValueError('Feature must lie within a straight segment')

    # At ramps, half width changes linearly; a doorway is a rectangle.
    if feature.ramp_m:
        stations = [start, start + feature.ramp_m,
                    end - feature.ramp_m, end]
        widths = [maze.width, feature.width_m,
                  feature.width_m, maze.width]
    else:
        stations = [start, end]
        widths = [feature.width_m, feature.width_m]
    centers = a + np.outer(stations, unit)
    half = np.outer(np.asarray(widths) / 2, normal)
    left, right = centers + half, centers - half
    if feature.condition == 'widening':
        expansion = Polygon(np.vstack((left, right[::-1])))
        poly = maze.polygon.union(expansion)
    else:
        poly = maze.polygon
        # Extend the cutter beyond the old wall to avoid numerical slivers.
        for side, inner in ((1, left), (-1, right)):
            outer = centers[[0, -1]] + side * (maze.width / 2 + .25) * normal
            cutter = Polygon(np.vstack((inner, outer[::-1])))
            poly = poly.difference(cutter)
    if (not poly.is_valid or poly.geom_type != 'Polygon' or poly.interiors
            or not poly.buffer(1e-8).covers(maze.line)):
        raise ValueError('Width feature produced an invalid corridor')

    # A tapered profile has two half-area ramps; its effective length is
    # total length minus one ramp. Check that no other geometry was changed.
    expected_area = ((feature.width_m - maze.width) *
                     (feature.length_m - feature.ramp_m))
    if not np.isclose(poly.area - maze.polygon.area, expected_area,
                      atol=1e-7, rtol=1e-7):
        raise ValueError('Width feature changes unintended corridor area')

    modified = replace(maze, polygon=poly, feature=feature)
    # Check the cross-section at the feature and its ramps. This catches
    # unexpected overlap with another segment or a mitered corner.
    stations_to_check = [feature.center_m]
    if feature.ramp_m:
        stations_to_check += [start + feature.ramp_m / 2,
                              end - feature.ramp_m / 2]
    heading = np.arctan2(unit[1], unit[0])
    for station in stations_to_check:
        ranges, _ = raycast(modified, a + station * unit, heading)
        expected = modified.profile_width(feature.segment, station) / 2
        if not np.allclose(ranges[[0, 2]], expected, atol=1e-7):
            raise ValueError('Feature overlaps a bend or another corridor')
    return modified


def raycast(maze, xy, heading, angles=(90,0,-90), cap=8.):
    origin=Point(xy)
    if not maze.polygon.contains(origin):
        raise ValueError('Pose outside corridor')
    ranges=[]; censored=[]
    for angle in angles:
        th=heading+np.deg2rad(angle)
        end=np.asarray(xy)+cap*np.array([np.cos(th),np.sin(th)])
        hit=LineString([xy,end]).intersection(maze.polygon.boundary)
        # Minimum distance covers MultiPoint, points and overlapping boundary geometries.
        d=cap if hit.is_empty else min(cap,origin.distance(hit))
        ranges.append(d); censored.append(hit.is_empty or d>=cap-1e-9)
    return np.array(ranges), np.array(censored,dtype=bool)


def replay(maze, step=.35, offset_frac=0., *, reference_width_m=None):
    """Teacher replay along segments, offset toward left (+ fraction of width).
    Samples near joints are skipped when an offset point leaves the polygon.
    An optional reference width fixes the physical offset across profiles.
    This is a perception probe, not a physically simulated action policy.
    """
    width = (maze.width if reference_width_m is None
             else reference_width_m)
    vertices=np.asarray(maze.line.coords)
    for seg, (a,b) in enumerate(zip(vertices[:-1],vertices[1:])):
        vec=b-a; length=np.linalg.norm(vec); unit=vec/length
        normal=np.array([-unit[1],unit[0]])
        heading=np.arctan2(unit[1],unit[0])
        # Sample segment interior; avoid starts/ends exactly on caps.
        for s in np.arange(step/2,length,step):
            xy=a+s*unit+offset_frac*width*normal
            if maze.polygon.contains(Point(xy)):
                yield seg,xy,heading
