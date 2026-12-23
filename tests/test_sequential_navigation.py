"""Simulator/scorer separation and non-oracle spatial map invariants."""
import numpy as np

from navigation import World, MapAgent, episode, shortest_path
from spatial_map import SpatialMap, move_pose


def test_motion_and_memory():
    pose = move_pose(np.array([0., 0., np.pi / 2]), [1., 0., 0.])
    assert np.allclose(pose[:2], [0., 1.])
    spatial = SpatialMap(resolution=.5)
    assert np.isnan(spatial.predict_scan()).all()
    spatial.update([1., 2., 1.])
    assert spatial.visits.sum() > 0
    assert spatial.map_writes > 0
    assert np.isfinite(spatial.predict_scan()).any()


def test_navigation_oracle_goal_relocation_and_agent_interface():
    world = World(1, 'validation', noise=0., motion_noise=0.)
    frame = episode(None, world, max_steps=200, oracle=True)
    assert frame.reached.sum() == 2
    assert frame.collision.sum() == 0
    for _, part in frame.groupby('goal'):
        assert part.iloc[-1].path_length_m == part.iloc[-1].optimal_m
    world = World(2, 'validation', noise=0., motion_noise=0.)
    x, goal = world.observe()
    agent = MapAgent(None, seed=0)
    action, cost = agent.act(x, goal)
    assert action in (0, 1, 2)
    assert cost['planner_nodes'] > 0
    assert not hasattr(agent, 'world')


def test_particle_filter_finite():
    belief = SpatialMap(resolution=.5, particles=8, seed=1)
    belief.update(np.array([1., 3., 1.]))
    pose = belief.propagate([.5, 0., 0.], np.array([1., 2.5, 1.]))
    assert np.isfinite(pose).all()
    assert belief.pose_updates == 8
