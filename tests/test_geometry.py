import numpy as np
from geometry import BASE, make_maze, replay, raycast
from observations import encode, inverse
from auditory_encoding import rates, inverse_rate


def test_abstract_inverse_and_saturation():
    d = np.linspace(0, 8, 300).reshape(-1, 3)
    for mapping in ('mixed_log', 'mixed_linear'):
        assert np.allclose(inverse(encode(d, mapping=mapping), mapping=mapping), d, atol=1e-9)
        assert np.isfinite(inverse([-100, 100, 0], mapping=mapping)).all()
    assert not np.allclose(encode(d, mapping='mixed_log'), encode(d, mapping='mixed_linear'))


def test_optional_auditory_adapter():
    d = np.linspace(0, 8, 100)
    assert np.allclose(inverse_rate(rates(d)), d, atol=1e-9)
    assert np.isfinite(inverse_rate([-10, 2, 100])).all()


def test_geometry_and_splits():
    rng = np.random.default_rng(1)
    for shape in BASE:
        for v in range(12):
            maze = make_maze(shape, v, rng)
            assert maze.polygon.is_valid
            assert (maze.split == 'test_family') == (shape in 'MW')
            for _, xy, heading in replay(maze, 1., .2):
                d, c = raycast(maze, xy, heading)
                assert np.all((d > 0) & (d <= 8))
                assert np.all(d[c] >= 8-1e-9)


def test_aligned_centerline_width():
    maze = make_maze('L', 0, np.random.default_rng(8))
    a, b = np.array(maze.line.coords)[:2]
    xy = (a+b)/2
    heading = np.arctan2(*(b-a)[::-1])
    d, _ = raycast(maze, xy, heading)
    assert np.isclose(d[0], maze.width/2) and np.isclose(d[2], maze.width/2)
