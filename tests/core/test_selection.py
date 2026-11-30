from wildfire.core.selection import select_viz_indices


def test_select_viz_indices_deterministic_and_sorted():
    a = select_viz_indices(100, n=10, seed=42)
    b = select_viz_indices(100, n=10, seed=42)
    assert a == b
    assert len(a) == 10
    assert all(0 <= i < 100 for i in a)
    assert len(set(a)) == 10
    assert a == sorted(a)


def test_select_viz_indices_seed_changes_selection():
    assert select_viz_indices(100, n=10, seed=42) != select_viz_indices(
        100, n=10, seed=7
    )


def test_select_viz_indices_all_when_n_covers_population():
    assert select_viz_indices(5, n=10) == [0, 1, 2, 3, 4]
    assert select_viz_indices(5, n=5) == [0, 1, 2, 3, 4]
