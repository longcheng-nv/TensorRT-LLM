"""Per-architecture default schedule tables of the CuTe energy kernels (CPU-only checks of the tables)."""
import pytest

E = pytest.importorskip('pycartcaas.core3d.energy_cute')


def test_six_cell_skin_tile_respects_explicit_override(monkeypatch):
    monkeypatch.setenv('PCC_CUTE_SKIN_TILES', '1')
    monkeypatch.delenv(E.TILES_ENV, raising=False)
    for d in range(3):
        assert E._tile(d, 6, owned_length=6) == (8, 32)
        assert E._tile(d, 128, owned_length=128) == E.TILES[d]
    monkeypatch.setenv(E.TILES_ENV, 'x=16x16')
    assert E._tile(0, 6, owned_length=6) == (16, 16)
    assert E._tile(1, 6, owned_length=6) == E.TILES[1]


def test_architecture_tables_are_valid_and_lean_compatible():
    for table in (E.SCHEDULE, E.SCHEDULE_SM100):
        assert set(table) == {'edge', 'interior'}
        for entries in table.values():
            assert len(entries) == 3
            for letters in entries:
                assert not set(letters) - set(E.LETTERS), letters
                assert not ('D' in letters and 'E' in letters)
                assert 'U' in letters and 'A' in letters          # the lean split prepare relies on it
    for kind in ('edge', 'interior'):                              # Blackwell: V on x only
        assert E.SCHEDULE_SM100[kind][0] == E.SCHEDULE[kind][0] + 'V'
        assert E.SCHEDULE_SM100[kind][1:] == E.SCHEDULE[kind][1:]


def test_env_override_starts_from_the_architecture_table(monkeypatch):
    monkeypatch.setattr(E, '_BASE', [E.SCHEDULE_SM100])
    monkeypatch.delenv(E.SCHEDULE_ENV, raising=False)
    assert E._schedule_table() is E.SCHEDULE_SM100
    monkeypatch.setenv(E.SCHEDULE_ENV, 'interior=BS,BS,BS')
    table = E._schedule_table()
    assert table['edge'] == E.SCHEDULE_SM100['edge'] and table['interior'] == ('BS', 'BS', 'BS')


def test_v_letter_maps_to_four_blocks_per_sm(monkeypatch):
    monkeypatch.setattr(E, '_BASE', [E.SCHEDULE])
    monkeypatch.setenv(E.SCHEDULE_ENV, 'edge=V,KV,K;interior=V,KV,K')

    class Config:            # no PML: every slab is 'interior'
        pass
    monkeypatch.setattr(E, '_meets_z_layer', lambda config, z_off, zo: False)
    assert E._schedule(Config(), 0, 0, 4)[2] == 4
    assert E._schedule(Config(), 1, 0, 4)[2] == 4                 # V overrides K
    assert E._schedule(Config(), 2, 0, 4)[2] == 3


def test_tile_override_parsing(monkeypatch):
    monkeypatch.delenv(E.TILES_ENV, raising=False)
    assert [E._tile(d) for d in range(3)] == [E.TILES[d] for d in range(3)]
    monkeypatch.setenv(E.TILES_ENV, 'y=64x8, z=64X8')
    assert (E._tile(0), E._tile(1), E._tile(2)) == (E.TILES[0], (64, 8), (64, 8))
    for bad in ('y=63x8', 'y=64x5', 'w=64x8', 'y=64', 'y=7x7', 'x=0x512'):
        monkeypatch.setenv(E.TILES_ENV, bad)
        with pytest.raises(ValueError):
            E._tile(1)


def test_auto_z_tile_follows_the_slab_thickness(monkeypatch):
    monkeypatch.setenv(E.TILES_ENV, 'z=auto')
    assert E._tile(2, 88) == (32, 16)          # the CROR root slab
    assert E._tile(2, 120) == (64, 8)
    assert E._tile(2, 125) == (64, 8)
    assert E._tile(1, 88) == E.TILES[1]        # auto only for z
    assert E._tile(2) == E.TILES[2]            # without the plane count: the default


def test_x_letter_is_the_last_schedule_flag(monkeypatch):
    class Config:                      # no PML: every slab is 'interior'
        pass
    monkeypatch.setattr(E, '_meets_z_layer', lambda config, z_off, zo: False)
    monkeypatch.setattr(E, '_BASE', [E.SCHEDULE])
    monkeypatch.setenv(E.SCHEDULE_ENV, 'edge=BS,BS,BS;interior=BSX,BS,X')
    assert 'X' in E.LETTERS
    flags = [E._schedule(Config(), d, 0, 4) for d in range(3)]
    assert [f[-1] for f in flags] == [True, False, True]
    assert flags[0][:-1] == E._schedule(Config(), 1, 0, 4)[:-1]   # X changes nothing else


def test_x_constants_and_power_of_two_test():
    import math
    tiny, huge = E.EXTRA_VALUES[E.C_TINY - E.C_EXTRA], E.EXTRA_VALUES[E.C_HUGE - E.C_EXTRA]
    assert tiny == 2.0 ** -900 and huge == 2.0 ** 900
    assert E.EXTRA_VALUES[E.C_ZERO2 - E.C_EXTRA] == 0.0 and E.EXTRA_VALUES[E.C_THREE - E.C_EXTRA] == 3.0
    for value in (2.0 ** -7, 0.125, 1.0, 2.0 ** 40, 2.0 ** -500, 2.0 ** 500):
        assert E._power_of_two(value)
    for value in (0.0, -0.125, 0.0078125 * 1.0000001, 0.288, 3.0, math.inf, math.nan, 5e-324,
                  2.0 ** -1022, 2.0 ** -501, 2.0 ** 501):
        assert not E._power_of_two(value)
    assert E.OPTIONS.get('xfb') == 1                               # the exact fallback is the default
