"""Shared configuration: the single sources of truth stay consistent."""
import display_config
from datasets import ALL_GAMES, BLITZ_ONLY, BULLET_ONLY, DATASET_CHOICES, RAPID_ONLY


def test_dataset_choices_are_the_menu_numbers_one_to_four():
    assert sorted(DATASET_CHOICES) == [1, 2, 3, 4]


def test_every_dataset_is_drawn_from_all_games():
    for files, _tc in DATASET_CHOICES.values():
        assert set(files) <= set(ALL_GAMES)


def test_speed_datasets_do_not_overlap_and_are_all_in_all_games():
    blitz, bullet, rapid = set(BLITZ_ONLY), set(BULLET_ONLY), set(RAPID_ONLY)
    assert not (blitz & bullet) and not (blitz & rapid) and not (bullet & rapid)
    assert blitz | bullet | rapid <= set(ALL_GAMES)


def test_default_time_controls_are_positive_ints():
    assert all(isinstance(tc, int) and tc > 0 for _files, tc in DATASET_CHOICES.values())


def test_no_duplicate_files_in_any_dataset():
    for files, _tc in DATASET_CHOICES.values():
        assert len(files) == len(set(files))


def test_padding_constants_are_positive_ints():
    paddings = [value for name, value in vars(display_config).items() if name.startswith("PADDING_")]
    assert paddings
    assert all(isinstance(value, int) and value > 0 for value in paddings)
