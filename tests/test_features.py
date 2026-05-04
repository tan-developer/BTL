import numpy as np
import pytest
from src import features
from src.audio_io import preprocess

def test_feature_order_has_60_elements():
    assert len(features.FEATURE_ORDER) == 60

def test_feature_order_no_duplicates():
    assert len(set(features.FEATURE_ORDER)) == 60

def test_groups_partition_features():
    all_grouped = (
        features.TIMBRE_FEATURES
        | features.HARMONY_FEATURES
        | features.DYNAMICS_FEATURES
    )
    assert all_grouped == set(features.FEATURE_ORDER)
    assert features.TIMBRE_FEATURES.isdisjoint(features.HARMONY_FEATURES)
    assert features.TIMBRE_FEATURES.isdisjoint(features.DYNAMICS_FEATURES)
    assert features.HARMONY_FEATURES.isdisjoint(features.DYNAMICS_FEATURES)

def test_group_weights_sum_to_one():
    total = sum(features.GROUP_WEIGHTS.values())
    assert abs(total - 1.0) < 1e-6

def test_group_sizes():
    assert len(features.TIMBRE_FEATURES) == 36
    assert len(features.HARMONY_FEATURES) == 16
    assert len(features.DYNAMICS_FEATURES) == 8
