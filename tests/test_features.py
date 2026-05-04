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


@pytest.fixture
def violin_audio(sample_violin):
    return preprocess(str(sample_violin))

def test_extract_returns_60_keys(violin_audio):
    result = features.extract(violin_audio)
    assert len(result) == 60
    assert set(result.keys()) == set(features.FEATURE_ORDER)

def test_extract_all_finite(violin_audio):
    result = features.extract(violin_audio)
    for name, value in result.items():
        assert np.isfinite(value), f"{name} = {value} không finite"

def test_extract_rms_positive(violin_audio):
    result = features.extract(violin_audio)
    assert result["rms_mean"] > 0

def test_extract_centroid_in_audio_range(violin_audio):
    result = features.extract(violin_audio)
    # Centroid phải trong khoảng 0..Nyquist
    assert 0 < result["spectral_centroid_mean"] < 11025

def test_extract_zcr_in_unit_range(violin_audio):
    result = features.extract(violin_audio)
    assert 0 <= result["zcr_mean"] <= 1

def test_extract_consistent_across_calls(violin_audio):
    """Cùng input → cùng output."""
    r1 = features.extract(violin_audio)
    r2 = features.extract(violin_audio)
    for name in features.FEATURE_ORDER:
        assert r1[name] == r2[name]
