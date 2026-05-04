from src.filename_parser import parse

def test_parse_cello_simple():
    result = parse("cello_A5_05_mezzo-piano_arco-normal.wav")
    assert result == {
        "instrument": "cello",
        "pitch": "A5",
        "duration_label": "05",
        "dynamics": "mezzo-piano",
        "technique": "arco-normal",
    }

def test_parse_phrase():
    result = parse("cello_A4_phrase_mezzo-forte_arco-legato.wav")
    assert result["duration_label"] == "phrase"
    assert result["technique"] == "arco-legato"

def test_parse_double_bass():
    """Double Bass có space trong tên thư mục, nhưng filename dùng underscore."""
    result = parse("Double Bass_E2_05_forte_arco-normal.wav")
    assert result["instrument"] == "Double Bass"

def test_parse_guitar():
    result = parse("Guitar_C4_very-long_forte_normal.wav")
    assert result["instrument"] == "Guitar"
    assert result["pitch"] == "C4"

def test_parse_with_path():
    result = parse("/path/to/violin/violin_G3_1_pianissimo_arco-normal.wav")
    assert result["instrument"] == "violin"
    assert result["pitch"] == "G3"
