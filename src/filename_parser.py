"""Parse Philharmonia-style audio filename.

Format: <instrument>_<pitch>_<duration>_<dynamics>_<technique>.wav
Note: 'Double Bass' chứa space → cần xử lý tách 5 phần từ phải sang trái.
"""
import os


def parse(filename: str) -> dict:
    """Parse filename hoặc path. Trả về dict với 5 keys."""
    basename = os.path.basename(filename)
    name = os.path.splitext(basename)[0]

    parts = name.rsplit("_", 4)
    if len(parts) != 5:
        raise ValueError(f"Filename không đúng format Philharmonia: {basename}")

    instrument, pitch, duration_label, dynamics, technique = parts
    return {
        "instrument": instrument,
        "pitch": pitch,
        "duration_label": duration_label,
        "dynamics": dynamics,
        "technique": technique,
    }
