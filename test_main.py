from main import parse_source, build_parser

def test_webcam_source_is_integer():
    assert parse_source("0") == 0
    assert parse_source("1") == 1

def test_video_path_remains_string():
    assert parse_source("videos/sample.mp4") == "videos/sample.mp4"

def test_parser_defaults():
    args = build_parser().parse_args([])
    assert args.source == "0"
    assert args.tracker == "bytetrack.yaml"
    assert args.confidence == 0.35
    assert args.save is False
