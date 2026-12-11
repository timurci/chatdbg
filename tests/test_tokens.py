from chat_debug.tokens import segment_ids, visualize_piece


def test_visualize_piece_maps_whitespace() -> None:
    assert visualize_piece("a b\nc\td\re") == "a␣b↵c⇥d␍e"


def test_visualize_piece_leaves_other_text_unchanged() -> None:
    assert visualize_piece("Hello, world!") == "Hello,␣world!"
    assert visualize_piece("") == ""
    assert visualize_piece("<s>") == "<s>"


def test_segment_ids_preserves_order_index_display_and_special() -> None:
    decode_map = {5: "hi", 0: "<s>", 7: " there"}
    pieces = segment_ids(
        [5, 0, 7],
        decode_one=lambda i: decode_map[i],
        is_special=lambda i: i == 0,
    )

    assert [p.index for p in pieces] == [0, 1, 2]
    assert [p.id for p in pieces] == [5, 0, 7]
    assert [p.text for p in pieces] == ["hi", "<s>", " there"]
    assert [p.display for p in pieces] == ["hi", "<s>", "␣there"]
    assert [p.is_special for p in pieces] == [False, True, False]


def test_segment_ids_empty() -> None:
    assert segment_ids([], decode_one=lambda i: "x", is_special=lambda i: False) == []
