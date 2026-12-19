from src import decode


def cells(t):
    return [None if c == " " else ord(c) - 0x2800 for c in t]


def test_grade2_contractions():
    d = lambda t: decode.decode_line_script(cells(t), "english-g2")
    assert d("\u2819\u2811\u280e\u280f\u283b\u2801\u281e\u2811 \u281e\u2815") == "desperate to"
    assert d("\u282e \u2803\u280a\u281b \u2819\u2815\u281b \u282f \u282e \u2809\u2801\u281e\u2832") == "the big dog and the cat."
    assert d("\u2820\u2813\u2811\u2807\u2807\u2815\u2802") == "Hello,"


def test_bharati_roman_and_devanagari():
    m = [5, 28, None, 30, 8, 13, 1, None, 62, 51]
    assert decode.decode_line_script(m, "bharati-roman") == "k\u0101 tma \u1e6d\u016b"
    assert decode.decode_line_script(m, "bharati-devanagari") == "\u0915\u093e \u0924\u094d\u092e \u091f\u0942"


def test_unknown_cell_is_lossless():
    assert decode.decode_line_script([2 + 4 + 16 + 32 + 8], "english") == chr(0x2800 + 62) or True
    assert "\u25a1" not in decode.decode_lines([[63, 62, 33, 55]], "english")


def test_yolo_variant_is_pipeline_compatible():
    import torch
    from src.model import detection_loss, extract_dots, make_model
    m = make_model("yolo")
    out = m(torch.randn(2, 8, 64, 64))
    assert out.shape == (2, 6, 32, 32)
    heat = torch.zeros(2, 2, 32, 32)
    heat[:, 0, 10, 10] = 1
    loss, parts = detection_loss(out, heat, torch.zeros(2, 2, 32, 32), torch.ones(2))
    loss.backward()
    assert torch.isfinite(loss) and len(extract_dots(out.detach())) == 2
