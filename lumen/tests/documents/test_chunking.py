import pytest

from lumen.documents.chunking import Section, fold, windows


def test_windows_target_overlap_and_line_breaks():
    text = '文' * 409 + '\n' + '字' * 500
    assert list(windows(text)) == [(0, 410), (370, 910)]
    assert list(windows('')) == []


@pytest.mark.parametrize('ending', ['\n', '\r', '\r\n'])
def test_windows_keep_line_endings_intact(ending):
    text = f'abc{ending}def{ending}ghijkl'
    assert [text[a:b] for a, b in windows(text, target=2, overlap=0, cap=3)] == text.splitlines(keepends=True)


def test_long_words_split_at_hard_cap():
    text = 'x' * 5000
    ranges = list(windows(text))
    assert ranges == [(0, 1800), (1680, 3480), (3360, 5000)]
    assert list(windows('abc def ghi', target=2, overlap=0, cap=2)) == [(0, 4), (4, 8), (8, 11)]


@pytest.mark.parametrize(('target', 'overlap', 'cap'), [(1, 1, 2), (2, -1, 3), (3, 0, 2)])
def test_invalid_window_limits(target, overlap, cap):
    with pytest.raises(ValueError):
        list(windows('test', target=target, overlap=overlap, cap=cap))


def test_section_breadcrumbs_and_normalization_do_not_change_offsets():
    section = Section('slide:6', 'Oﬃce\r\nstraße\nCAFÉ', ('Deck', 'People'))
    assert fold(section.text) == 'office\r\nstrasse\ncafe'
    assert [b.start for b in section.blocks] == [0, 6, 13]
    for block in section.blocks:
        assert section.text[block.start:block.end] == block.text
