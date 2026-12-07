import tempfile
from pathlib import Path
from PIL import Image
from desktop_pro.zanpath_ocr_whisper_pro import parse_subtitles, format_subtitles, shift_subtitles, merge_bilingual_cues, enhance_image_for_ocr

def test_ocr_whisper_studio():
    root = Path(__file__).parent
    html = (root / 'index.html').read_text(encoding='utf-8')
    assert 'mergeBilingual' in html and 'renderOcr' in html
    srt = '1\n00:00:01,000 --> 00:00:03,500\nHello world\n\n2\n00:00:04,000 --> 00:00:06,000\nSecond line\n'
    cues = parse_subtitles(srt)
    assert len(cues) == 2 and cues[0].start_ms == 1000
    shifted = shift_subtitles(cues, 1500)
    assert shifted[0].start_ms == 2500
    vtt = format_subtitles(shifted, 'vtt')
    assert vtt.startswith('WEBVTT') and '00:00:02.500' in vtt
    bi = merge_bilingual_cues(cues, parse_subtitles('1\n00:00:01,000 --> 00:00:03,500\nHola mundo\n'))
    assert 'Hola mundo' in bi[0].text
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        raw = t / 'scan.png'; out = t / 'clean.png'
        Image.new('RGB', (400, 200), (190, 210, 220)).save(raw)
        enhance_image_for_ocr(raw, out)
        assert out.exists() and out.stat().st_size > 100
    print('TEST_OK')

if __name__ == '__main__':
    test_ocr_whisper_studio()
