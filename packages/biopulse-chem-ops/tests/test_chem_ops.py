from __future__ import annotations

import io

import pytest
from biopulse_chem_ops.chem import analyze_smiles, murcko_scaffold, to_molblock
from biopulse_chem_ops.image import ImageError, PreprocessConfig, crop_normalized, decode_image, preprocess
from biopulse_chem_ops.pool import ChemPool
from PIL import Image


def png(size=(200, 100), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, 128).save(buf, format="PNG")
    return buf.getvalue()


def test_decode_and_preprocess_is_deterministic():
    img = decode_image(png(mode="L"))
    assert img.image.mode == "RGB" and img.width == 200
    cfg = PreprocessConfig(size=(64, 64))
    a, b = preprocess(img.image, cfg), preprocess(img.image, cfg)
    assert a.shape == (3, 64, 64) and a.dtype.name == "float16" and (a == b).all()
    assert cfg.sha256() == PreprocessConfig.from_yaml(cfg.to_yaml()).sha256()
    assert crop_normalized(img.image, [0.0, 0.0, 0.5, 0.5], margin=0).size == (100, 50)


@pytest.mark.parametrize("data,code", [(b"garbage", "invalid_image"), (None, "image_too_small")])
def test_image_errors(data, code):
    with pytest.raises(ImageError) as e:
        decode_image(data if data is not None else png((8, 8)))
    assert e.value.code == code


def test_chem():
    r = analyze_smiles("OCC")
    assert r.valid and r.canonical == "CCO" and r.inchikey == "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
    assert analyze_smiles("C1CC").valid is False
    assert murcko_scaffold("c1ccccc1CCO") == "c1ccccc1"
    assert "V2000" in to_molblock("CCO")


def test_isolated_pool():
    pool = ChemPool(workers=1, timeout_s=5.0)
    try:
        assert pool.analyze("CCO").inchikey == "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
    finally:
        pool.close()
