def test_import_package():
    import hybrid_voice_kit

    assert hybrid_voice_kit.__version__


def test_import_numpy():
    import numpy

    assert numpy.__version__
