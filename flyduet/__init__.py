"""Sinek Duet: connectome-based fly song/dance model (MaleCNS v1.0)."""
__version__ = "0.5.0"


def score_song(path, jury="male", **kw):
    """Song file -> results/<song>-<key>/timeline.json + answer songs (see flyduet.song.score_song)."""
    from .song import score_song as _score
    return _score(path, jury=jury, **kw)
