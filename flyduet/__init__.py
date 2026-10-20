"""Sinek Duet: connectome-based fly song/dance model (MaleCNS v1.0; female jury: FlyWire 783)."""
__version__ = "0.6.0"


def score_song(path, jury="male", **kw):
    """Song file -> results/<song>-<key>/timeline.json + answer songs (see flyduet.song.score_song)."""
    from .song import score_song as _score
    return _score(path, jury=jury, **kw)
