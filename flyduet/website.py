"""Build the website: a static folder that runs on any web host, with no server code and no GPU.

    python3 -m flyduet.website PLAYER_DIR [OUT]     # OUT defaults to site/

Takes the data of a built player (songs, rig, brain map, cards) and the page from flyduet/web. Only self-made sounds
are copied. Answer songs that are pure silence and the old sprite atlas are left out, so the site stays small.
"""
import json
import shutil
import sys
import wave
from pathlib import Path

import numpy as np

WEB = Path(__file__).parent / "web"
SEARCH = ("Türkçe, etkileşimli bir sayfa: çizgi film meyve sineği şarkıyı dinler ve dans eder, yanında beyninde çalışan "
          "nöronlar canlı görünür. Demo şarkı seçilir ya da kendi şarkın eklenir. Koyu sahne, konnektom modeli, sinek düeti.")


def build(player, out="site"):
    player, out = Path(player), Path(out)
    if out.exists() and not (out / "estimator.json").exists():
        raise SystemExit(f"{out} exists and is not a website built by this script")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(WEB, out, ignore=shutil.ignore_patterns(".*"))
    for d in ("rig", "cards"):
        shutil.copytree(player / d, out / d, ignore=shutil.ignore_patterns(".*", "kart-ozellikler.jpg", "preview.png"))
    for f in ("brainmap.json", "brainmap.png"):
        shutil.copy2(player / f, out / f)
    index = json.loads((player / "songs/index.json").read_text())
    assert all(e["self_made"] for e in index), "only self-made sounds may go on the website"
    order = {"music_vf1": 0, "music_vf0": 1, "courtship_vf1": 2}
    index.sort(key=lambda e: order.get(e["id"], 9))
    for e in index:
        src, dst = player / "songs" / e["id"], out / "songs" / e["id"]
        dst.mkdir(parents=True)
        shutil.copy2(src / e["audio"], dst / e["audio"])
        tl = json.loads((src / "timeline.json").read_text())
        keep = {}
        for k, f in tl["answer"]["files"].items():
            with wave.open(str(src / f)) as w:
                if np.frombuffer(w.readframes(w.getnframes()), np.int16).any():
                    keep[k] = f
                    shutil.copy2(src / f, dst / f)
        tl["answer"]["files"] = keep
        (dst / "timeline.json").write_text(json.dumps(tl, ensure_ascii=False))
    (out / "songs/index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False))
    p = out / "index.html"
    p.write_text(p.read_text().replace("</title>", f'</title>\n<meta name="claude:search" content="{SEARCH}">', 1))
    (out / ".nojekyll").touch()
    print(f"{out}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.1f} MB")


if __name__ == "__main__":
    build(*sys.argv[1:3])
