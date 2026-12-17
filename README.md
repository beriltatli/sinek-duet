# Sinek Düeti: Küçük Ama Efsane

<p align="center"><img src="docs/img/hero.webp" width="100%" alt="Poster: the cartoon fruit fly flirts with the female fly"></p>

<p align="center">
<img src="https://img.shields.io/badge/python-3-3776AB?logo=python&logoColor=white" alt="Python 3">
<img src="https://img.shields.io/badge/simulation-PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="Simulation: PyTorch">
<img src="https://img.shields.io/badge/runs%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Runs on Google Colab">
<img src="https://img.shields.io/badge/player-PixiJS%207-E72264" alt="Player: PixiJS 7">
<img src="https://img.shields.io/badge/data-MaleCNS%20v1.0%20%2B%20FlyWire%20783-6f5bb5" alt="Data: MaleCNS v1.0 and FlyWire 783">
<img src="https://img.shields.io/badge/FlyWire%20data-non--commercial%20only-555" alt="FlyWire data: non-commercial use only">
</p>

A cartoon fruit fly listens to your song, dances and answers with a courtship song. A simulation of the complete
wiring diagram of a male fruit fly's nervous system (166,700 neurons, 124 million synapses) hears the music first, and its
neurons drive the show. At the end a female fly's brain (FlyWire 783) hears his answer and accepts or rejects it.

> **These are predictions of a connectome-based model, not measurements of a real fly.** How the character looks, and
> some display rules, are design. The app labels which is which.

<p align="center"><img src="docs/img/dance.webp" width="640" alt="The cartoon fruit fly dances to the demo song while the female listens"></p>

| 166,700 | 124 million | 139 thousand | 10 |
|:---:|:---:|:---:|:---:|
| neurons in the male nervous system | synapses between them | neurons in the female brain | simulation trials per song |

[Watch the brain listen](#watch-the-brain-listen) · [Which parts work?](#which-parts-of-the-brain-work) ·
[From sound to neuron](#from-sound-to-neuron) · [What the fly does](#what-the-fly-does) · [The app](#the-app) ·
[The character](#the-character) · [How it works](#how-it-works) · [Run it](#run-it-on-colab) ·
[Results](#results-including-the-negative-ones) · [Repository](#repository) · [Licences](#data-licences-citations)

## Watch the brain listen

<p align="center"><img src="docs/img/brain_live.webp" width="860" alt="Animation: four seconds of the demo song and the neuron groups that fire, without and with the female"></p>

Four seconds of the demo song at real speed, 50 ms per frame. On each beat the blue hearing neurons flash, and the Giant
Fiber (orange) with them. On the right the virtual female is present: the pink song circuit in the nerve cord and the
movement neurons stay active between the beats too.

## Which parts of the brain work?

![Brain and nerve cord maps for music alone, silence with the female, and both together](docs/img/brain.png)

Music alone activates the hearing neurons at the top of the brain and the Giant Fiber, the escape neuron. The song circuit in
the nerve cord and the turning and walking neurons fire when the virtual female is present, with or without music.

| Where | Neuron groups | Job | What drives them in the model |
|---|---|---|---|
| Antenna (not on the map) | JO-A, JO-B, JO-D | Turn sound into spikes | The song (this is the model's input) |
| Brain, hearing | AMMC-B1 and AMMC-B2/LN candidates, aPN1 | First hearing stations | Music |
| Brain to nerve cord, escape | Giant Fiber (DNp01) | Startle and jump | Loud beats |
| Brain to nerve cord, movement | DNa02, DNp09 | Turning, walking forward | The female |
| Brain, courtship | P1 / pC1 | Decision to court | The female, weakly (0.33 Hz) |
| Brain to nerve cord, song | pIP10, DNp13, pMP2 | Courtship and song commands | The female |
| Nerve cord, song circuit | TN1a, vPR9, dMS2, dPR1 | Rhythm of the song | The female |
| Nerve cord, wings | Wing motor neurons | Move the wings | The female |

![Mean firing rate of every recorded neuron group in three conditions](docs/img/rates.png)

The song does not reach the courtship circuit in this model: adding music barely changes the pink bars. See
[Results](#results-including-the-negative-ones).

## From sound to neuron

![Sound wave, firing rates of three antenna neuron groups, AMMC-B1 and the Giant Fiber over 3 seconds](docs/img/sound.png)

The antenna model splits the song into frequency bands and turns them into firing rates. Steady tones fade and beats stand
out, so the brain mostly hears the rhythm. The same pattern holds over the full 20 seconds:

![Listening score and Giant Fiber firing over 20 seconds of the demo song](docs/img/time.png)

The listening score rises with each beat. Loud beats also fire the Giant Fiber.

## What the fly does

![Moves chosen by the model in the four demos, with startle events](docs/img/moves.png)

Music alone only startles him. With the female present he turns almost all the time, even in silence. He sings once, for
0.2 seconds, when he hears a synthetic fly song.

## The app

![The website: stage, controls, meters, mood card and the live brain panel](docs/img/website.webp)

- **Meters:** Çapkınlık (flirt), Huysuzluk (grumpy), Müzik Hissi (music), Komiklik (funny) and Yaşam Enerjisi (energy).
- **Moves:** walk, turn, moonwalk, groom, fly, startle, sing and dance, drawn by a jointed cut-out rig. The current
  demo songs never trigger moonwalk, groom or fly.
- **Beat rule (design):** regular loud beats would startle the fly all the time. The player shows the first startle and lets
  him dance to the tempo while the beat goes on. The scores keep every event.
- **Brain panel:** always open. It shows the neuron groups that fire at each moment, with their jobs and rates.
- **Your own song:** add a file on the page, or drop it on the stage. It never leaves your device. The page shows a fast
  estimate: the antenna model runs in the browser, a linear fit to the demo simulations gives the hearing neurons and the
  Giant Fiber, and all other groups replay the recorded silence run. It can be wrong for songs unlike the demos; on a kind
  of sound it was not fitted to, the Giant Fiber estimate correlates 0.90 to 0.98 with the simulation, but AMMC-B1 only
  0.56 to 0.93 and aPN1 0.26 to 0.90. For the full simulation use Colab, then add its `timeline.json` together with the song.
- **Bilim modu (science mode):** a checkbox that opens the scores and the table of what is measured and what is design.

## The character

Six mood cards. The app picks the card from the meters (design) and keeps it for at least 2 seconds.

<table>
<tr>
<td width="33%"><img src="docs/img/mood/capkin.webp" alt="Mood card: Çapkın"></td>
<td width="33%"><img src="docs/img/mood/huysuz.webp" alt="Mood card: Huysuz"></td>
<td width="33%"><img src="docs/img/mood/komik.webp" alt="Mood card: Komik"></td>
</tr>
<tr valign="top">
<td><b>Çapkın</b> (flirty)<br>The flirt meter is highest; singing adds to it.</td>
<td><b>Huysuz</b> (grumpy)<br>The grumpy meter is highest: little music heard, or many startles.</td>
<td><b>Komik</b> (funny)<br>The funny meter is highest: many startle, moonwalk or groom events.</td>
</tr>
<tr>
<td><img src="docs/img/mood/muzikten-etkilenir.webp" alt="Mood card: Müzikten etkilenir"></td>
<td><img src="docs/img/mood/muzik-varsa-gelirim.webp" alt="Mood card: Müzik varsa gelirim"></td>
<td><img src="docs/img/mood/aska-doyamiyorum.webp" alt="Mood card: Aşka doyamıyorum"></td>
</tr>
<tr valign="top">
<td><b>Müzikten etkilenir</b> (moved by music)<br>The music meter is highest.</td>
<td><b>Müzik varsa gelirim</b> (I come if there is music)<br>No music is heard.</td>
<td><b>Aşka doyamıyorum</b> (can't get enough of love)<br>The female accepts. This has not happened yet: she rejects every song.</td>
</tr>
</table>

![The cut-out parts of the fly with their joints, and the assembled fly](docs/img/parts.webp)

The fly on stage is a paper-puppet rig: separate AI-made part images, joined and moved by `rig.js`.

## How it works

```mermaid
flowchart LR
  A[Your song] --> B[Antenna model<br/>JO neurons]
  B --> C[Male nervous system<br/>166,700 neurons]
  F[Virtual female<br/>smell and sight] --> C
  C --> D[Scores, moves,<br/>meters]
  C --> E[Answer song]
  D --> P[Animated player]
  E --> P
  E --> J[Female brain<br/>139 thousand neurons]
  J --> V[Accept or reject]
  V --> P
```

1. `audio.py`: sound -> antenna filter -> firing rates of the Johnston's organ neurons (JO-A, JO-B, JO-D).
2. `sim.py`: 166,700 neurons and 124 million synapses, LIF model of Shiu et al. 2024, 10 trials per condition, PyTorch.
3. `readout.py`, `character.py`: 50 ms windows -> listening / courtship / song-motor scores, moves, moods, bubbles.
4. `answer.py`: the answer song and a "beatbox" version.
5. `female.py`: the female brain hears the answer song (139 thousand neurons, brain only).
6. `rig.py`, `app.py`, `web/`, `video.py`: jointed fly, static player (PixiJS), Gradio interface, 9:16 share video
   (the video still uses the older sprite frames).

## Run it on Colab

1. Open `sinek_duet.ipynb` in Colab (File > Upload notebook) and choose a GPU runtime (the free T4 is enough).
2. Copy `assets/raw/`, including its `rig/` folder, into `MyDrive/sinek-duet/assets/raw/`.
3. Runtime > Run all, and approve the Google Drive dialog of cell 0.2. If mounting fails, the cell asks again.
4. Finished steps are skipped because their results are on Drive. A first run downloads about 1.2 GB of MaleCNS data,
   60 MB of FlyWire data and a 170 MB background-removal model.
5. Your own song: set `RUN_GRADIO = True` in cell 5.8 and run it (this opens a temporary public link), or call:

```python
from flyduet import song
tl = song.score_song("/content/drive/MyDrive/sinek-duet/songs/my_song.mp3", jury="both")  # "male" | "female" | "both"
```

6. Disconnect the runtime when you are done.

The player also runs without Colab: download `player.zip` from Drive, unzip it, then
`cd player && python3 -m http.server 8000` and open http://localhost:8000. It contains only self-made sounds.

## Build the website

```bash
python3 -m flyduet.website path/to/player site      # path/to/player = the unzipped player.zip
cd site && python3 -m http.server 8000              # open http://localhost:8000
```

`site/` is a static folder: it needs no server code and no GPU, so any web host can serve it. After new demo simulations,
refit the fast estimate with `python3 -m flyduet.estimate path/to/player`.

## What is measured, what is modelled, what is design

| Item | Status |
|---|---|
| Neurons, cell types, synapse counts | Measured (electron microscopy: MaleCNS v1.0, FlyWire 783) |
| Neurotransmitters | Predicted from the images by the dataset authors |
| Sound -> JO firing rates | Modelled (simple antenna filter; several parameters are assumptions) |
| Neuron activity, all scores | Modelled (LIF simulation) |
| Virtual female (smell and sight input to the male) | Modelled; constant input, calibrated so that pIP10 fires in silence |
| Music, flirt and energy bars | Model output (labelled "ölçülen" in the app, meaning read from the simulation) |
| Grumpy and funny bars | Events from the model, mapping is design |
| Which move, when | Model output + design thresholds; dancing to a regular beat is a display rule (design) |
| Answer song: rhythm and mode | Model output; the 35 ms literature interval is used when the model has no rhythm |
| Answer song: waveform | Synthetic (170 Hz pulses, 160 Hz sine) |
| Beatbox | Musicalized, not biology |
| Female verdict | Design rule on model output; only the song's share, no smell or sight |
| Character, moods, speech bubbles | Design |

## Results, including the negative ones

**What works**
- Silence gives 0 spikes without input. Putative sugar taste neurons drive the proboscis motor neuron MN9
  (66 Hz, 1.2 Hz with the second-order neurons silenced; base preset, dt 0.1 ms).
- Sound reaches the first hearing neurons in both sexes. The male AMMC-B1 candidates prefer an inter-pulse interval
  (IPI) of 45 ms (stable preset) or 35 ms (base preset).
- The listening score follows the sound, and loud onsets drive the Giant Fiber (startle).
- Female: silencing JO-B or AMMC-B1, or shuffling the wiring, abolishes the listening response.

**What does not work**
- Song does not get through to the courtship circuit. vpoEN stays silent and vPN1 nearly silent, so the expected
  35 ms preference of vPN1, vpoEN and pC1 is not reproduced. Deleting the AMMC-B2/LN candidates does not change that.
- The duet effect is weak and not reliable: pIP10 3.1 -> 3.5 Hz (t 1.7) in the stable preset, 0.2 at dt 0.1 ms. The
  base preset shows a larger rise (12.5 -> 17.1 Hz, t 2.4) but has self-sustained activity. Silencing vpoEN changes
  nothing; silencing AN08B074 weakens the rise in the base preset only.
- The male hardly sings: 1% of the windows for the synthetic fly song, none for the demo music, even with a relative
  threshold.
- With the virtual female on, the fly mostly turns (DNa02), in silence too. That move comes from the female input, not
  from the music. Grooming and flight neurons stay silent and moonwalk stays below threshold in the stable preset.
- The female rejects everything, including the reference fly song: her receptivity score (vpoEN, pC1a-e, vpoDN) is
  0.0 z, so the verdict cannot be calibrated and says nothing about song quality. Even 32 times stronger JO synapses
  bring vpoEN only to 0.4 Hz and vpoDN to 0 Hz. We did not tune the model to force a "yes".
- The female verdict uses the stable preset, which also nearly silences her known sugar -> MN9 path (79 Hz in base,
  0.5 Hz in stable), and only 87 of her 299 JO-B neurons have output synapses in the table. So "reject" may be a
  model limit. The jury was not run with the base preset.

Likely reasons: no gap junctions (hearing uses many), no spontaneous activity, uniform neuron parameters, missing
neuromodulation. None of these was tested here. Full numbers are in `docs/PROGRESS.md` on Drive.

The charts above come from the demo timelines (`stable` preset, 10 trials). `docs/figures.html` draws them, and
`docs/make_images.py` makes the brain animation and the character images.

## Changes to the Shiu model (`SimConfig` flags)

| Flag | Meaning | `stable` preset |
|---|---|---|
| `unknown_sign` | sign of neurons without a transmitter prediction | 0 |
| `monoamine_sign` | sign of dopamine, serotonin and octopamine neurons | 0 |
| `adapt_mv`, `tau_adapt` | spike-frequency adaptation | 1.5 mV, 200 ms |
| `conn_cap` | soft cap on synapses per connection | 120 |
| `same_type_gain` | gain between neurons of the same type | 0.1 |
| `fanin_cap`, `fanin_power` | scaling of neurons with very many inputs | 5000, 0.5 |
| `path_gains` | descending neurons -> nerve cord | x3 |
| `type_gains` | gain per presynaptic cell type (used only in the female JO gain test) | off |

`base` has only the two sign flags at 0; `shiu` sets both to +1 and is epileptic on MaleCNS. The ideas behind the
other flags come from the flyverse-core notes; no code was copied.

## Repository

```text
sinek_duet.ipynb      the notebook: runs every stage on Colab
flyduet/
  data.py, celltypes.py, graph.py    connectome download, cell types, connectivity
  audio.py, sim.py, readout.py       sound -> antenna -> simulation -> scores and moves
  song.py                            score_song(): one song from start to finish
  answer.py, female.py               answer song and the female brain
  character.py, rig.py, sprites.py   meters, moods, speech bubbles and the drawn fly
  app.py, video.py, web/             player, Gradio interface, share video
  estimate.py, website.py            fast estimate for the browser, website builder
  stage0.py ... stage6.py            experiments and checks, one file per stage
assets/raw/           character art and rig parts
docs/                 README images, the code that draws them, demo video script
```

## Data, licences, citations

- MaleCNS v1.0 (CC BY 4.0): Berg et al. 2026, Cell 189(18):5504-5526, https://doi.org/10.1016/j.cell.2026.08.015
- FlyWire 783 (**non-commercial use only**): Dorkenwald et al. 2024, Nature 634:124; Schlegel et al. 2024, Nature 634:139
- LIF model: Shiu et al. 2024, Nature; https://github.com/philshiu/Drosophila_brain_model (MIT)
- Song circuit: von Philipsborn et al. 2011; Lillvis et al. 2024, Current Biology
- Song hearing: Zhou et al. 2015, eLife
- Moonwalker neurons: Bidaye et al. 2014
- Female vaginal plate opening (vpoDN): Wang et al. 2021, Nature 589:577
- vpoEN -> P1: bioRxiv, https://doi.org/10.1101/2025.10.21.683766; companion paper, Current Biology 2026,
  https://doi.org/10.1016/j.cub.2026.08.013

The app ships no copyrighted songs. The demo video script is in `docs/demo_video.md`.
