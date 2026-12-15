# Sinek Düeti: Küçük Ama Efsane

A cartoon fruit fly that listens to your song, picks its moves and answers with a courtship song. The choices come
from a leaky integrate-and-fire (LIF) simulation of the complete male fly connectome (MaleCNS v1.0). In the last act
a female brain connectome (FlyWire 783) hears the male's answer and accepts or rejects it.

**These are predictions of a connectome-based model, not measurements of a real fly.** The simulation selects the
moves; how the character looks is design.

## How it works

1. `audio.py`: sound -> antenna filter -> firing rates of the Johnston's organ neurons (JO-A, JO-B, JO-D).
2. `sim.py`: 166,700 neurons and 124 million synapses, LIF model of Shiu et al. 2024, 10 trials per condition, PyTorch.
3. `readout.py`, `character.py`: 50 ms windows -> listening / courtship / song-motor scores, moves, moods, bubbles.
4. `answer.py`: the answer song and a "beatbox" version.
5. `female.py`: the female brain hears the answer song (139 thousand neurons, brain only).
6. `app.py`, `web/`, `video.py`: static player (PixiJS), Gradio interface, 9:16 share video.

## Run it on Colab

1. Open `sinek_duet.ipynb` in Colab (File > Upload notebook) and choose a GPU runtime (the free T4 is enough).
2. Put the 12 images of `assets/raw/` into `MyDrive/sinek-duet/assets/raw/`.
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
| Which move, when | Model output + design thresholds |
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
