# Depth RGB Trails

A third-party filter plugin for [OBS Studio](https://obsproject.com) on Apple silicon Macs. It trails whatever is near the camera with three delayed copies of itself, in red, blue and green. Stand still and the copies sit hidden behind you. Move and they follow: red first, then blue, then green, each a little later than the one before. The background stays as it is, or blurred.

The filter stacks five layers, from the top:

1. the foreground, as it is now
2. the foreground one delay ago, in red
3. the foreground two delays ago, in blue
4. the foreground three delays ago, in green
5. the background, optionally blurred

The three colors can be changed, and each copy can be drawn as a neon outline instead of a filled shape, or as both. An outline can also fly off: it leaves the person, grows and fades. The looks are a list in the filter, and a program can switch between them.

What counts as foreground is decided by distance: everything nearer than a cutoff. The distance comes from Apple's [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2), a model that estimates the depth of every pixel from an ordinary camera picture, run on the Mac with Core ML.

This is an independent project: it is not part of OBS or made by the OBS Project, and it is not an Apple project. The repository is a copy of Apple's Depth Pro 2 code with the plugin added in [`plugin/`](plugin). The Python package stays because it exports the models the plugin runs. It started from [Depth Background Removal](https://github.com/ktamas77/depth-background-removal), which uses the same model to make the background transparent.

## Requirements

- A Mac with Apple silicon, on macOS 15 or later
- OBS Studio 33 or later

## Install

1. Download `depth-rgb-trails-macos-arm64.zip` from the [latest release](https://github.com/ktamas77/depth-rgb-trails/releases/latest) and unzip it.
2. Move `depth-rgb-trails.plugin` into `~/Library/Application Support/obs-studio/plugins/`, creating the folder if it is missing.
3. The plugin is not notarized, and macOS marks downloads as quarantined, so it may refuse to let OBS load it. Clear the mark:

   ```bash
   xattr -dr com.apple.quarantine ~/Library/Application\ Support/obs-studio/plugins/depth-rgb-trails.plugin
   ```

4. Restart OBS.

## Get a model

The plugin ships without a model. Apple publishes exported ones on [Hugging Face](https://huggingface.co/apple/DepthPro2-coreml); with [uv](https://docs.astral.sh/uv/), this downloads the smallest, S (51 MB), into `~/Models`:

```bash
uvx --from huggingface_hub hf download apple/DepthPro2-coreml --include "depthpro2-s_w4.mlpackage/*" --local-dir ~/Models
```

The package holds five input sizes, from 640x360 to 1280x720, which the filter chooses between. To export a model at another size, or with another temporal window, see [demo/README.md](demo/README.md).

## Use

In OBS, right-click a source, choose **Filters**, and under Effect Filters add **Depth RGB Trails**. Its settings:

| Setting | Default | |
|---|---|---|
| Model | | The `.mlpackage`. If the file dialog opens the package as a folder, choose the `Manifest.json` inside it. |
| Model input size | the model's default | Start with 640x360. A larger size gives a finer edge and costs speed. |
| Foreground ends at | 1 m | The cutoff distance, in approximate meters. Move it until you are foreground and the room is not. |
| Delay between layers | 150 ms | How far each colored copy is behind the one before, from 20 to 500 ms. |
| Layer opacity | 0.6 | How solid each colored copy is. 0 hides the copies and leaves the blur. |
| Color of the first, second, third layer | red, blue, green | |
| Look | As set below | A ready-made choice for the four settings under it: filled trails, neon outlines, thin neon outlines, wide neon outlines, filled trails and outlines, thin outlines that fly off. Choosing one writes Outlines, Outline width, Light around an outline and how much the outlines grow. Each of them can be changed afterwards. |
| Outlines | 0 | 0 draws each copy filled, 1 draws only its outline, as light; between the two, both. |
| Outline width | 1.5 | Half the width of the line, in pixels of the model's input. At 640x360, 1.5 is a line some 9 pixels wide in a 1920-wide picture, and 0.45 one of some 3. |
| Light around an outline | 0.4 | A soft glow around the line, three times as wide. 0 leaves the bare line. |
| Outline what stands still too | 1 | At 1 everything nearer than the cutoff has an outline, which splits into its three colors when it moves. At 0 only what moves has one. |
| Layers for people only | off | On, a desk, a laptop or a wall that is nearer than the cutoff gets no trail and no outline: only the people among the foreground do. Apple's Vision says where they are, beside the depth model (about 18 ms a frame on an M1 Max). Of several patches it takes for people, the largest one counts. The foreground stays sharp, and the blur is as before. |
| Outlines fly off: how much they grow | 0 | Above 0, the outline of one moment leaves the person, grows about the middle of the layers' part of the picture and fades, each of its three colors at its own pace. 0 is off. Below 0 it shrinks instead, and is then mostly hidden behind the person. |
| A flying outline lasts | 1.2 s | |
| One flies off every | 0.5 s | While the layers show. At 0 one flies off only when a program says so. Three are in the air at the most. |
| Layers from the left, to the right, from the top, to the bottom edge at | 0, 1, 0, 1 | The part of the picture that gets copies and outlines, as fractions of its width and height. Put it around the person, and furniture that stands at the cutoff stays out of the layers. The blur is not limited by it. |
| Background blur | 0 | 0 is off; up to 4. The foreground is never blurred, nor a thin margin around it. |
| Never blurred: from the left, to the right, from the top, to the bottom edge at | 0, 0, 0, 0 | A part of the picture that stays as the camera shows it, with no blur and no layer on it: an instrument on the desk, for one. With the right edge at 0 there is no such part. |

A change of look, or of the outlines' share, width or glow, is drawn over about half a second, and an outline that is already flying keeps the growth and the width it left with. So a look can be switched while the layers show: the old one hands over to the new one.

Each filled copy shows the foreground in shades of its color, never darker than a third, so that dark clothes still leave a trail. An outline is drawn where the foreground ends against something clearly farther away; a floor or a wall that runs through the cutoff gets none.

### Setting it from a program

Opacity and the three colors can follow music or anything else: a program sets them over [obs-websocket](https://github.com/obsproject/obs-websocket) with `SetSourceFilterSettings` (`opacity`, and `color1`, `color2`, `color3` as OBS keeps a color, `0xAABBGGRR`). The model is not loaded again for such a change, and the opacity eases to a new value in about a tenth of a second, so ten values a second look continuous.

The other settings go the same way. `look` takes a look by its name: `filled`, `outlines`, `thin`, `wide`, `both`, `fly`. A call that changes the look should not carry `outline`, `width`, `glow` or `zoom` as well: the look writes them, and its values win. `pulse` is any whole number, and each time it changes one outline flies off, if they grow at all: a note, a beat, a key. `keep_left`, `keep_top`, `keep_right` and `keep_bottom` move the part that is never blurred.

## Preview without OBS

To see the look on the Mac's own camera, with the model from "Get a model" in `models/` of this repository and Xcode or its command line tools installed:

```bash
./demo/trails.sh
```

A window opens with the camera on the left and the trails on the right, drawn with the same layers and defaults as the plugin. The keys change the settings and the terminal prints each new value: `[` and `]` the cutoff, `-` and `=` the delay, `o` and `p` the opacity, `b` the blur, `q` to quit. A cutoff found here is the cutoff to set in OBS.

The preview is Apple's Mac demo with a `--trails` option; `./demo/trails.sh --help` lists the rest. It runs the model on every frame it shows, so its trails are in step with its picture, while in OBS the picture runs ahead of the mask.

## Speed

The picture always keeps the source's size and OBS's frame rate. The model runs beside it and the foreground mask follows as fast as the model allows. After its first 110 frames the plugin writes the model's time per frame to OBS's log (Help > Log Files > View Current Log), in a line that starts with `[depth-rgb-trails]`.

Measured in OBS 33.0.3 on a MacBook Pro with an M1 Max, on a 1920x1080 canvas at 30 frames per second:

| Model | Input size | Model time per frame | OBS |
|---|---|---|---|
| S, window 4 | 640x360 | 32 to 42 ms over three runs | 30 fps, 2.0 ms per rendered frame |

So on that Mac the mask follows at 24 to 30 frames per second, depending on what else the machine is doing. [demo/README.md](demo/README.md) has Apple's timings of every model and size on an M4 Max.

## Limits

- The cutoff is in approximate meters. An OBS source carries no focal length, so the plugin assumes a lens about 71 degrees wide.
- The foreground is one distance. A surface that sits right at the cutoff flickers in and out of it, and each flicker leaves colored copies or outlines behind for three delays. Move the cutoff away from that surface, or keep the surface out of the layers with the four edge settings.
- Everything nearer than the cutoff is foreground, not only a person: a laptop or a desk in front has copies and outlines too, unless the four edge settings leave it out.
- The mask is a frame or two behind the picture, which can show at the edge during fast motion.
- The colored copies are kept at the model's input size, so they are softer than the picture. The 96 frames kept take about 90 MB of video memory at 640x360.
- The blur is taken from the whole picture, so the foreground's colors bleed a little into the background next to it.
- The source is stretched to the model's 16:9 input. For a source of another shape, export a model of that shape.
- A source with transparency of its own is not handled specially.
- Tested on one machine: an M1 Max with OBS 33.0.3 and its OpenGL renderer. HDR sources and OBS's Metal renderer are untested, and there is no build for Intel Macs.

## Build from source

With Xcode's command line tools and OBS installed in `/Applications`:

```bash
make -C plugin install
```

This fetches the headers of the OBS version named in [`plugin/Makefile`](plugin/Makefile), builds the plugin against the `libobs` inside `OBS.app`, and copies it into OBS's plugin folder. Restart OBS to load it.

## Releases

GitHub Actions builds the plugin on every push and pull request to `main`; the zip is in the run's artifacts. Pushing a tag `v*` also publishes that zip as a release.

## The rest of the repository

`src/depth_pro_2` and `demo/export` are Apple's code, unchanged: the Depth Pro 2 Python package, its `depth-pro-2 predict` command for photos and videos, and the Core ML exporter. `demo/apple` is Apple's Mac demo app with two options added, `--cutoff` and `--trails`. The [upstream README](https://github.com/apple-aiml-research/ml-depth-pro-2#readme) documents all three.

## Citation

The model is from this paper:

```bibtex
@article{DepthPro2:2026:arxiv,
  title      = {Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth},
  author     = {Peiyun Hu and Marko Mihajlovic and Lyndon Duong and Lahav Lipson and Wei Dong and Ama\"{e}l Delaunoy and Stephan R. Richter and Vladlen Koltun},
  journal    = {arXiv preprint arXiv:2611.26603},
  year       = {2026},
  url        = {https://arxiv.org/abs/2611.26603},
}
```

## License

- The plugin, everything in [`plugin/`](plugin), is under the GNU General Public License, version 2 or later ([plugin/LICENSE](plugin/LICENSE)), as OBS is.
- Apple's code is under [LICENSE](LICENSE), with the third-party code it builds on listed in [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS).
- The model weights are under [LICENSE_MODEL](LICENSE_MODEL), which permits use "exclusively for Research Purposes", defined as "non-commercial scientific research and academic development activities". The plugin includes no weights; whether your use of the model fits that license is yours to check.
