# Plaintext visual evidence pilot

Can a frozen text model read a small set of image-derived attributes?
This local experiment uses dermoscopy images. It does not diagnose skin conditions,
measure physical dimensions or test encrypted inference.

## Run

Use a separate Python environment from OpenFHE. The tested setup was Python 3.14
and PyTorch on CPU. Run these commands from the repository root.

```sh
python -m pip install -r plaintext/requirements.txt
python -m plaintext.checks
hf download google/vit-base-patch16-224 --revision 3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3 --include "*.json" "model.safetensors"
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --include "*.json" "*.txt" "model.safetensors"
```

Place the four [ISIC 2016 Task 1](https://challenge.isic-archive.com/data/)
ZIP files for training data, training ground truth, test data and test ground
truth in `../isic16`. Keep the original filenames. All scripts load models
from the local cache and write artifacts outside the repository.

```sh
python -m plaintext.isic ../isic16
python -m plaintext.heads ../isic16
python -m plaintext.study ../isic16 --batch 8
python -m plaintext.calibrate ../isic16
python -m plaintext.generation ../isic16
python -m plaintext.demo ../isic16 --question "请用一句话概括图中区域的面积、明暗和位置。"
```

The demo reads a public example directly from the test image ZIP. Use
`--image PATH` for a local image. Inference needs only the image, cached
backbones, `heads.pt` and optionally `probes.pt`. Keep images, prompts,
features, weights and patient information out of version control.

## Interface

1. Frozen ViT-B/16 supplies a 4×4 grid from block 8 and a global token.
   A shared spatial layer predicts foreground occupancy per cell. Three
   binary heads use spatial and global features. Missing labels can be masked.
2. Each occupancy probability mixes Qwen's embeddings for 0 and 1. Each
   attribute probability mixes two Chinese answer embeddings. A fixed prompt
   carries 16 spatial vectors and 3 attribute vectors into Qwen2.5-0.5B-Instruct.
   Each vector conveys a single scalar. No reference mask enters the decoder.
3. We compare the direct heads, Qwen's two answer logits, and question-specific
   ridge classifiers on the last Qwen hidden state. The four classifiers
   learn from six training grids crossed with all eight binary attribute
   combinations. They only support the four fixed questions. Optional free
   generation uses the original decoder without the classifiers.

Labels come from the 224×224 resized image and its binary mask. Large means
at least 20% foreground. Bright means mean foreground RGB luma of at least
128 on a 0–255 scale. Right means the horizontal mask centroid lies on or
to the right of the midline. These thresholds define engineering tests.
See [Gutman et al.](https://arxiv.org/abs/1605.01397) for the source dataset.

## Optional Lingshu split

```sh
python -m plaintext.lingshu /path/to/Lingshu-7B /path/to/example.jpg --device cuda
```

For one unpadded image, compare next-token logits before and after separating
the native Qwen2.5-VL merger from the decoder. Then pool its dense visual
features to 4×4 and rebuild the image span and positional inputs. Only the
uncompressed split should reproduce the original logits. The merged grid
must have at least four rows and columns. This path uses the checkpoint's own
merger and does not reuse the ViT-B/16 classifiers. The offline test uses a
tiny random Qwen2.5-VL model. No Lingshu checkpoint was evaluated.

## Pilot observations

We fit the heads on 900 images. On the official 379-image test split the
heads classified area correctly on 340 images, luma on 321 and side on 301.
Mean absolute error of the 16 occupancy fractions was 0.0814. These are
image-level results. Patient-level independence was not verified.

We used three non-overlapping slices of a test permutation with seed 2026.
The initial 32-image screen found that the frozen decoder answered yes on
every joint question. On the next 64 images we compared the following
binary decisions. Each entry is the number correct out of 64.

| Question | Direct | Qwen two choices | Qwen state + probe | Probe with shifted images |
| --- | ---: | ---: | ---: | ---: |
| Large | 55 | 36 | 55 | 37 |
| Bright | 56 | 55 | 56 | 26 |
| Right | 49 | 50 | 48 | 36 |
| Large and bright | 54 | 18 | 54 | 40 |

The direct joint decision is a logical AND. The probe agreed with it on
all 64 images. The shifted control pairs each label with the previous
image's prediction, wrapping at the end. We found no gain over applying the
rule to the visual heads.

On a further 32 images the direct heads got all three attributes right on
19. Greedy Chinese descriptions exactly matched the requested sentence on
6. A post hoc parser accepting abbreviated answers recovered all three
correct values on 14. Generated values agreed with the visual heads on 19.
These exploratory results do not establish general medical reasoning or
the utility of dense visual tokens.
