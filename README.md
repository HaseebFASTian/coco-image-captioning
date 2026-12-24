# COCO · Comparing image captions

[Live demo](https://haseeb-deep-learning-lab.haseeb-tariq7669.workers.dev/#captions) · [Staging](https://haseeb-deep-learning-lab-staging.haseeb-tariq7669.workers.dev/#captions) · [All experiments](https://github.com/HaseebFASTian/deep-learning-lab)

Keep the training budget fixed, then change either the vision encoder or the recurrent decoder. Each variant processes 118,287 COCO train2017 images and 591,753 captions in one epoch.

| Encoder | Decoder | Training loss | Training perplexity |
|---|---|---:|---:|
| ResNet-50 | LSTM | 2.6983 | 14.85 |
| GoogLeNet | LSTM | 2.7391 | 15.47 |
| ResNet-50 | RNN | 2.7450 | 15.56 |

These are training statistics. The [twelve generated captions](reference/predictions.json) cover four shared test images. The [visual review](reference/visual_review.json) records mistakes, including an invented banana in a kitchen scene. Four examples cannot establish general caption quality.

[Image sources and licensing](reference/IMAGE_SOURCES.md) · [Original experiment dashboard](https://aaraiz-assignment-work-ece-466.pages.dev/#results)

## Run locally

Use Python 3.12 in a fresh virtual environment. Run from the directory containing this README.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The ten tests use controlled inputs to check encoders, decoding, gradient flow and checkpoint behavior. They require neither COCO nor a GPU.

## Full training

The data preparation step downloads and extracts a large archive from [COCO](https://cocodataset.org/). Allow space for both the compressed and extracted files. Use a GPU for the full run. Public runs build a vocabulary from the training annotations using a frequency threshold of six. The historical run used a precomputed mapping. Rebuilt token ordering and numeric results may differ.

```sh
python -m nltk.downloader punkt punkt_tab
python code/prepare_coco.py --output-dir data/coco --seed 466
python code/captioning.py --device cuda train --images-dir data/coco/images/train2017 --annotations data/coco/annotations/captions_train2017.json --variant baseline --output-dir runs/base --channels-last --num-workers 4
python code/captioning.py --device cuda train --images-dir data/coco/images/train2017 --annotations data/coco/annotations/captions_train2017.json --variant alternate_encoder --output-dir runs/googlenet --num-workers 4
python code/captioning.py --device cuda train --images-dir data/coco/images/train2017 --annotations data/coco/annotations/captions_train2017.json --variant simple_rnn --output-dir runs/rnn --channels-last --num-workers 4
python code/captioning.py --device cuda compare --checkpoints runs/base/caption_epoch_1.pt runs/googlenet/caption_epoch_1.pt runs/rnn/caption_epoch_1.pt --images-dir data/coco/images/test2017 --image-info data/coco/annotations/image_info_test2017.json --output-dir runs/compare
```

The reference contains epoch measurements and predictions. Training creates the full checkpoints. [Benjamin Dwumah’s reference implementation](https://github.com/Ben74x/Image-Captioning-on-MSCoco-Dataset/tree/7b6f0f85d03ae0226f3ccc9723fe1179141ece6c) informed the architecture. The original MIT notice is retained in [captioning.py](code/captioning.py).

## Project context

A public adaptation of an ECE 466 experiment. AI assistance was used for implementation, tests, documentation and the interactive view. Data and evaluation protocols are described above.
