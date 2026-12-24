"""Synthetic implementation tests. These are not COCO training results."""
import json
import hashlib
import math
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import captioning as cap


class CaptioningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_streaming_sha256_matches_known_values_and_multiple_chunks(self):
        samples = [
            (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            (b"0123456789abcdef" * 65536 + b"final short chunk", None),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.bin"
            for payload, expected in samples:
                with self.subTest(length=len(payload)):
                    path.write_bytes(payload)
                    expected = expected or hashlib.sha256(payload).hexdigest()
                    with patch.object(cap.hashlib, "file_digest", create=True,
                                      side_effect=AssertionError("Not available on Python 3.10")):
                        self.assertEqual(cap.sha256_file(path), expected)

    def test_length_buckets_cover_every_caption_without_replacement(self):
        lengths = [3] * 9 + [4] * 7 + [5] * 3
        sampler = cap.LengthBucketBatchSampler(lengths, batch_size=4, seed=466)
        batches = list(sampler)
        flattened = [index for batch in batches for index in batch]
        self.assertEqual(sorted(flattened), list(range(len(lengths))))
        self.assertEqual(len(batches), len(sampler))
        self.assertEqual(batches, list(sampler))
        for batch in batches:
            self.assertLessEqual(len(batch), 4)
            self.assertEqual(len(set(lengths[index] for index in batch)), 1)
        sampler.set_epoch(1)
        self.assertNotEqual(batches, list(sampler))

    def test_vocabulary_and_truncated_decode_keep_last_real_word(self):
        vocabulary = cap.Vocabulary.build([["a", "cat"], ["a", "dog"]], threshold=2)
        self.assertEqual(vocabulary.words, ["<start>", "<end>", "<unk>", "a"])
        self.assertEqual(vocabulary.encode(["a", "cat"]), [0, 3, 2, 1])
        self.assertEqual(vocabulary.decode([0, 3, 2]), "A <unk>")
        self.assertEqual(vocabulary.decode([0, 3, 1, 2]), "A")

    def test_both_decoders_preserve_teacher_forcing_alignment_and_gradients(self):
        for cell in ("lstm", "rnn"):
            decoder = cap.DecoderRNN(5, 7, 9, cell)
            features = torch.randn(2, 5, requires_grad=True)
            captions = torch.tensor([[0, 3, 4, 1], [0, 5, 6, 1]])
            captured = []
            hook = decoder.recurrent.register_forward_pre_hook(
                lambda module, inputs: captured.append(inputs[0].detach().clone()))
            outputs = decoder(features, captions)
            hook.remove()
            self.assertEqual(tuple(outputs.shape), (2, 4, 9))
            torch.testing.assert_close(captured[0][:, 0], features.detach())
            torch.testing.assert_close(captured[0][:, 1:],
                                       decoder.word_embeddings(captions[:, :-1]).detach())
            nn.CrossEntropyLoss()(outputs.reshape(-1, 9), captions.reshape(-1)).backward()
            self.assertTrue(torch.isfinite(features.grad).all())
            self.assertIsNotNone(decoder.word_embeddings.weight.grad)

    def test_greedy_sampling_stops_at_end_or_limit_for_both_cells(self):
        for cell in ("lstm", "rnn"):
            decoder = cap.DecoderRNN(5, 7, 9, cell)
            with torch.no_grad():
                decoder.linear.weight.zero_()
                decoder.linear.bias.zero_()
                decoder.linear.bias[1] = 10
            self.assertEqual(decoder.sample(torch.zeros(1, 5), end_id=1), [1])
            with torch.no_grad():
                decoder.linear.bias[1] = 0
                decoder.linear.bias[4] = 10
            self.assertEqual(decoder.sample(torch.zeros(1, 5), end_id=1, max_length=3),
                             [4, 4, 4])
            with self.assertRaises(ValueError):
                decoder.sample(torch.zeros(2, 5), end_id=1)

    def test_actual_encoders_shapes_frozen_parameters_and_training_modes(self):
        for backbone in ("resnet50", "googlenet"):
            encoder = cap.EncoderCNN(backbone, embed_size=7, pretrained=False,
                                     freeze_backbone_stats=True)
            encoder.train()
            self.assertFalse(encoder.backbone.training)
            self.assertTrue(encoder.embed.training)
            self.assertTrue(all(not p.requires_grad for p in encoder.backbone.parameters()))
            output = encoder(torch.randn(2, 3, 64, 64))
            self.assertEqual(tuple(output.shape), (2, 7))
            output.sum().backward()
            self.assertIsNotNone(encoder.embed.weight.grad)
            self.assertTrue(all(p.grad is None for p in encoder.backbone.parameters()))
            encoder.freeze_backbone_stats = False
            encoder.train()
            self.assertTrue(encoder.backbone.training)
            encoder.eval()
            self.assertFalse(encoder.backbone.training)
            if backbone == "googlenet":
                self.assertTrue(encoder.backbone.transform_input)
                self.assertFalse(encoder.backbone.aux_logits)
                self.assertIsNone(encoder.backbone.aux1)
                self.assertIsNone(encoder.backbone.aux2)

    def test_channels_last_matches_forward_greedy_and_checkpoint_for_both_cells(self):
        """Real CNN computation with synthetic tensors; no pretrained download."""
        vocabulary = cap.Vocabulary(["<start>", "<end>", "<unk>", "a", "cat", "sits"])
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            image_path = directory / "image.jpg"
            Image.new("RGB", (224, 224), (80, 120, 160)).save(image_path)
            for cell in ("lstm", "rnn"):
                with self.subTest(cell=cell):
                    cap.set_seed(466)
                    configs = [cap.Config(cell=cell, embed_size=5, hidden_size=7,
                                          channels_last=flag) for flag in (False, True)]
                    models = [cap.CaptionModel(config, len(vocabulary), pretrained=False)
                              for config in configs]
                    models[1].load_state_dict(models[0].state_dict())
                    images = torch.randn(4, 3, 224, 224)
                    captions = torch.tensor([[0, 3, 4, 1]] * 4)
                    outputs, predictions = [], []
                    for config, model in zip(configs, models):
                        model.train()
                        self.assertTrue(model.encoder.backbone.training)
                        before = model.encoder.backbone.bn1.running_mean.clone()
                        observed_layouts = []
                        hook = model.encoder.backbone.register_forward_pre_hook(
                            lambda module, inputs: observed_layouts.append(
                                inputs[0].is_contiguous(memory_format=torch.channels_last)))
                        logits = model(images, captions)
                        outputs.append(logits.detach())
                        loss = nn.functional.cross_entropy(logits.reshape(-1, len(vocabulary)),
                                                           captions.reshape(-1))
                        loss.backward()
                        self.assertTrue(torch.isfinite(loss))
                        self.assertIsNotNone(model.encoder.embed.weight.grad)
                        self.assertTrue(all(parameter.grad is None
                                            for parameter in model.encoder.backbone.parameters()))
                        self.assertFalse(torch.equal(before, model.encoder.backbone.bn1.running_mean))
                        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in model.parameters()))
                        self.assertEqual(model.encoder.backbone.conv1.weight.is_contiguous(
                            memory_format=torch.channels_last), config.channels_last)
                        prediction = cap.get_prediction(model, image_path, vocabulary,
                                                        torch.device("cpu"), max_length=4)
                        predictions.append(prediction)
                        self.assertEqual(observed_layouts, [config.channels_last] * 2)
                        hook.remove()
                        saved_config = asdict(config)
                        if not config.channels_last:
                            # Existing checkpoints predate this optional field.
                            del saved_config["channels_last"]
                        checkpoint = directory / f"{cell}_{config.channels_last}.pt"
                        torch.save({"config": saved_config, "vocabulary": vocabulary.words,
                                    "model_state": model.state_dict(), "epoch": 1,
                                    "training_captions": 4, "annotations_sha256": "synthetic",
                                    "metrics": {"caption_count": 4, "batch_count": 1}}, checkpoint)
                        loaded, loaded_vocabulary, loaded_config = cap.load_checkpoint(
                            checkpoint, torch.device("cpu"))
                        self.assertEqual(loaded_config.channels_last, config.channels_last)
                        self.assertEqual(loaded.encoder.backbone.conv1.weight.is_contiguous(
                            memory_format=torch.channels_last), config.channels_last)
                        self.assertFalse(loaded.encoder.backbone.training)
                        self.assertEqual(cap.get_prediction(loaded, image_path, loaded_vocabulary,
                                                            torch.device("cpu"), max_length=4), prediction)
                        del loaded
                    torch.testing.assert_close(outputs[0], outputs[1], atol=1e-4, rtol=1e-4)
                    self.assertEqual(predictions[0], predictions[1])

    def test_dataset_and_full_epoch_metrics_use_all_tokens(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            Image.new("RGB", (256, 256), "white").save(directory / "image.jpg")
            annotations = {"images": [{"id": 10, "file_name": "image.jpg"}],
                           "annotations": [
                               {"id": 100, "image_id": 10, "caption": "cat"},
                               {"id": 101, "image_id": 10, "caption": "a cat"},
                               {"id": 102, "image_id": 10, "caption": "cat"}]}
            path = directory / "captions.json"
            path.write_text(json.dumps(annotations), encoding="utf-8")
            with patch.object(cap, "tokenize", lambda text: text.lower().split()):
                dataset = cap.CocoCaptions(directory, path, threshold=1)
                supplied_vocabulary = cap.Vocabulary(["<start>", "<end>", "<unk>", "a", "cat"])
                supplied_dataset = cap.CocoCaptions(directory, path, threshold=999,
                                                     vocabulary=supplied_vocabulary)
            self.assertIs(supplied_dataset.vocabulary, supplied_vocabulary)
            self.assertEqual(supplied_dataset.captions[0].tolist(), [0, 4, 1])
            sampler = cap.LengthBucketBatchSampler(dataset.lengths, batch_size=2)
            loader = DataLoader(dataset, batch_sampler=sampler)

            class TinyModel(nn.Module):
                def __init__(self, vocabulary_size):
                    super().__init__()
                    self.logits = nn.Parameter(torch.zeros(vocabulary_size))

                def forward(self, images, captions):
                    offsets = torch.zeros_like(self.logits)
                    offsets[0] = captions.shape[1]
                    return (self.logits + offsets).expand(*captions.shape, -1)

            model = TinyModel(len(dataset.vocabulary))
            optimizer = torch.optim.SGD(model.parameters(), lr=0)
            expected_loss = 0
            expected_tokens = 0
            for images, captions, _ in loader:
                expected_loss += nn.functional.cross_entropy(
                    model(images, captions).reshape(-1, len(dataset.vocabulary)),
                    captions.reshape(-1), reduction="sum").item()
                expected_tokens += captions.numel()
            progress_path = directory / "training_progress.json"
            with patch.object(cap, "write_json_atomic", wraps=cap.write_json_atomic) as progress_writer:
                metrics = cap.train_epoch(model, loader, optimizer, torch.device("cpu"),
                                          progress_path=progress_path, epoch=2)
            self.assertEqual(metrics["caption_count"], 3)
            self.assertEqual(metrics["token_count"], 10)
            self.assertEqual(metrics["batch_count"], 2)
            self.assertAlmostEqual(metrics["train_loss"], expected_loss / expected_tokens)
            self.assertAlmostEqual(metrics["perplexity"], math.exp(metrics["train_loss"]))
            first_progress = progress_writer.call_args_list[0].args[1]
            self.assertEqual(first_progress["state"], "partial_epoch")
            self.assertEqual(first_progress["completed_batches"], 1)
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            self.assertEqual(progress["state"], "epoch_complete")
            self.assertEqual(progress["epoch"], 2)
            self.assertEqual(progress["completed_batches"], progress["total_batches"])
            self.assertEqual(progress["seen_captions"], progress["total_captions"])
            self.assertEqual(progress["seen_captions"], 3)
            self.assertAlmostEqual(progress["online_loss"], metrics["train_loss"])
            self.assertAlmostEqual(progress["perplexity"], metrics["perplexity"])
            self.assertFalse(progress_path.with_name(progress_path.name + ".tmp").exists())

            incomplete_path = directory / "incomplete_progress.json"
            incomplete_loader = DataLoader(dataset, batch_sampler=[[0, 2]])
            with self.assertRaisesRegex(RuntimeError, "did not include every"):
                cap.train_epoch(model, incomplete_loader, optimizer, torch.device("cpu"),
                                progress_path=incomplete_path)
            incomplete = json.loads(incomplete_path.read_text(encoding="utf-8"))
            self.assertEqual(incomplete["state"], "partial_epoch")
            self.assertEqual(incomplete["seen_captions"], 2)
            self.assertEqual(incomplete["total_captions"], 3)

    def test_prediction_comparison_reuses_identical_four_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            images = []
            for index in range(6):
                name = f"image_{index}.jpg"
                Image.new("RGB", (20, 20), "white").save(directory / name)
                images.append({"id": index, "file_name": name})
            image_info = directory / "image_info.json"
            image_info.write_text(json.dumps({"images": images}), encoding="utf-8")
            configs = [cap.Config(backbone=backbone, cell=cell, channels_last=backbone == "resnet50")
                       for backbone, cell in cap.VARIANTS.values()]
            vocabulary = cap.Vocabulary(["<start>", "<end>", "<unk>"])
            loaded = [(SimpleNamespace(training_metadata={
                "epoch": 1, "training_captions": 3, "annotations_sha256": "synthetic"}),
                vocabulary, config) for config in configs]
            calls = []

            def fake_prediction(model, image_path, vocabulary, device, max_length):
                calls.append(str(image_path))
                return "Synthetic test caption"

            with patch.object(cap, "load_checkpoint", side_effect=loaded), \
                    patch.object(cap, "get_prediction", side_effect=fake_prediction):
                result = cap.compare(["baseline.pt", "alternate.pt", "rnn.pt"], directory,
                                     image_info, directory / "results", torch.device("cpu"))
            self.assertEqual(len(result["predictions"]), 4)
            self.assertEqual(calls[:4], calls[4:8])
            self.assertEqual(calls[:4], calls[8:12])
            self.assertEqual(len(set(calls[:4])), 4)
            self.assertEqual([entry["channels_last"] for entry in result["comparison_protocol"]],
                             [True, False, True])
            self.assertTrue(all(entry["precision"] == "float32"
                                for entry in result["comparison_protocol"]))
            self.assertTrue((directory / "results" / "predictions.json").is_file())
            self.assertTrue((directory / "results" / "four_image_comparison.png").is_file())

    def test_synthetic_training_writes_reloadable_checkpoint_and_honest_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            Image.new("RGB", (256, 256), "white").save(directory / "image.jpg")
            annotations = {"images": [{"id": 10, "file_name": "image.jpg"}],
                           "annotations": [
                               {"id": 100, "image_id": 10, "caption": "cat"},
                               {"id": 101, "image_id": 10, "caption": "a cat"}]}
            path = directory / "captions.json"
            path.write_text(json.dumps(annotations), encoding="utf-8")

            class TinyModel(nn.Module):
                def __init__(self, config, vocab_size, pretrained):
                    super().__init__()
                    self.logits = nn.Parameter(torch.zeros(vocab_size))

                def forward(self, images, captions):
                    return self.logits.expand(*captions.shape, -1)

            with patch.object(cap, "tokenize", lambda text: text.lower().split()), \
                    patch.object(cap, "CaptionModel", TinyModel):
                metadata = cap.train(cap.Config(vocab_threshold=1), directory, path,
                                     directory / "run", torch.device("cpu"))
                checkpoint = directory / "run" / "caption_epoch_1.pt"
                reloaded, vocabulary, config = cap.load_checkpoint(checkpoint, torch.device("cpu"))
                supplied_words = ["<start>", "<end>", "<unk>", "a", "cat", "outside"]
                supplied_path = directory / "supplied_vocabulary.json"
                supplied_path.write_text(json.dumps(supplied_words), encoding="utf-8")
                supplied_metadata = cap.train(
                    cap.Config(vocab_threshold=999, channels_last=True), directory, path,
                    directory / "supplied_run", torch.device("cpu"), vocabulary_json=supplied_path)
                supplied_checkpoint = torch.load(directory / "supplied_run" / "caption_epoch_1.pt",
                                                  map_location="cpu", weights_only=True)
            self.assertEqual(metadata["completed_epochs"], 1)
            self.assertEqual(metadata["epochs"][0]["caption_count"], 2)
            self.assertTrue(metadata["course_copy_verified"])
            self.assertEqual(metadata["course_source_hashes"], cap.COURSE_SOURCE_HASHES)
            self.assertEqual(metadata["metric_kind"], cap.METRIC_KIND)
            self.assertEqual(reloaded.training_metadata["training_captions"], 2)
            self.assertEqual(len(reloaded.training_metadata["annotations_sha256"]), 64)
            self.assertEqual(vocabulary.words, ["<start>", "<end>", "<unk>", "cat", "a"])
            self.assertEqual(config.epochs, 1)
            self.assertEqual(config.batch_size, 256)
            self.assertEqual(metadata["vocabulary_source"], "built_from_training_annotations")
            self.assertEqual(supplied_metadata["vocabulary_source"], "provided_json")
            self.assertEqual(supplied_metadata["vocabulary_source_path"], str(supplied_path.resolve()))
            self.assertEqual(supplied_metadata["vocabulary_source_sha256"], cap.sha256_file(supplied_path))
            self.assertEqual(supplied_checkpoint["vocabulary"], supplied_words)
            self.assertTrue(supplied_checkpoint["config"]["channels_last"])
            self.assertTrue(supplied_metadata["config"]["channels_last"])
            self.assertEqual(supplied_checkpoint["vocabulary_source_sha256"], cap.sha256_file(supplied_path))
            self.assertTrue((directory / "run" / "metrics.csv").is_file())
            self.assertTrue((directory / "run" / "training_results.json").is_file())
            progress = json.loads((directory / "run" / "training_progress.json").read_text(encoding="utf-8"))
            self.assertEqual(progress["state"], "epoch_complete")
            self.assertEqual(progress["epoch"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
