# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import glob
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch
from monai.bundle import ConfigWorkflow
from parameterized import parameterized
from PIL import Image
from utils import check_workflow

# Tiny run so CI stays fast on CPU or GPU: 2 images, 2 DDIM steps.
TEST_CASE_1 = [
    {"bundle_root": "models/ivus_ddpm_generation", "num_samples": 2, "batch_size": 2, "num_inference_steps": 2}
]


class TestIVUSDDPMInference(unittest.TestCase):
    def setUp(self):
        self.output_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.output_dir)

    @parameterized.expand([TEST_CASE_1])
    def test_infer_config(self, override):
        override["output_dir"] = self.output_dir
        bundle_root = override["bundle_root"]
        sys.path = [bundle_root] + sys.path

        inferrer = ConfigWorkflow(
            workflow_type="infer",
            config_file=os.path.join(bundle_root, "configs/inference.yaml"),
            logging_file=os.path.join(bundle_root, "configs/logging.conf"),
            meta_file=os.path.join(bundle_root, "configs/metadata.json"),
            **override,
        )
        check_workflow(inferrer, check_properties=False)

        pngs = sorted(glob.glob(os.path.join(self.output_dir, "*.png")))
        self.assertEqual(len(pngs), override["num_samples"])
        with Image.open(pngs[0]) as im:
            self.assertEqual(im.mode, "L")
            self.assertEqual(im.size, (256, 256))


class TestIVUSDDPMTrain(unittest.TestCase):
    """Two epochs on a few random frames with a small network, so CI stays fast on CPU."""

    def setUp(self):
        self.dataset_dir = tempfile.mkdtemp()
        self.output_dir = tempfile.mkdtemp()
        rng = np.random.default_rng(0)
        for split, n in (("train", 4), ("val", 2)):
            os.makedirs(os.path.join(self.dataset_dir, split))
            for i in range(n):
                frame = rng.integers(0, 256, (256, 256), dtype=np.uint8)
                Image.fromarray(frame, mode="L").save(os.path.join(self.dataset_dir, split, f"{i:04d}.png"))

    def tearDown(self):
        shutil.rmtree(self.dataset_dir)
        shutil.rmtree(self.output_dir)

    def _workflow(self, **extra):
        bundle_root = "models/ivus_ddpm_generation"
        sys.path = [bundle_root] + sys.path
        override = {
            "bundle_root": bundle_root,
            "dataset_dir": self.dataset_dir,
            "output_dir": self.output_dir,
            "num_epochs": 2,
            "batch_size": 2,
            "num_workers": 0,
            "val_interval": 1,
            "warmup_steps": 1,
            "network_def#block_out_channels": [32, 32, 64, 64, 64, 64],
        }
        override.update(extra)
        return ConfigWorkflow(
            workflow_type="train",
            config_file=os.path.join(bundle_root, "configs/train.yaml"),
            logging_file=os.path.join(bundle_root, "configs/logging.conf"),
            meta_file=os.path.join(bundle_root, "configs/metadata.json"),
            **override,
        )

    def test_missing_checkpoint_fails(self):
        # a typo in a non-empty ckpt_path must not silently train from scratch
        trainer = self._workflow(ckpt_path=os.path.join(self.output_dir, "missing.pt"))
        with self.assertRaises(RuntimeError):
            trainer.initialize()
            trainer.run()

    def test_train_config(self):
        trainer = self._workflow()
        check_workflow(trainer, check_properties=True)

        ckpts = glob.glob(os.path.join(self.output_dir, "*final*.pt"))
        self.assertEqual(len(ckpts), 1)
        state = torch.load(ckpts[0], map_location="cpu", weights_only=True)
        self.assertEqual(set(state), {"model", "ema_model"})


class TestIVUSDDPMSchedule(unittest.TestCase):
    """The weights need a zero-terminal-SNR schedule and trailing timesteps; MONAI has neither built in."""

    def setUp(self):
        sys.path = ["models/ivus_ddpm_generation"] + sys.path

    def test_zero_terminal_snr_matches_diffusers(self):
        import torch
        from diffusers import DDPMScheduler
        from monai.networks.schedulers import DDIMScheduler
        from scripts.generate import apply_zero_terminal_snr

        ref = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", rescale_betas_zero_snr=True)
        sched = DDIMScheduler(num_train_timesteps=1000, schedule="cosine", prediction_type="v_prediction")
        apply_zero_terminal_snr(sched)
        self.assertEqual(sched.alphas_cumprod[-1].item(), 0.0)
        self.assertTrue(torch.allclose(ref.alphas_cumprod.double(), sched.alphas_cumprod.double(), atol=1e-5))

    def test_trailing_timesteps(self):
        from monai.networks.schedulers import DDIMScheduler
        from scripts.generate import set_timesteps

        sched = DDIMScheduler(num_train_timesteps=1000, schedule="cosine")
        set_timesteps(sched, 10, "trailing")
        self.assertEqual(sched.timesteps.tolist(), [999, 899, 799, 699, 599, 499, 399, 299, 199, 99])
        with self.assertRaises(ValueError):
            set_timesteps(sched, 7, "trailing")


if __name__ == "__main__":
    unittest.main()
