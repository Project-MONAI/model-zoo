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

from pathlib import Path
import unittest

import yaml
from monai.bundle import ConfigParser
from monai.handlers import IgniteMetricHandler
from monai.losses import GlobalMutualInformationLoss
from monai.metrics import LossMetric


class TestMedNISTReg(unittest.TestCase):
    def test_metric_handler_config_instantiates(self):
        repo_root = Path(__file__).resolve().parents[2]
        config_path = repo_root / "models" / "mednist_reg" / "configs" / "train.yaml"

        with config_path.open(encoding="utf-8") as config_file:
            train_config = yaml.safe_load(config_file)

        metric_handler_config = train_config["loss_metric"]["metric_handler"]
        self.assertEqual(metric_handler_config["_target_"], "IgniteMetricHandler")

        parser = ConfigParser(
            {
                "loss_metric": {"metric_handler": metric_handler_config},
                "mutual_info_loss": train_config["mutual_info_loss"],
            }
        )
        metric_handler = parser.get_parsed_content("loss_metric#metric_handler")

        self.assertIsInstance(metric_handler, IgniteMetricHandler)
        self.assertIsInstance(metric_handler.metric_fn, LossMetric)
        self.assertIsInstance(metric_handler.metric_fn.loss_fn, GlobalMutualInformationLoss)


if __name__ == "__main__":
    unittest.main()
