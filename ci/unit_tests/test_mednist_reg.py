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

import unittest
from pathlib import Path

from monai.bundle import ConfigParser
from monai.handlers import IgniteMetricHandler
from monai.losses import GlobalMutualInformationLoss
from monai.metrics import LossMetric


class TestMedNISTReg(unittest.TestCase):
    def test_metric_handler_config_instantiates(self):
        repo_root = Path(__file__).resolve().parents[2]
        config_path = repo_root / "models" / "mednist_reg" / "configs" / "train.yaml"

        parser = ConfigParser()
        parser.read_config(str(config_path))
        metric_handler = parser.get_parsed_content("loss_metric#metric_handler")

        self.assertIsInstance(metric_handler, IgniteMetricHandler)
        self.assertIsInstance(metric_handler.metric_fn, LossMetric)
        self.assertIsInstance(metric_handler.metric_fn.loss_fn, GlobalMutualInformationLoss)


if __name__ == "__main__":
    unittest.main()
