"""Check adapter construction without downloading weights or initializing CUDA."""

import sys
import unittest
from unittest.mock import Mock, patch

from hindi.training.engine import ATTENTION, create_engine


class EngineTests(unittest.TestCase):
    def test_joint_adapter_configuration(self):
        modules = {
            name: Mock()
            for name in ("torch", "peft", "safetensors", "safetensors.torch", "transformers")
        }
        peft = modules["peft"]
        model = peft.get_peft_model.return_value
        model.parameters.return_value = [
            Mock(requires_grad=True, dtype=modules["torch"].float32)
        ]
        with (
            patch.dict(sys.modules, modules),
            patch("hindi.training.engine.load_model", return_value=("tokenizer", "base")),
            patch("hindi.training.engine.TrainingEngine.reset_optimizer"),
        ):
            engine = create_engine()
        self.assertIs(engine.model, model)
        modules["transformers"].set_seed.assert_called_once_with(42)
        peft.LoraConfig.assert_called_once_with(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=ATTENTION,
        )
