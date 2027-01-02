import unittest

from hindi.chats import tuned_prediction
from hindi.inference import Transliterator
from hindi.prompts import CONFIG, prompt
from hindi.train import stage_name


class CompatibilityTests(unittest.TestCase):
    def test_space_loader(self):
        loader = Transliterator.__new__(Transliterator)
        loader.use_v7 = True
        self.assertTrue(loader.use_word_reranking)
        loader.use_word_reranking = False
        self.assertFalse(loader.use_v7)

    def test_saved_chat_reports(self):
        for key in ("V7", "fine_tuned"):
            self.assertEqual(tuned_prediction({key: "घर"}), "घर")

    def test_checkpoint_names(self):
        self.assertEqual(stage_name("v3"), "adaptive_balance")
        self.assertEqual(stage_name("expand_lora"), "expand_lora")

    def test_prompt_wording(self):
        self.assertEqual(
            prompt(CONFIG, "i2r", "word", "घर"),
            "Transliterate this Hindi word from Devanagari to Roman. Preserve punctuation. Return only the transliteration.\nघर",
        )
