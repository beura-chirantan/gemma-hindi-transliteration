"""Local demo. The adapter can be a local folder or a Hugging Face model ID."""

import os

from hindi.inference import Transliterator


def main():
    import gradio as gr

    engine = Transliterator(
        os.getenv("GEMMA_ADAPTER") or os.getenv("V7_ADAPTER", "weights/selected")
    )

    def transliterate(text, direction, level):
        if not text.strip() or len(text) > 500:
            raise gr.Error("Enter 1 to 500 characters.")
        if level == "word" and len(text.split()) != 1:
            raise gr.Error("Choose sentence mode for multiple words.")
        return engine.predict(text, direction, level)

    gr.Interface(
        fn=transliterate,
        inputs=[
            gr.Textbox(label="Hindi text", lines=2),
            gr.Radio(
                [("Roman → Hindi", "r2i"), ("Hindi → Roman", "i2r")],
                value="r2i",
                label="Direction",
            ),
            gr.Radio(["word", "sentence"], value="sentence", label="Mode"),
        ],
        outputs=gr.Textbox(label="Transliteration"),
        title="Hindi transliteration",
        description="Fine-tuned Gemma 3 1B. Word mode ranks five beams. Sentence mode uses the full message.",
        examples=[
            ["namaste", "r2i", "word"],
            ["मैं घर में हूँ।", "i2r", "sentence"],
            ["kl mil rhe h kya bro, 5 bje?", "r2i", "sentence"],
        ],
        cache_examples=False,
        flagging_mode="never",
    ).launch()


if __name__ == "__main__":
    main()
