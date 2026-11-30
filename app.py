"""Web demo: type Swedish text, get a grammaticality score from 0 to 1.

    python app.py            # then open http://127.0.0.1:7860
    MODEL=outputs/model-fp16 python app.py   # use a local copy instead of the Hub
"""

import os

import gradio as gr

from predict import MODEL_ID, load_model, score

tokenizer, model = load_model(os.environ.get("MODEL", MODEL_ID))

EXAMPLES = [
    "Den gamla bron över älven renoverades förra sommaren.",
    "Den gamla bro över älven renoverades förra sommaren.",
    "Igår jag gick till affären och köpte ett ny vinterjacka.",
    "Kommunen har beslutat att bygga en ny förskola i stadsdelen, och arbetet beräknas vara klart till hösten nästa år.",
    "I norröna tid fanns det svält i Oslo och många människor dog inte hade fisk tillgång från England.",
]


def grade(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "Type some Swedish text.", []
    scores = score(lines, tokenizer, model)
    rows = [[f"{s:.2f}", "✅ good" if s >= 0.5 else "❌ poor", line] for s, line in zip(scores, lines)]
    return f"## Score: {scores[0]:.2f}" if len(lines) == 1 else f"## {len(lines)} texts scored", rows


with gr.Blocks(title="Swedish grammaticality scorer") as demo:
    gr.Markdown("# Swedish grammaticality scorer\n"
                "Scores Swedish text from **0 (poor)** to **1 (grammatically correct)**. "
                "Put several texts on separate lines to score them together.")
    text = gr.Textbox(label="Swedish text", lines=4, placeholder="Skriv en mening på svenska…")
    button = gr.Button("Score", variant="primary")
    headline = gr.Markdown()
    table = gr.Dataframe(headers=["Score", "Verdict", "Text"], wrap=True, interactive=False)
    gr.Examples(EXAMPLES, inputs=text)
    button.click(grade, inputs=text, outputs=[headline, table])
    text.submit(grade, inputs=text, outputs=[headline, table])

if __name__ == "__main__":
    demo.launch()
