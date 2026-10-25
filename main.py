"""A keyboard-friendly Textual app. Start it with python main.py."""
import asyncio
from uuid import uuid4

from groq import APIError
from textual.app import App, ComposeResult
from textual.widgets import Footer, Header, Input, RichLog, Static

import assistant
import memory
import microphone
import store


class Tutor(App):
    TITLE = "Transformers tutor"
    BINDINGS = [("ctrl+q", "quit", "Quit")]
    CSS = """
    Screen { background: #101923; }
    RichLog { height: 1fr; padding: 0 2; }
    #status { color: #73dbca; margin: 1 2 0 2; }
    Input { margin: 0 1 1 1; border: tall #427693; }
    Input:focus { border: tall #73dbca; }
    """

    def compose(self) -> ComposeResult:
        yield Header()
        yield RichLog(wrap=True, markup=False)
        yield Static("", id="status")
        yield Input(placeholder="Ask about PEFT, attention, quantization or padding...")
        yield Footer()

    def on_mount(self):
        self.session = "default"
        self.log_box = self.query_one(RichLog)
        self.status = self.query_one("#status", Static)
        self.tip = "/voice   /find TOPIC   /history   /new   /exit"
        self.status.update(self.tip)
        self.log_box.write("Try /find What is padding? to search locally.")
        self.log_box.write("Use /voice to record 8 seconds and send the audio to Groq.")
        self.query_one(Input).focus()

    async def on_input_submitted(self, event: Input.Submitted):
        text = event.value.strip()
        if not text:
            return
        field = event.input
        field.value = ""
        field.disabled = True
        self.status.update("Working...")
        try:
            await self.handle_question(text)
        except APIError as error:
            self.log_box.write(f"Groq request failed ({type(error).__name__}). "
                               "Check your key, connection, model and quota.")
        except Exception as error:
            # A failed recording or query should leave the terminal usable.
            self.log_box.write(f"Could not finish: {error}")
        finally:
            self.status.update(self.tip)
            field.disabled = False
            field.focus()

    async def handle_question(self, text):
        # Run blocking I/O in a thread so the screen stays responsive.
        write = self.log_box.write
        if text == "/exit":
            self.exit()
            return
        if text == "/new":
            self.session = uuid4().hex
            self.log_box.clear()
            write("New session. Your earlier messages are still saved.")
            return
        if text == "/history":
            turns = await asyncio.to_thread(memory.recent, self.session)
            if not turns:
                write("No saved messages in this session.")
            for question, answer in turns:
                write(f"\nYou  {question}\nTutor  {answer}")
            return
        if text == "/find" or text.startswith("/find "):
            passages = await asyncio.to_thread(store.search, text[5:])
            for item in passages:
                write(f"\n{item['source']}  ·  chunk {item['chunk']}\n{item['text']}")
            return

        if text == "/voice":
            self.status.update("Recording for 8 seconds. Speak now...")
            audio = await asyncio.to_thread(microphone.record)
            self.status.update("Transcribing and looking up your question...")
            result = await asyncio.to_thread(assistant.ask_audio, "mic.wav", audio, self.session)
        else:
            result = await asyncio.to_thread(assistant.ask, text, self.session)

        write(f"\nYou  {result['question']}\n\nTutor  {result['answer']}\n")
        write("Retrieved passages")
        for item in result["sources"]:
            write(f"[{item['number']}] {item['source']}  ·  chunk {item['chunk']}")


if __name__ == "__main__":
    Tutor().run()
