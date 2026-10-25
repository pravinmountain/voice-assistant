# Transformers tutor

Ask a question by typing or recording your voice. The tutor looks up passages from a snapshot of Hugging Face Transformers guides and replies in text. Each number next to the answer maps to a retrieved passage. You can also inspect search results without using Groq.

## First run on Windows

Extract the ZIP. Open PowerShell in the folder containing `main.py` and `requirements.txt`. Use 64-bit Python 3.12 or 3.13. These commands use a private environment and work without activating it.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Create a key at [Groq Console](https://console.groq.com/keys). Paste it after `GROQ_API_KEY=` in your local `.env`, save and close the editor. Leave it blank if you only want to search. Keep your key private. Run the copy command only on first setup.

```powershell
.\.venv\Scripts\python.exe index_docs.py
.\.venv\Scripts\python.exe main.py
```

The first import downloads the public CSV and Chroma's MiniLM model. Wait for the passage count before opening chat. You can close and reopen the app without rebuilding the index.

On macOS or Linux, create the environment with `python3 -m venv .venv`, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`, and copy the example with `cp .env.example .env`. Linux microphone recording may need the system PortAudio library.

The shorter commands below assume you have activated the environment or selected its Python interpreter.

## Try a first conversation

| Enter in the terminal app | What happens |
| --- | --- |
| `/find What is padding?` | Shows the matching chunks locally. No key needed. |
| `Why do we pad sequences in a batch?` | Sends the question and evidence to Groq. |
| `How is truncation different?` | Includes recent history to help with the follow-up. |
| `/voice` | Records eight seconds of microphone input, then uses Groq Whisper and the same answer pipeline. |
| `/history` | Displays the last three turns of the current session. |
| `/new` | Starts a separate conversation for this run. Previously stored messages stay on disk. |
| `/exit` | Closes the app. Ctrl+Q also works. |

The app reopens the session named `default` on launch. Voice input is English. The tutor displays answers on screen. It does not read them aloud. Speech transcription and generation require internet access and may use paid Groq quota.

## Read the code in this order

Start with `ask()` in **assistant.py**. It reads recent messages, finds passages, builds the prompt, calls Groq, then saves one successful turn. The terminal and HTTP API call the same function.

| File | What to look for |
| --- | --- |
| `documents.py` | How the CSV is downloaded, filtered and cleaned |
| `index_docs.py` | How LlamaIndex splits a guide into overlapping passages |
| `store.py` | How Chroma creates embeddings, stores metadata and retrieves results |
| `assistant.py` | How LangChain formats the question, history and numbered evidence |
| `models.py` | The two Groq SDK calls for GPT-OSS 20B and Whisper Large V3 Turbo |
| `memory.py` | How DuckDB reads and writes chat history using SQL |
| `microphone.py` | How recorded samples become an in-memory WAV |
| `main.py` and `api.py` | Terminal commands and FastAPI routes |
| `settings.py` | Paths, model names, number of passages and history length |
| `evaluate.py` | A small retrieval experiment you can extend |

For a short follow-up, search includes the previous question. If you change topics, use `/new` to avoid mixing contexts. The app labels all retrieved passages, including ones the model did not cite. Check the original passage before relying on an answer.

## What gets indexed

The input is [m-ric/huggingface_doc](https://huggingface.co/datasets/m-ric/huggingface_doc/tree/1b83935099b148190b6a9a9874b7e62a17fea889), a fixed snapshot. Its examples can differ from current library versions. The loader reads the `text` and `source` fields. The original dataset and model weights are downloaded separately.

Start with eight English guides covering the quick tour, padding, PEFT, quantization, attention, perplexity, sequence classification and single-GPU training. To expand to 119 English guides excluding individual model pages, close chat and run the following command.

```bash
python index_docs.py --all
```

A guide is split into windows of up to 540 characters, with a target overlap of 70 characters. The splitter counts characters. The embedding model counts tokens. Dense code can still exceed a model's input limit. Each passage keeps the path relative to the Transformers English docs and a zero-based chunk number. The same ID is reused on repeat imports. Running the starter command again keeps any additional guides already indexed. If you change the chunking rules or dataset revision, change the collection suffix in `store.py` from `v1` to `v2` and index again to avoid stale passages.

## Choose an embedding model

Start with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Chroma runs it locally without a separate embedding API key. It is well suited to short English paragraphs. Try [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) for a second retrieval experiment. It supports longer inputs and uses a query prefix in this app.

1. Run `python evaluate.py` and save the result for MiniLM.
2. Install the optional package with `python -m pip install sentence-transformers`. It may install PyTorch.
3. Set `EMBEDDING_MODEL=bge` in `.env`. Run `python index_docs.py` with the same guide selection you used before.
4. Run `python evaluate.py` again. Compare the misses as well as the overall score. Set the value back to `minilm` to reuse the first collection.

The five checks ask whether the expected guide appears in the top four passages. They do not measure answer accuracy. Add your own questions to `CASES` in `evaluate.py`. For optional Ragas ID-based recall, install `python -m pip install "ragas>=0.3.8,<1"` and run `python evaluate.py --ragas`. With one target guide per question, both calculations measure the same thing.

## Use the local API

Close the terminal app first. Start a single server process in the project folder.

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [the interactive API docs](http://127.0.0.1:8000/docs). Choose **POST /chat**, then **Try it out**, and submit this JSON.

```json
{"session_id": "study", "question": "What does PEFT freeze during fine-tuning?"}
```

For **POST /voice**, select an audio file up to 10 MiB and use the same session ID for follow-ups. Supported extensions are WAV, MP3, M4A, OGG, FLAC, WebM and MP4. Both routes return the question, answer, numbered excerpts and session ID. If omitted, the server generates a session ID. Reuse it to continue the conversation.

## Storage and privacy

- Chroma stores vectors, text and source metadata under `data/chroma/`. Chroma's embedded implementation may create its own SQLite metadata file.
- The application uses DuckDB for conversation history in `data/chat.duckdb`. The messages are stored locally in plain form. Stop the app before moving the database.
- Groq receives the question, recent chat turns and retrieved excerpts. Voice mode also sends the audio for transcription. The microphone recorder keeps the clip in memory.
- Use one process at a time for indexing, the terminal, evaluation or the API. The local demo has no authentication. Session names separate conversations but do not secure them. Keep the API on localhost.
- Keep `.env`, recordings, local data and virtual environments out of Git. The included `.gitignore` covers them.

## Checks and common fixes

Run `python -m unittest discover -s tests -v` after installation. Tests use temporary storage, small artificial vectors, simulated microphone samples and simulated HTTP replies. They do not need a real Groq key or model downloads.

| Symptom | What to check |
| --- | --- |
| No guides indexed | Run the indexer using the same embedding setting as the app. |
| Model download fails | Check access to Hugging Face and Chroma's model host, then repeat the import. |
| Audio fails | Allow microphone access, select an input device supporting 16 kHz or upload a clip through the API. |
| Groq request fails | Check the key, quota and [available model IDs](https://console.groq.com/docs/models). Restart after editing `.env`. |
| Database is locked | Stop other app or server processes using the same data folder. |
| A source looks unrelated | Try the same question with `/find`, inspect the passages, then expand the index or rephrase. |
