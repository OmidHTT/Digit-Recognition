# Handwritten Digit Recognition and Code Assistant

A local FastAPI service with two models:

1. **Digit recognizer:** a large fully connected PyTorch network (`BigDigitNet`, about 1B parameters) trained on MNIST. It recognizes handwritten digits drawn on a web canvas.
2. **Code assistant:** `Qwen2.5-Coder-0.5B-Instruct` fine-tuned with LoRA on a Python instruction dataset (`python-codes-25k`). It answers Python programming questions.

The code assistant is exposed through an OpenAI-compatible API, so it can be connected to **OpenClaw** as a custom provider.

## Project Structure

| File | Purpose |
|---|---|
| `app.py` | FastAPI server. Contains `POST /predict` (digits) and includes the code router. |
| `agent.py` | Decision logic for digits: `accepted`, `uncertain`, or `rejected`. |
| `guard.py` | Input validation (format, size, content) and rate limiting for `/predict`. |
| `model_big.py` | Digit network architecture (`BigDigitNet`). |
| `preprocess.py` | Converts user-drawn images to MNIST format. |
| `index.html` | Drawing canvas web page. |
| `test_predict.ps1` | PowerShell script to test `/predict` with a PNG file. |
| `test_guard.py` | Unit tests for `guard.py`. |
| `run_server.bat` | Windows launcher for the server. |
| `train_big.py` | Training script for the digit model (only needed for retraining). |
| `code_api.py` | Code assistant: loads the base model and LoRA adapter, exposes `/code`, `/v1/models`, and `/v1/chat/completions`. |
| `models/big_mnist.pth` | Digit model weights (not in the repository, see below). |
| `models/code-lora-adapter/` | LoRA adapter for the code assistant (small, included in the repository). |
| `*.ipynb` | Colab notebook used to fine-tune the code model (optional). |

## Requirements

- Windows 10 or 11
- Python 3.10 to 3.12 (recommended: 3.12)
- Node.js 24 (for OpenClaw only)
- About 8 GB of free RAM (the digit model and the code model together need more than 5 GB)
- Internet access for the first run (to download the base model)
- Optional: an NVIDIA GPU for faster inference

## Setup

### 1. Create the Python environment

```powershell
cd "C:\path\to\project"
python -m venv .venv
.venv\Scripts\activate
python -m pip install fastapi uvicorn pillow numpy
python -m pip install transformers peft accelerate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

If you see `running scripts is disabled on this system`, run this once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Make sure the libraries are installed inside `.venv`. Check with:

```powershell
python -c "import transformers, peft, torch, fastapi; print('ALL OK', torch.__version__)"
```

### 2. Digit model weights

The file `big_mnist.pth` (about 4 GB) is not stored in this repository because GitHub does not accept files of this size. Download it from:

[Google Drive link](https://drive.google.com/file/d/1KNcmG6RaR6M43KKOk_7ONhe-NA7j3Bh-/view?usp=sharing)

Place it at:

```text
models/big_mnist.pth
```

MNIST test accuracy (from the training run): **<PASTE ACCURACY HERE>**

### 3. Code model adapter

The LoRA adapter is in `models/code-lora-adapter/`. It must contain at least:

- `adapter_config.json`
- `adapter_model.safetensors`
- the tokenizer files

If it is missing, copy the `code-lora-adapter` folder from the training output into `models/`.

The base model `Qwen/Qwen2.5-Coder-0.5B-Instruct` is downloaded automatically from Hugging Face the first time it is loaded (about 1 GB). It is cached and not downloaded again after that. The default cache location on Windows is `C:\Users\<user>\.cache\huggingface\hub`.

### 4. Verify the code model loads

```powershell
python -c "from code_api import _load_code_model; tok, m = _load_code_model(); print('OK', type(m).__name__)"
```

Expected output ends with `OK PeftModelForCausalLM`.

## Running the Server

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Wait for:

```text
Uvicorn running on http://127.0.0.1:8000
```

Keep this window open. Closing it stops the server.

The first request to a code endpoint takes longer, because the code model is loaded at that moment.

API documentation is available at:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/predict` | Recognizes a digit from a base64 PNG or JPEG image. |
| `POST` | `/code` | Answers a programming question. Body: `{"question": "...", "max_new_tokens": 200}` |
| `GET` | `/v1/models` | Lists the code model (OpenAI-compatible). |
| `POST` | `/v1/chat/completions` | Chat endpoint (OpenAI-compatible), used by OpenClaw. |

### Expected results for `/predict`

| Status / Code | Meaning |
|---|---|
| `accepted` | The digit is clear and the model is confident. |
| `uncertain` | The model is not sure. Draw a larger, clearer digit. |
| `rejected` | The digit cannot be recognized. |
| HTTP 422 | The image is empty, too small, or does not look like a digit. |
| HTTP 415 | The image format is not PNG or JPEG. |
| HTTP 429 | Too many requests in a short time. Wait one minute. |

## Testing

### 1. Drawing page

Open `index.html` in a browser, draw a digit, and click **تشخیص** (Recognize).

### 2. Code endpoint

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/code -Method Post -ContentType "application/json" -Body '{"question":"Write a Python function that returns the factorial of a number."}'
```

### 3. OpenAI-compatible endpoint

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType "application/json" -Body '{"model":"digit-code-lora","messages":[{"role":"user","content":"Write a function that reverses a string."}]}'
```

The response contains `choices[0].message.content` with the generated code.

### 4. Digit PNG test

```powershell
powershell -ExecutionPolicy Bypass -File test_predict.ps1 -Path "C:\path\to\test.png"
```

### 5. Unit tests (optional)

```powershell
python -m unittest test_guard -v
```

The output should end with `OK`.

### 6. Automated check script

```python
# test_openclaw_model.py
import requests

r = requests.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "model": "digit-code-lora",
        "messages": [{"role": "user", "content": "Write a Python function that returns the factorial of a number."}],
    },
    timeout=300,
)
r.raise_for_status()
print(r.json()["choices"][0]["message"]["content"])
```

## Connecting to OpenClaw

OpenClaw is an AI agent that runs on the local machine and calls the code model through its OpenAI-compatible endpoint.

### 1. Install Node.js 24

Download the **v24 LTS** Windows Installer (.msi) from [nodejs.org](https://nodejs.org/en/download) and install it with **Add to PATH** enabled. Verify:

```powershell
node -v
```

### 2. Install OpenClaw

```powershell
npm install -g openclaw@latest
openclaw --help
```

If `openclaw` is not recognized, restart PowerShell. If it still fails, run `npm prefix -g` and add that path to your PATH.

### 3. Run the onboarding wizard

```powershell
openclaw onboard
```

Choices used in this setup:

| Step | Choice |
|---|---|
| Setup mode | Manual setup |
| What to set up | Local gateway (this machine) |
| Model/auth provider | More... → Custom Provider |
| API Base URL | `http://127.0.0.1:8000/v1` |
| API key | `local` |
| Endpoint compatibility | OpenAI-compatible |
| Endpoint ID | `local-code` |
| Model ID | `digit-code-lora` |
| Model alias | `digit-code` (optional) |
| Supports image input | No |
| Gateway port | 18789 (default) |
| Gateway bind | Loopback (127.0.0.1) |
| Tailscale | Off |
| Gateway secret | Generate/store plaintext secret |
| Live test | Yes (requires `uvicorn` to be running) |
| Chat channel | No |
| Memory embeddings | No |
| Web search | Skip for now |
| Skill dependencies | Skip for now |
| Optional plugins | Skip for now (or select one, the wizard may require it) |
| Plugin configuration | Skip for now (or select one) |
| Gateway service | Yes (Node runtime) |
| PowerShell completion | Yes |

To review or change these settings later:

```powershell
openclaw configure
```

### 4. Run the system

1. Start the model server in one PowerShell window (see **Running the Server**).
2. Make sure the Gateway is running:

```powershell
openclaw gateway status
```

3. Open the chat interface:

```powershell
openclaw tui
```

4. Send a test message, for example:

```text
Write a Python function that returns the factorial of a number.
```

A valid Python function in the response confirms that OpenClaw is connected to `digit-code-lora`.

### 5. Stop the system

```powershell
openclaw gateway stop
openclaw gateway uninstall
```

Then close the `uvicorn` window. `gateway uninstall` removes automatic startup only. OpenClaw and its settings remain and can be run again with `openclaw gateway run`.

To remove OpenClaw completely (not recommended unless you no longer need it):

```powershell
npm uninstall -g openclaw
```

and delete `C:\Users\<user>\.openclaw`.

## Training (optional, Google Colab)

### Digit model

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/digit_project
!python train_big.py
```

Notes:

- `HIDDEN` in `model_big.py` must be `22200`.
- `train_big.py` uses the `Adafactor` optimizer, because AdamW does not fit in the memory of a 15 GB T4 GPU.
- After training, place `models/big_mnist.pth` in the local `models/` folder.

### Code model (LoRA)

- Runtime: **T4 GPU**
- Dataset: `python-codes-25k.json` (stored on Google Drive)
- Base model: `Qwen/Qwen2.5-Coder-0.5B-Instruct`
- Method: LoRA with `r=16`, `lora_alpha=32`, target modules `q_proj` and `v_proj`, 1 epoch, learning rate `2e-4`
- Output: `code-lora-adapter` folder, saved to Google Drive and copied to `models/`

## Dataset

**Python Code Instructions (python-codes-25k)** on Kaggle, search for `python-codes-25k`. The license is MIT. Each record has four fields: `instruction`, `input`, `output`, and `text`. The dataset is not included in this repository.

## Troubleshooting

- **`Could not import module "app"`:** Run `python -c "import app"` in the project folder and read the last line of the error.
- **`No module named 'code_api'` or `'agent'` or `'guard'`:** The file is missing or the terminal is in the wrong folder. Run `cd` to the project folder first.
- **`No module named 'transformers'`:** The virtual environment is not active. Run `.venv\Scripts\activate` and install the libraries again inside `.venv`.
- **`Adapter not found`:** `models\code-lora-adapter\adapter_config.json` is missing. Check the folder path.
- **`models/big_mnist.pth` not found:** Place the weights file inside the `models/` folder.
- **`size mismatch` when loading the digit model:** `HIDDEN` in `model_big.py` must be `22200`.
- **`Unable to connect to the remote server`:** The `uvicorn` window is closed or the server has crashed. Start it again.
- **`404` on `/v1/chat/completions`:** The server is running an old version of `code_api.py`. Restart it after saving the file.
- **OpenClaw does not find `openclaw`:** Restart PowerShell or add `npm prefix -g` to PATH.
- **OpenClaw `npm` warnings about install scripts:** Run `npm install -g --allow-scripts=@google/genai,esbuild,protobufjs,openclaw openclaw@latest`.
- **Slow first response:** The model is loaded on the first request. Wait about one minute.
- **Empty or invalid answer:** Confirm that `digit-code-lora` is the active model (`openclaw models list`).

## Limitations

- The code model is a 0.5B-parameter model fine-tuned on one dataset. It can produce code that looks correct but does not run. Always test generated code.
- The dataset contains some samples whose code has syntax problems. Filtering them would likely improve quality.
- The code model does not support tool calling or streaming, so it is not suitable as the main agent model for OpenClaw. It works best as a code-answering model.
- The digit model and the code model are separate. They are not combined into one network.

## Security Notes

- The API has no authentication and CORS allows all origins (`allow_origins=["*"]`). Keep the server on `127.0.0.1`. Before exposing it to a network, add an API key check and rate limiting to the code endpoints.
- The `/code` and `/v1/...` endpoints do not use the rate limiter from `guard.py` yet.
- OpenClaw runs an AI agent with real access to this machine. Limit its permissions and do not enable file or command access unless needed.
- The folder `C:\Users\<user>\.openclaw` contains the gateway secret in plaintext. Never commit it to Git.
- Do not commit `.venv/`, `models/big_mnist.pth`, or the dataset.
