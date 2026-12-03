# Handwritten Digit Recognition with a Neural Network

A web service that recognizes handwritten digits (0-9) drawn on a canvas. The model is a large fully connected neural network (about 1 billion parameters) built with PyTorch and trained on the [MNIST](https://en.wikipedia.org/wiki/MNIST_database) dataset. The service is built with FastAPI and includes an input guard and a confidence-based decision agent.

## Project Structure

| File | Purpose |
|---|---|
| [app.py](app.py) | FastAPI server with the `POST /predict` endpoint |
| [agent.py](agent.py) | Decision logic: `accepted`, `uncertain`, or `rejected` |
| [guard.py](guard.py) | Input validation (format, size, content) and rate limiting |
| [model_big.py](model_big.py) | Network architecture (`BigDigitNet`) |
| [preprocess.py](preprocess.py) | Converts user-drawn images into the MNIST format |
| [index.html](index.html) | Drawing canvas web page |
| [test_predict.ps1](test_predict.ps1) | PowerShell script to test the server with a PNG file |
| [test_guard.py](test_guard.py) | Unit tests for `guard.py` |
| [run_server.bat](run_server.bat) | Windows launcher (double-click to start the server) |
| [train_big.py](train_big.py) | Training script (only needed for retraining) |
| [models/](models/) | Folder for the trained weights file |

```text
digit_project/
├── app.py
├── agent.py
├── guard.py
├── model_big.py
├── preprocess.py
├── index.html
├── test_predict.ps1
├── test_guard.py
├── run_server.bat
├── README.md
├── .gitignore
└── models/
    └── big_mnist.pth
```

## Model Weights

The file `big_mnist.pth` (about 4 GB) is **not** stored in this repository because GitHub does not accept files of this size. Download it from:

[Google Drive link](https://drive.google.com/file/d/1KNcmG6RaR6M43KKOk_7ONhe-NA7j3Bh-/view?usp=sharing)


Place it in the [models/](models/) folder so that the path is:

```text
digit_project/models/big_mnist.pth
```

MNIST test accuracy (from the training run): **<PASTE ACCURACY HERE>**

## Requirements

- Windows 10 or 11
- Python 3.10 to 3.12 (during installation, enable **Add Python to PATH**)
- About 5 GB of free RAM

## Quick Start (Windows)

1. Make sure [models/big_mnist.pth](models/) is in place.
2. Double-click [run_server.bat](run_server.bat).
3. Wait until this line appears:

   ```text
   Uvicorn running on http://127.0.0.1:8000
   ```

4. Keep the window open. Closing it stops the server.
5. Open [index.html](index.html) in your browser, draw a digit, and click the button labeled **تشخیص** (Recognize).

The first start can take a few minutes because the model is large.

## Manual Setup and Run (PowerShell)

Run all commands in PowerShell.

**1. Go to the project folder** (replace the path with your own):

```powershell
cd "C:\path\to\digit_project"
```

**2. Create a virtual environment** (only if the `.venv` folder does not exist):

```powershell
python -m venv .venv
```

**3. Activate the virtual environment:**

```powershell
.venv\Scripts\activate
```

If you see `running scripts is disabled on this system`, run the following command once, confirm with `Y`, and then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**4. Install the dependencies** (only once, or after creating a new `.venv`):

```powershell
python -m pip install fastapi uvicorn pillow numpy
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**5. Start the server:**

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Wait for this line:

```text
Uvicorn running on http://127.0.0.1:8000
```

**Daily run** (after the initial setup):

```powershell
cd "C:\path\to\digit_project"
.venv\Scripts\activate
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Quick Start (Windows)

1. Make sure [models/big_mnist.pth](models/) is in place.
2. Double-click [run_server.bat](run_server.bat). A black Command Prompt (CMD) window opens and starts the server.
3. Wait until this line appears in the window:

   ```text
   Uvicorn running on http://127.0.0.1:8000
   ```

4. **Keep this window open.** It is the server. Closing it stops the server.
5. Open [index.html](index.html) in your browser, draw a digit, and click the button labeled **تشخیص** (Recognize).

If the window closes immediately or shows an error, open a PowerShell window in the project folder and run `run_server.bat` from there to read the error message. The first start can take a few minutes because the model is large.


## Testing

**1. Check that the server is running.** Open the API documentation page:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

If the Swagger UI page loads, the server is working. This link works only while the server is running.

**2. Test with the drawing page.** Open [index.html](index.html), draw a digit, and click the button labeled **تشخیص** (Recognize). The result appears below the buttons.

**3. Test with a PNG file.** The server must be running in another window. In a new PowerShell window:

```powershell
powershell -ExecutionPolicy Bypass -File test_predict.ps1 -Path "C:\path\to\test.png"
```

**4. Run the unit tests** (optional, with the virtual environment active):

```powershell
python -m unittest test_guard -v
```

The output should end with `OK`. These tests do not load the model and run quickly.

## Expected Results

| Status / Code | Meaning |
|---|---|
| `accepted` | The digit is clear and the model is confident. |
| `uncertain` | The model is not sure. Draw a larger, clearer digit. |
| `rejected` | The digit cannot be recognized. |
| HTTP 422 | The image is empty, too small, or does not look like a digit. |
| HTTP 415 | The image format is not PNG or JPEG. |
| HTTP 429 | Too many requests in a short time. Wait one minute. |

## Troubleshooting

- **`Could not import module "app"`**: Run `python -c "import app"` in the project folder and read the last line of the error.
- **`No module named 'agent'` or `'guard'`**: The file is missing or has the wrong name. It must be in the same folder as [app.py](app.py).
- **`models/big_mnist.pth` not found**: Put the weights file inside the [models/](models/) folder.
- **`size mismatch` when loading the model**: In [model_big.py](model_big.py), `HIDDEN` must be `22200`, the value used for training.
- **`No module named 'torch'` or `'uvicorn'`**: The virtual environment is not active, or the dependencies are not installed. Repeat steps 3 and 4.
- **The page shows "Cannot connect to the server"**: The server is not running. Check the server window.
- **`running scripts is disabled`**: Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## Retraining (Google Colab only, optional)

This section is not run on your local machine. The `!` prefix works only in a Colab notebook. Use a GPU runtime (**Runtime > Change runtime type > T4 GPU**).

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/digit_project
!python train_big.py
```

Notes:

- `HIDDEN` in [model_big.py](model_big.py) must be `22200`.
- [train_big.py](train_big.py) uses the `Adafactor` optimizer, because AdamW does not fit in the memory of a 15 GB T4 GPU.
- After training, download `models/big_mnist.pth` from Google Drive and place it in the local [models/](models/) folder.

