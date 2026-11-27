# Handwritten Digit Recognition with a Neural Network

A web service that recognizes handwritten digits. The model is built using PyTorch and trained on the MNIST dataset.

## Structure
- `model_big.py`: Network architecture (approximately 1 billion parameters)
- `preprocess.py`: Converts user-drawn images into the MNIST format
- `agent.py`: Makes decisions based on the model's confidence level
- `app.py`: FastAPI server
- `index.html`: Interface for drawing digits
- `train_big.py`: Model training script (executed in Google Colab)

## Downloading the Model
Download the `big_mnist.pth` file (approximately 4 GB) from this link:
<Drive or Hugging Face link>

Place the file in the `models` folder, located alongside `app.py`.

## Running the Application (Windows)
1. Double-click the `run_server.bat` file.
2. Wait until the message `Uvicorn running on http://127.0.0.1:8000` appears.
3. Open `index.html` in your web browser and draw a digit.

## Results
Accuracy on the MNIST test set: <exact figure from Colab output>