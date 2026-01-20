# Installation

To use this model on your PC, install the required dependencies listed in requirements.txt using the following command:

pip install -r requirements.txt



-----------------------------------------------------------------------------------------------------------------------------------------------------

# Project Structure and Description:


* customeRavdessDataset.py

Performs transformations on each sample of the RAVDESS dataset

Splits the dataset into:

Training data: 80%

Testing data: 20%




* models.py

Contains the model architectures:
1 CNNNetwork
2 LSTM
3 CNN_LSTM



* train.py

Used for training the model on the training dataset



* test.py

Used for testing the model’s performance on the test dataset



* audioInput.py

Takes audio input from the microphone

Predicts the emotion from your voice

NOTE: Audio input is recorded for only 4 seconds, which is shown on the terminal

Uses the weights and biases from bestcnnlstm.pth




* bestcnnlstm.pth

A Python dictionary file

Stores the trained model parameters

Corresponds to the model that achieved the best test accuracy of 84%





-----------------------------------------------------------------------------------------------------------------------------------------------------

# How to Run

* unzip the archive.zip file and edit the path of that dataset so that program could fetch the audio files from that path


* To Train and Test the Model

Train the model:

python train.py



* Test the trained model:

python test.py



* To Predict Emotion from Voice Input

python audioInput.py