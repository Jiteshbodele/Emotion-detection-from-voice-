import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write

import torch
import torchaudio

from customeRavdessDataset import logMelSpectrogram,device
from models import  CNN_LSTM


classMapping = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
]



def predict(model, input, classMapping):
    model.eval()
    with torch.no_grad():
        predictions = model(input)
        predictIndex = predictions[0].argmax(0)
        
        return  classMapping[predictIndex]



if __name__=="__main__":

    #taking input and saving that audio in .wav format

    sampleRate = 44100      # Sampling rate
    duration = 4   # seconds

    print("Recording...")
    audio = sd.rec(int(duration * sampleRate), samplerate=sampleRate, channels=1, dtype='int16')   #ensuring that it will return np array as int 16 bits and of mono channel and sould be of 4 sec
    sd.wait()
    write("inputVoice/input.wav", sampleRate, audio)
    print("done!")

    # load back model
    model=CNN_LSTM().to(device)
    stateDict = torch.load("bestcnnlstm.pth", map_location=device)
    model.load_state_dict(stateDict)


    signal,sr=torchaudio.load("inputVoice/input.wav")
    signal=signal.to(device)
    signal=logMelSpectrogram(signal)#shape --> (no.of channels, mel,time)

    signal = signal.unsqueeze(0)  #doing this because model expects 4 dimentions (batchsize ,no.of channels,mel, time)


    emotion=predict(model=model,input=signal,classMapping=classMapping)

    print(f"emotion :-{emotion}")



