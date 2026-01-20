import torchaudio
import torch
from torch import nn
import os
from torch.utils.data import Subset,DataLoader

from customeRavdessDataset import testDataset,device
from models import CNNNetwork,LSTM,CNN_LSTM




def predict(model, input, target):
    model.eval()
    with torch.no_grad():
        predictions = model(input)
        predictIndex = predictions[0].argmax(0)
        
        return  predictIndex, target

if __name__ == "__main__":

    # load back model
    # cnn = CNNNetwork().to(device)
    model=CNN_LSTM().to(device)
    stateDict = torch.load("model.pth", map_location=device)
    # cnn.load_state_dict(stateDict)
    model.load_state_dict(stateDict)


    #create a data loader 
    testDataLoader=DataLoader(testDataset,batch_size=1,shuffle=False)  #DataLoader is the class that wrapes up the data in dataset to fetch the data in batches.   The dataLoader is an iterable object

   
    correct = 0
    total = 0

    for input, target in testDataLoader:
        # input shape: [batch, channel, freq, time]
        input, target = input.to(device), target.to(device)

        predIndex, targetIndex = predict(model, input, target.item())

        if predIndex == targetIndex:
            correct += 1
        total += 1

    accuracy = correct / total * 100
    print(f"Accuracy : {accuracy:.2f}%")
