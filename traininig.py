import torch
from torch import nn
from torch.utils.data import DataLoader

from customeRavdessDataset import trainDataset,device
from models import CNNNetwork, LSTM, CNN_LSTM

batchSize=32
epochs=100
learningRate=0.00005





def trainOneEpoch(model,dataLoader,lossFun,optimizer,device):
    oneEpochLoss=0
    correct =0
    total=0
    for inputs,targets in dataLoader:
        inputs, targets=inputs.to(device),targets.to(device)


        #forward pass
        predictions=model(inputs)
        loss=lossFun(predictions,targets)

        #calculate loss 
        oneEpochLoss+=loss.item()

        #calculate accuracy
        _, predictedIndex = torch.max(predictions, 1) # argmax along classes   #returns tuples of maxvalue and index of that max value 
        correct += (predictedIndex == targets).sum().item() 
        total += targets.size(0)

        #backpropogate loss and update weights

        optimizer.zero_grad()  #optimizer is gonna calculate the gradient  and save ;   what happens it saves the gradient at each iteration : now what we want to do, at each iteratoin(each batch) we want to reset gradient so we apply .zero_grad 
        loss.backward()  #applies backpropogation 
        optimizer.step() #updates the weights

    print(f"avg loss of epoch  : {oneEpochLoss/len(dataLoader)}         accuracy : {(correct/total)*100}") # printing the loss for last batch that we have


def train(model,dataLoader,lossFun,optimizer,device,epochs):
    for i in range(epochs) :
        print(f"epoch {i+1} :")
        trainOneEpoch(model,dataLoader,lossFun,optimizer,device)
        print("----------------------------------------------------------------------------------------------")

    print("Training is done !")
    



if __name__== "__main__":


    #create a data loader 
    trainDataLoader=DataLoader(trainDataset,batch_size=batchSize,shuffle=True)  #DataLoader is the class that wrapes up the data in dataset to fetch the data in batches.   The dataLoader is an iterable object


    #build model 

    # cnn=CNNNetwork().to(device) 
    model=CNN_LSTM().to(device)


    #instantiate lossFunction and optimizer 
    lossFun=nn.CrossEntropyLoss() 
    optimizer=torch.optim.Adam(model.parameters(), lr=learningRate) 

    #train model
    train(model,trainDataLoader,lossFun,optimizer,device,epochs)


    #store the model
    torch.save(model.state_dict(),"model.pth")  #here model.state_dict() --> state_dict() is the python dictionary that has all the info regarding layers,and parameters that have been trained 
                                                #"model.pth"  -->  path at which we want to store our model
    print("train and saved model at cnn.pth")