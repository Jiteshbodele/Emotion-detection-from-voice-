
from torch import nn
import torch
from torchsummary import summary


#******************************************* CNN **********************************************

class CNNNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        #4 convolution / flatten / linear / softmax

        self.con1=nn.Sequential(
           nn.Conv2d(
               in_channels=1,
               out_channels=16, #this means we are applying 16 filter
               kernel_size=3,
               stride=1,
               padding=1
           ),
           nn.ReLU(),
           nn.MaxPool2d(kernel_size=2)
        )

        self.con2=nn.Sequential(
           nn.Conv2d(
               in_channels=16,
               out_channels=32, 
               kernel_size=3,
               stride=1,
               padding=1
           ),
           nn.ReLU(),
           nn.MaxPool2d(kernel_size=2)
        ) 

        self.con3=nn.Sequential(
           nn.Conv2d(
               in_channels=32,
               out_channels=64, 
               kernel_size=3,
               stride=1,
               padding=1
           ),
           nn.ReLU(),
           nn.MaxPool2d(kernel_size=2)
        )

        self.con4=nn.Sequential(
           nn.Conv2d(
               in_channels=64,
               out_channels=128, 
               kernel_size=3,
               stride=1,
               padding=1
           ),
           nn.ReLU(),
           nn.MaxPool2d(kernel_size=2)
        )

        
        self.flatten=nn.Flatten() 

        self.denselayer=nn.Sequential(
           nn.Linear(128 * 8 * 21,512),    
           nn.ReLU(),
           nn.Linear(512,512),
           nn.ReLU(),
           nn.Linear(512,8)
           
        )


    def forward(self,inputData):
        x=self.con1(inputData)
        x=self.con2(x)
        x=self.con3(x)
        x=self.con4(x)
        x=self.flatten(x)
        logits=self.denselayer(x)
        return logits







#***************************************************** LSTM *******************************************************



class LSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=128,         # channels × mel   (1*128)
            hidden_size=512,
            num_layers=2,
            batch_first=True,  #expects the input in (batch , time, features)
            bidirectional=True
        )

        self.fc = nn.Sequential(
            nn.Linear(512*2, 512),  #512*2 because of bidirectional
            nn.ReLU(),
            nn.Linear(512,512),
            nn.ReLU(),
            nn.Linear(512, 8)
        )

    def forward(self, x):
        # x shape: (batch, channel, mel , time)
        x = x.squeeze(1)  #removing the channel dimention
        x = x.permute(0, 2, 1) #(batch , time, mel)

        out, _ = self.lstm(x)   # it returns two things : out--> tensor of all time steps (batchsize,time, hiddend size) and _ --> tuples of (hiddend state, cell state) of each time steps which we are ignoring
        out = out[:, -1, :]

        return self.fc(out)


if __name__=="__main__":

    if torch.cuda.is_available():
        device="cuda"
    else:
        device="cpu"


    cnn=CNNNetwork().to(device)
    summary(cnn,(1,128,345))