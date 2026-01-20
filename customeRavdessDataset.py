from torch.utils.data import Dataset,Subset
import torchaudio
import os
import torch
from torch import nn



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

AudioDirectory = "/home/jitesh/speechEmotion/RavdessDataset/audio_speech_actors_01-24"
SampleRate = 44100   #same as CD
NumOfSamples = 44100*4 #4 sec


#for forming coustum dataset, we have to impliment two methods : __len__()  and __getitem__()
class RavdessDataset(Dataset):
    def __init__(self, audioDirectory, transformation, targetedSampleRate, numOfSamples, device):
        self.audioDirectory = audioDirectory
        self.device = device
        self.transformation = transformation.to(self.device)
        self.targetedSampleRate = targetedSampleRate
        self.numOfSamples = numOfSamples

        #collecting all audio file paths from the folder
        self.audioFiles = []
        for root, _, files in os.walk(self.audioDirectory): #os.walk returns tuple of root:current folder path being visited, _:list of subfolders in root , files:list of files name inside root
            for file in files:
                if file.endswith(".wav"):
                    self.audioFiles.append(os.path.join(root, file))

    def __len__(self):
        #len(RavdessDataset)
        return len(self.audioFiles)

    def __getitem__(self, index):
        #array[1] == array.__getitem__(1)
        #we have to get audio sample and lable associated with that index
        audioSamplePath = self.audioFiles[index]
        label = self.getLabelFromFileName(audioSamplePath) 

        signal, sr = torchaudio.load(audioSamplePath)#it returns audio signal and sample rate
        signal = signal.to(self.device)

        signal = self.resampleIfNecessary(signal, sr)  #different audio samples have different sampling rate so we have to bring all the sample to one sampling rate

        signal = self.mixDownIfNecessary(signal)  # there are samples in the dataset having 2 channels so we have to mix them up into single mono channel



        #here what we want is that  all the signals in our dataset should have same no. of samples i.e fixed length of all the signals in  dataset

        signal = self.cutIfNecessary(signal) # if signal have high no. of samples than numOfSamples, we will cut the remaing signal after having no. of samples equal to numOfSamples


        signal = self.rightPaddingIfNecessary(signal) # if signal have less no of samples than numOfSamples , we will pad that signal with zeros

        #now we have to apply transformation to the signal that we have loaded 
        signal = self.transformation(signal)#we are able to do this because transformation(melSpectorgram) is an callable object


        return signal, label



    def resampleIfNecessary(self, signal, sr):
        if sr != self.targetedSampleRate:
            resampler = torchaudio.transforms.Resample(sr, self.targetedSampleRate).to(self.device)#we have to bring  resampler to cuda because signal is running on cuda so resampler should also run on cuda
            signal = resampler(signal)
        return signal

    def mixDownIfNecessary(self, signal):
        # to mix down multiple channel audio to mono channel, we have to aggregate those channels by taking  mean

        if signal.shape[0] > 1:
            signal = torch.mean(signal, dim=0, keepdim=True)
            #signal shape --> (no.of channels, samples)   ex (2,1600) this is having 2 channnel and we will aggregate it into 1 channel --> (1,1600)

        return signal
    

    def cutIfNecessary(self, signal):
        #signal shape --> (no. of channels, no.of samples )     ex. (1,400000000)  --->(1,44100*4)
        if signal.shape[1] > self.numOfSamples:
            signal = signal[:, :self.numOfSamples]
        return signal
    

    def rightPaddingIfNecessary(self, signal):
        if signal.shape[1] < self.numOfSamples:
            numOfMissingSamples = self.numOfSamples - signal.shape[1]
            lastDimPadding = (0, numOfMissingSamples)
            signal = torch.nn.functional.pad(signal, lastDimPadding)#applies the padding on signal according to lastDimentionalPadding   
                                                                    #there is a convention with this pad function which says that each axis gets a couple of values that you can use of specify for left and right padding respectively
            # let our signal be [1,1,1]
            # suppose lastdimentionalPadding =(0,2) i.e 0 padding on left and 2 padding on right  then [1,1,1,0,0]
            # if it was (1,2)  then [0,1,1,1,0,0]
            # but if it was (1,1,2,2) then 1,1 padding for lastdimention and 2,2 is a padding for a layer which is second to lastdinmention
        return signal
    

    def getLabelFromFileName(self, filePath):
        
        # RAVDESS filenames look like: 03-01-06-01-02-01-12.wav
        # Format: Modality-Voice-Emotion-Intensity-Statement-Repetition-Actor

        # Modality (01 = full-AV, 02 = video-only, 03 = audio-only).
        # Vocal channel (01 = speech, 02 = song).
        # Emotion (01 = neutral, 02 = calm, 03 = happy, 04 = sad, 05 = angry, 06 = fearful, 07 = disgust, 08 = surprised).
        # Emotional intensity (01 = normal, 02 = strong). Note: There is no strong intensity for the 'neutral' emotion.
        # Statement (01 = "Kids are talking by the door", 02 = "Dogs are sitting by the door").
        # Repetition (01 = 1st repetition, 02 = 2nd repetition).
        # Actor (01 to 24. Odd numbered actors are male, even numbered actors are female).

        # Emotion is the 3rd number in the filename.
        
        fileName = os.path.basename(filePath)
        parts = fileName.split("-")
        label = int(parts[2])-1  # 3rd field = emotion         substracting 1 because we want emotions in the range 0-7 not 1-8
        return label







# transformation
logMelSpectrogram = nn.Sequential(
torchaudio.transforms.MelSpectrogram(
    sample_rate=SampleRate,
    n_fft=2048,
    hop_length=512,
    n_mels=128
),
torchaudio.transforms.AmplitudeToDB()   #transfers amplitude into log 
)


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"using {device} device")


RAV = RavdessDataset(AudioDirectory, logMelSpectrogram, SampleRate, NumOfSamples, device)

# # Create actor-based splits

# def getActorId(file_path):
#     file_name = os.path.basename(file_path)
#     parts = file_name.split("-")
#     actor_id = int(parts[-1].split(".")[0])  # last field = actor ID
#     return actor_id 

# trainActorIds = list(range(1, 20))   # actors 1–19 for training
# testActorIds  = list(range(20, 25))  # actors 20–24 for testing

# trainIndices = [i for i, f in enumerate(RAV.audioFiles) if getActorId(f) in trainActorIds] 
# testIndices  = [i for i, f in enumerate(RAV.audioFiles) if getActorId(f) in testActorIds] 

# trainDataset = Subset(RAV, trainIndices) 
# testDataset  = Subset(RAV, testIndices) 



# random split Dataset

from torch.utils.data import random_split

# defining split sizes (80% train, 20% test)
trainSize = int(0.8 * len(RAV))
testSize = len(RAV) - trainSize

# random split
generator = torch.Generator().manual_seed(42) #to ensure that every time it will split the data in same way i.e test and train data will contain same samples 
trainDataset, testDataset = random_split(RAV, [trainSize, testSize], generator=generator)


# print(f"Train set size: {len(trainDataset)}")
# print(f"Test set size: {len(testDataset)}")




if __name__ == "__main__":

    print(f"no. of audio files : {len(RAV)}")

    signal, label = RAV[1]
    print(f"signal shape : {signal.shape}    label: {classMapping[label]}")




