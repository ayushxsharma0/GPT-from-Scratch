import torch 
from torch.utils.data import Dataset


#to create dataset of our data
class GPTDataset(Dataset):

    def __init__(self, token_ids, max_length, stride):
        self.token_ids = token_ids
        self.max_length = max_length
        self.stride = stride

        self.input = []
        self.output = []

        for i in range(0, len(self.token_ids) - max_length, stride):
            #we need to make tensor of our input and output
            ip = self.token_ids[i:i + self.max_length]
            op = self.token_ids[i+1: i + self.max_length + 1]

            self.input.append(torch.tensor(ip))
            self.output.append(torch.tensor(op))

    def __len__(self):
        #this gives the length of the dataset
        return len(self.input)
    
    def __getitem__(self,idx):
        #this return the input and output pair at index idx
        
        return self.input[idx], self.output[idx]
        

if __name__ == "__main__":
    token_ids = [10, 20, 30, 40, 50, 60, 70, 80]

    dataset = GPTDataset(
        token_ids,
        max_length=4,
        stride=1
    )

    print("Dataset length:", len(dataset))

    for i in range(len(dataset)):
        x, y = dataset[i]
        print("Input:", x)
        print("Target:", y)