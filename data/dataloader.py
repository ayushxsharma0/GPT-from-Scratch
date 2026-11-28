from torch.utils.data import DataLoader 
from data.dataset import GPTDataset
from data.tokenizer import GPTTokenizer


#dataloader is present to pass data efficiently and in batches to our model 

def create_dataloader(text, batch_size, max_length, stride, shuffle=True, drop_last=True):
    
    #First we need to tokenize our text 
    tokenizer = GPTTokenizer()

    token_ids = tokenizer.encode(text)

    #Secondly we need to create dataset  using our token ids 
    dataset = GPTDataset(
        token_ids,
        max_length,
        stride
    )

    #Thirdlty we will ccreate our dataloader 
    dataloader = DataLoader(
        dataset,
        batch_size = batch_size,
        shuffle= shuffle,
        drop_last = drop_last
    )

    return dataloader


if __name__ == "__main__":

    text = "My name is Ayush Sharma. I study at IIT GOA. I am in 2nd year of my M.Tech."

    dataloader = create_dataloader(text, 4, 4, 1)

    it = iter(dataloader)

    x, y = next(it)

    print(x)
    print(y)
