import tiktoken 

text = "My name is ayush, i am a good boy. my daughter's name is netali"

class GPTTokenizer:

    def __init__(self):
        #this initialise the tokenizer
        self.tokenizer = tiktoken.get_encoding("gpt2")

    def encode(self, text):
        #this encodes the given text into the integer IDs
        token_ids = self.tokenizer.encode(text)
        return token_ids

    def decode(self, token_ids):
        #this give words mapped to the  token ids
        text = self.tokenizer.decode(token_ids)
        return text

    def get_vocab_size(self):
        return self.tokenizer.n_vocab



if __name__ == "__main__":

    tokenizer = GPTTokenizer()

    ids = tokenizer.encode(text)

    print(ids)

    txt = tokenizer.decode(ids)

    print(txt)

    print(tokenizer.get_vocab_size())
