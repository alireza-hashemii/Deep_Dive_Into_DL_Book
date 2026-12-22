# %%
import numpy as np
import collections
import random
import re
import torch
import os
from torch import nn
import matplotlib.pyplot as plt
import torch.nn.functional as F

# %% [markdown]
# ### Read data and preprocess it a bit

# %%
def read_sequence(filepath):
    with open(filepath, 'r') as file:
        content = file.read()
    return content

def _preprocess(data):
    return re.sub('[^A-Za-z]+', ' ', data).lower()


def _tokenize(data):
    return list(data)

text = read_sequence(r'TimeMachine.txt')
prep_1 = _preprocess(text)
prep_data = _tokenize(prep_1)

# %% [markdown]
# ### A tokenizer and vocabulary builder 

# %%
class Vocab: 
    
    def __init__(self, tokens=[], min_freq=0, reserved_tokens=[]):
        
        if tokens and isinstance(tokens[0], list):
            tokens = [token for line in tokens for token in line]
            # Count token frequencies
        counter = collections.Counter(tokens)
        
        self.token_freqs = sorted(counter.items(), key=lambda x: x[1], reverse=True)

            # The list of unique tokens
        self.idx_to_token = list(sorted(set(['<unk>'] + reserved_tokens + [token for token, freq in self.token_freqs if freq >= min_freq])))
        self.token_to_idx = {token: idx for idx, token in enumerate(self.idx_to_token)}

    def __len__(self):
        return len(self.idx_to_token)
    
    def __getitem__(self, tokens):
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.unk)
        return [self.__getitem__(token) for token in tokens]
    
    def to_tokens(self, indices):
        if hasattr(indices, '__len__') and len(indices) > 1:
            return [self.idx_to_token[int(index)] for index in indices]
        return self.idx_to_token[indices]
    
    @property
    def unk(self): 
        return self.token_to_idx['<unk>']


# %%
def build(data, vocab=None):
    if vocab is None:
        vocab = Vocab(data)

    corpus = [vocab[token] for token in data]
    return corpus, vocab

# %%
# words = text.split()
corpus, vocab = build(prep_data)
# vocab.token_freqs[:10]

# %% [markdown]
# ### Display how less frequent tokens are decreasing - ZIPF's Law

# %%
freqs = [(rank, freq[1]) for rank, freq in enumerate(vocab.token_freqs, start=1)]

plt.figure(figsize=(10, 6))
plt.loglog([f[0] for f in freqs], [f[1] for f in freqs])
plt.xlabel("Word Rank (log scale)")
plt.ylabel("Word Frequency (log scale)")
plt.title("Zipf's Law: Word Rank vs Frequency")
plt.grid(True, which="both", alpha=0.5)
plt.show()


# %% [markdown]
# ### generating mini-batches of data for language model

# %%
class MiniBatchGen:
    def __init__(self, batch_size, num_steps, num_train=10000, num_val=5000):
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.num_train = num_train
        self.num_val = num_val

        corpus, self.vocab = build(prep_data)
        array = torch.tensor([corpus[i:i+num_steps+1] for i in range(len(corpus)-num_steps)])
        self.X, self.Y = array[:,:-1], array[:,1:]

    def get_dataloader(self, train=True):
        idx = slice(0, self.num_train) if train else slice(self.num_train, self.num_train + self.num_val)
        for i in range(idx.start, idx.stop, self.batch_size):
            idx_ret = slice(i, i+ self.batch_size)
            yield (self.X[idx_ret], self.Y[idx_ret])


gen = MiniBatchGen(1, 4)
gen = gen.get_dataloader(train=True)


# %% [markdown]
# ### A character-level language model using RNN

# %%
class RNNScratch:
    """The RNN model implemented from scratch."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        self.num_hiddens = num_hiddens
        self.num_inputs = num_inputs
        self.sigma = sigma

        self.W_xh = nn.Parameter(torch.randn(num_inputs, num_hiddens) * sigma)
        self.W_hh = nn.Parameter(torch.randn(num_hiddens, num_hiddens) * sigma)
        self.b_h = nn.Parameter(torch.zeros(num_hiddens))

    def parameters(self):
        return [self.W_xh, self.W_hh, self.b_h]

    def forward(self, inputs, state=None):
        if state is None:
            state = torch.zeros((inputs.shape[1], self.num_hiddens),device=inputs.device)
        else:
            state = state

        outputs = []
        for X in inputs:
            state = torch.tanh(torch.matmul(X, self.W_xh) + torch.matmul(state, self.W_hh) + self.b_h) 

            outputs.append(state)

        return outputs, state
    
    def __call__(self, X , state):
        return self.forward(X,state)

# %% [markdown]
# | Variable      | Value | Meaning                                                          |
# | ------------- | ----- | ---------------------------------------------------------------- |
# | `batch_size`  | 2     | Number of independent sequences processed together in one batch. |
# | `num_inputs`  | 16    | Number of input features at each time step.                      |
# | `num_hiddens` | 32    | Number of hidden units in the RNN (size of each hidden state).   |
# | `num_steps`   | 100   | Number of time steps in each input sequence.                     |

# %%
batch_size, num_inputs, num_hiddens, num_steps = 2, 16, 32, 100

rnn = RNNScratch(num_inputs, num_hiddens)
X = torch.ones((num_steps, batch_size, num_inputs))

outputs, state = rnn.forward(X)

# %%
def check_len(a, n): 
    """Check the length of a list."""
    assert len(a) == n, f'list\'s length {len(a)} != expected length {n}'


def check_shape(a, shape):
    """Check the shape of a tensor."""
    assert a.shape == shape, \
    f'tensor\'s shape {a.shape} != expected shape {shape}'

# %%
check_len(outputs, num_steps)
check_shape(outputs[0], (batch_size, num_hiddens))
check_shape(state, (batch_size, num_hiddens))

# %% [markdown]
# ### RNN-Based Language Model

# %%
class RNNLMScratch:
    def __init__(self, rnn, vocab_size, lr=0.01):
        self.rnn = rnn
        self.vocab_size = vocab_size
        self.lr = lr
        self.history = {}

    def init_params(self):
        # hidden_to_output weights is HxV
        self.W_hq = nn.Parameter(torch.randn(self.rnn.num_hiddens, self.vocab_size) * self.rnn.sigma)
        self.b_q = nn.Parameter(torch.zeros(self.vocab_size))

    # using perplexity as a loss function
    def training_step(self, batch):
        l = self.loss(self(*batch[:-1]), batch[-1])
        self.plot('ppl', torch.exp(l), train=True)
        return l


    def validation_step(self, batch):
        l = self.loss(self(*batch[:-1]), batch[-1])
        self.plot('ppl', torch.exp(l), train=False)
        return l

    def one_hot(self, X):
        return F.one_hot(X.T, self.vocab_size).type(torch.float32)


    def loss(self, y_hat, y):
        return F.cross_entropy(
            y_hat.reshape(-1, self.vocab_size),
            y.reshape(-1)
        )

    def output_layer(self, rnn_outputs):
        outputs = [torch.matmul(H, self.W_hq) + self.b_q for H in rnn_outputs]
        return torch.stack(outputs, 1)


    def forward(self, X, state=None):
        embs = self.one_hot(X)
        rnn_outputs, _ = self.rnn(embs, state)
        return self.output_layer(rnn_outputs)


    def clip_gradients(self, grad_clip_val, model):
        params = [
            p for p in model.parameters()
            if p.requires_grad and p.grad is not None
        ]

        norm = torch.sqrt(sum(
            torch.sum(p.grad ** 2) for p in params
        ))

        if norm > grad_clip_val:
            for p in params:
                p.grad *= grad_clip_val / norm


    def plot(self, key, value, train):
        name = ('train_' if train else 'val_') + key
        self.history.setdefault(name, []).append(float(value.detach()))

    def parameters(self):
        return [self.W_hq, self.b_q] + list(self.rnn.parameters())


    def fit(self, batch_gen, num_epochs=10, grad_clip_val=1.0):

        if not hasattr(self, "W_hq"):
            self.init_params()

        optimizer = torch.optim.SGD(self.parameters(), lr=self.lr)

        for epoch in range(num_epochs):

            for batch in batch_gen.get_dataloader(train=True):
                optimizer.zero_grad()

                loss = self.training_step(batch)
                loss.backward()

                if grad_clip_val is not None:
                    self.clip_gradients(grad_clip_val, self)

                optimizer.step()

            with torch.no_grad():
                for batch in batch_gen.get_dataloader(train=False):
                    self.validation_step(batch)

        
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

# %% [markdown]
# ### Instanciating models and testing their performance

# %%
num_hiddens = 32
num_steps = 16
batch_size = 32

batch_gen = MiniBatchGen(
    batch_size=batch_size,
    num_steps=num_steps
)

vocab_size = len(batch_gen.vocab)

rnn_ = RNNScratch(
    num_inputs=vocab_size,
    num_hiddens=num_hiddens
)

model = RNNLMScratch(
    rnn_,
    vocab_size,
    lr=0.1
)

model.fit(
    batch_gen,
    num_epochs=10,
    grad_clip_val=1
)



