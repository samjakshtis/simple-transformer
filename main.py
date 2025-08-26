import requests

# CPU optimization settings
import torch
torch.set_num_threads(8)  # Use all CPU cores
torch.backends.cudnn.benchmark = False  # Disable CUDA optimizations

text_path = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

response = requests.get(text_path)
text = response.text

# hyperparameters
batch_size = 32  # Smaller batch size
block_size = 128  # Shorter sequences
max_iters = 2000  # Fewer iterations
n_embd = 128  # Much smaller embeddings
n_head = 4  # Fewer heads
n_layer = 4  # Fewer layers
dropout = 0.2
eval_interval = 50  # More frequent evaluation
learning_rate = 1e-3  # Slightly higher learning rate
eval_iters = 50  # Fewer evaluation iterations

# print(text[:1000])

chars = sorted(list(set(text)))
vocab_size = len(chars)


# print(''.join(chars))
# print(vocab_size)

# string to integer Encoding
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# print(encode("hii there"))
# print(decode(encode("hii there")))

import torch

data = torch.tensor(encode(text), dtype=torch.long)
# print(data.shape)
# print(data[:100])

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# create a dataset

def get_batch(data, block_size, batch_size):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y


x, y = get_batch(data, block_size, batch_size)
# print(x)
# print(y)

# Bigram Language Model

import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)

# class BigramLanguageModel(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
#         self.position_embedding_table = nn.Embedding(block_size, n_embd)
#         self.lm_head = nn.Linear(n_embd, vocab_size)

#     def forward(self, idx, targets = None):
#         B, T = idx.shape
#         pos_embd = self.position_embedding_table(torch.arange(T, device=device))
#         token_embeddings = self.token_embedding_table(idx) + pos_embd
#         B, T, C = token_embeddings.shape
#         logits = self.lm_head(token_embeddings)
#         if targets is None:
#             loss = None
#         else:
#             targets = targets.view(B * T)
#             loss = F.cross_entropy(logits, targets)
        
#         return logits, loss
    
#     def generate(self, idx, max_new_tokens):
#         for _ in range(max_new_tokens):
#             # Get logits from embedding table directly (don't flatten)
#             logits = self.token_embedding_table(idx)
#             # Get the last token's predictions
#             logits = logits[:, -1, :]
#             probs = F.softmax(logits, dim=1)
#             idx_next = torch.multinomial(probs, num_samples=1)
#             idx = torch.cat((idx, idx_next), dim=1)
#         return idx

# m = BigramLanguageModel()
# out, loss = m(x, y)
# print(out.shape)
# print(loss)

# print(decode(out[0, :].argmax(dim=1).tolist()))

# print(decode(m.generate(idx = torch.zeros((1, 1), dtype=torch.long), max_new_tokens=100)[0].tolist()))

# Model will be created after class definition

# print(loss.item())
# print(decode(m.generate(idx = torch.zeros((1, 1), dtype=torch.long), max_new_tokens=100)[0].tolist()))

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            if split == 'train':
                X, Y = get_batch(train_data, block_size, batch_size)
            else:
                X, Y = get_batch(val_data, block_size, batch_size)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        out = wei @ v
        return out
    

    
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out
    

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)
    
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(num_heads=n_head, head_size=head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x+self.sa(self.ln1(x))
        x = x+  self.ffwd(self.ln2(x))
        return x

class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets = None):
        B, T = idx.shape
        pos_embd = self.position_embedding_table(torch.arange(T))
        token_embeddings = self.token_embedding_table(idx) + pos_embd
        x = self.blocks(token_embeddings)
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets) 
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            # Get the last token's predictions
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = BigramLanguageModel()
m = model.to('cpu')
# print the number of parameters in the model
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch(train_data, block_size, batch_size)

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    
    # Progress indicator for CPU training
    if iter % 10 == 0:
        print(f"Training step {iter}/{max_iters} ({(iter/max_iters)*100:.1f}%) - Loss: {loss.item():.4f}")

# generate from the model
context = torch.zeros((1, 1), dtype=torch.long)
print(decode(m.generate(context, max_new_tokens=2000)[0].tolist()))