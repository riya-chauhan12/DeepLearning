import torch
inputs=torch.tensor(
    [[0.72,0.45,0.31],
    [0.75,0.20,0.55],
    [0.30,0.80,0.40],
    [0.85,0.35,0.60],
    [0.55,0.15,0.75],
    [0.25,0.20,0.85]]
)
word=['dream','big','and','work','for','it']
import torch.nn as nn
class CasualAttention(nn.Module):
  def __init__(self,d_in,d_out,context_length,dropout,qkv_bias=False):
    super().__init__()
    self.d_out=d_out
    #this nn.Linear defines the matrix multiplication using whhc we transform our input
    #also allow ot add bias
    self.W_query=nn.Linear(d_in,d_out,bias=qkv_bias)
    self.W_key=nn.Linear(d_in,d_out,bias=qkv_bias)
    self.W_value=nn.Linear(d_in,d_out,bias=qkv_bias)
    self.dropout=nn.Dropout(dropout)
    self.register_buffer('mask',torch.triu(torch.ones(context_length,context_length),diagonal=1))

  def forward(self,x): #x is the input
    b, num_tokens,d_in=x.shape #b is the batch size
    keys=self.W_key(x)
    queries=self.W_query(x)
    values=self.W_value(x)

    attn_score=queries@keys.transpose(1,2) # we took (1,2) becuase 0 is the batch and we do not want to include that
    attn_score.masked_fill_(
        self.mask.bool()[:num_tokens,:num_tokens],
        -torch.inf)
    attn_weights=torch.softmax(
        attn_score/keys.shape[-1]**0.5,dim=-1)
    attn_weights=self.dropout(attn_weights)
    context_vec=attn_weights@values
    return context_vec


d_in=inputs.shape[-1]
d_out=2
print(d_in,d_out)
batch=torch.stack((inputs,inputs),dim=0) # here we stack the input 2 times to create a batach of 2
print(batch.shape)

class MultiHeadAttentionWrapper(nn.Module):
  def __init__(self,d_in,d_out,context_length,dropout,num_heads,qkv_bias=False):
    super().__init__()
    self.heads=nn.ModuleList(
        [CasualAttention(d_in,d_out,context_length,dropout,qkv_bias)
        for _ in range(num_heads)] #here they are process in series but we process them in parraelle
    )
  def forward(self,x):
    # this is the concatnated output of all contect_vector
    return torch.cat([head(x) for head in self.heads],dim=-1)
  torch.manual_seed(123)
context_length=batch.shape[1]
d_in,d_out=3,2
mha=MultiHeadAttentionWrapper(d_in,d_out,context_length,0.0,num_heads=2)
context_vecs=mha(batch)
print(context_vecs)
print("context_vecs.shape:",context_vecs.shape)
