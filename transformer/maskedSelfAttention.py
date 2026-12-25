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
x_2=inputs[1]
d_in=inputs.shape[1]
d_out=2
print(x_2)
print(d_in)
print(d_out)
#randomly intitalize key query and weights
torch.manual_seed(42)

W_key=torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)
W_query=torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)
W_value=torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)
query_2=x_2@W_query
key_2=x_2@W_key
value_2=x_2@W_value
print(query_2)
print(key_2)
print(value_2)

#masked or causal attention
import torch
mask=torch.triu(torch.ones(6,6)) #this is the contect lenght
print(mask)
mask=torch.triu(torch.ones(6,6),diagonal=1)
print(mask)
#wheerever mask is 1 convert that into -infinity
masked=attention_score.masked_fill_(mask.bool(),-torch.inf)
print(masked)
#after that we apply softmax
attn_weights=torch.softmax(masked/keys.shape[-1]**0.5,dim=1)
print(attn_weights)
#causal with dropout
example=torch.ones(6,6)
print(example)
torch.manual_seed(123)
dropout=torch.nn.Dropout(0.5)
print(dropout(example))
print(dropout(attn_weights))