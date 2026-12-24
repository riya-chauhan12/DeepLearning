import numpy as np
import torch
tensor=torch.tensor([0.1,-0.2,0.3,-0.2,0.5])

#apply softmax without scaling
sofmax_res=torch.softmax(tensor, dim=-1)
scaled_tensor=tensor*8
softmax_Scaled_res=torch.softmax(scaled_tensor, dim=-1)
print(sofmax_res)
print(softmax_Scaled_res)

#varience before and after scaling
def com_var(dim,num_trails=1000):
  dot_pro=[]
  scaled_dot=[]
  #generate muliple random vectors and compute dot product
  for _ in range(num_trails):
    q=np.random.randn(dim)
    k=np.random.randn(dim)
    #compute dot product
    dot_prod=np.dot(q,k)
    dot_pro.append(dot_prod)

    #scale the dot product by sqrt(dim)
    scaled_dot_pr=dot_prod/np.sqrt(dim)
    scaled_dot.append(scaled_dot_pr)
  #variance of the dot product
  var_dot=np.var(dot_pro)
  var_scaled_dot=np.var(scaled_dot)
  return var_dot,var_scaled_dot
#for 5 dimenstional
var_before_5,var_after_5=com_var(5)
print(f"varaice before scalin (dim=5):{var_before_5}")
print(f"varaice after scalin (dim=5):{var_after_5}")

#for dimension 20
var_before_20,var_after_20=com_var(20)
print(f"varaice before scalin (dim=20):{var_before_20}")
print(f"varaice after scalin (dim=20):{var_after_20}")


# full working example of self attention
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
print(W_key)
print(W_query)
print(W_value)
query_2=x_2@W_query
key_2=x_2@W_key
value_2=x_2@W_value
print(query_2)
print(key_2)
print(value_2)
keys=inputs@W_key
queries=inputs@W_query
values=inputs@W_value
print(keys)
print(queries)
print(values)
print(keys.shape)
print(queries.shape)
print(values.shape)
#know to see only attentiosn score its is dot product between key and query
attention_score=queries@keys.T
print(attention_score)
#scale bu 1/sqrt(d)
d_k=keys.shape[-1]
attention_weights=torch.softmax(attention_score/d_k**0.5,dim=-1)
print(attention_weights)
print(d_k)
context_vec=attention_weights@values
print(context_vec)