# Linear Classifier: a model that categorizes data by finding a straight line to separate different classes
# This code does not compile, it's written for understanding

import torch

# dim is synonymous with axis
input_dim = 2 # 2 features (data points/categories)
output_dim = 1 # 1 

# all tensor operations tracked for backprop
W = torch.rand(input_dim, output_dim, requires_grad=True) # shape (2, 1), random num in [0, 1)
b = torch.zeros(output_dim, requires_grad=True) # shape (1, ), initialized to zero

# computes weighted sum of features + bias
def model(inputs, W, b):
    return torch.matmul(inputs, W) + b;

# loss function (squared makes large errors more significant)
def mean_squared_error(targets, prediction):
    per_sample_losses = torch.square(targets - prediction)
    return torch.mean(per_sample_losses)

learning_rate = 0.1

def training_step(inputs, targets, W, b):
    # forward pass
    predictions = model(inputs)
    loss = mean_squared_error(targets, predictions)

    # compute gradients with backprop
    loss.backward()

    # retrieve gradients
    grad_loss_wrt_W, grad_loss_wrt_b = W.grad, b.grad
    with torch.no_grad():
        # update with autograd turned off
        W -= grad_loss_wrt_W * learning_rate
        b -= grad_loss_wrt_b * learning_rate

    # reset gradients
    W.grad = None
    b.grad = None

    return loss


# higher-level implementation


class LinearModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.W = torch.nn.Parameter(torch.rand(input_dim, output_dim))
        self.b = torch.nn.Parameter(torch.zeros(output_dim))

    def forward(self, inputs):
        return torch.matmul(inputs, self.W) + self.b
    

model = LinearModel()

optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

def training_step(inputs, targets):
    predictions = model(inputs)
    loss = mean_squared_error(targets, predictions)
    loss.backward() # backprop  
    optimizer.step() # updates model params
    model.zero_grad() # resets tensor grads

    return loss

compiled_model = torch.compile(model)

