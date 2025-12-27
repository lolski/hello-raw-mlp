from torch import dot, randn, sigmoid, Tensor


class SLP:
    def __init__(self, input_size: int):
        self.w1 = randn(input_size)
        self.b1 = randn()


    def forward(self, input: Tensor) -> Tensor:
        layer1_out = dot(input, self.w1) + self.b1
        return sigmoid(layer1_out)
