from torch import matmul, randn, sigmoid, softmax, Size, Tensor


class SLP:
    def __init__(self, input_length: int, num_output_classes: int):
        self.__input_length = input_length
        self.__num_output_classes = num_output_classes
        self.__weights = randn(input_length, num_output_classes)
        self.__biases = randn(num_output_classes)

    def forward(self, input: Tensor) -> Tensor:
        assert input.shape == Size([self.__input_length])
        output = matmul(input, self.__weights) + self.__biases
        assert output.shape == Size([self.__num_output_classes])
        return softmax(output, dim=0)
