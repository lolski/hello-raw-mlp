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


class MLP:
    def __init__(self, input_length: int, hidden_layer_neuron_count: int, output_layer_neuron_count: int):
        self.__input_length = input_length
        self.__hidden_layer_neuron_count = hidden_layer_neuron_count
        self.__output_layer_neuron_count = output_layer_neuron_count

        self.__hidden_layer_weights = randn(input_length, hidden_layer_neuron_count)
        self.__hidden_layer_biases = randn(hidden_layer_neuron_count)
        self.__output_layer_weights = randn(hidden_layer_neuron_count, output_layer_neuron_count)
        self.__output_layer_biases = randn(output_layer_neuron_count)

    def forward(self, input: Tensor) -> Tensor:
        assert input.shape == Size([self.__input_length])
        hidden_layer_output = sigmoid(
            matmul(input, self.__hidden_layer_weights) + self.__hidden_layer_biases
        )
        assert hidden_layer_output.shape == Size([self.__hidden_layer_neuron_count])
        output_layer_output = softmax(
            matmul(hidden_layer_output, self.__output_layer_weights) + self.__output_layer_biases,
            dim=0
        )
        assert output_layer_output.shape == Size([self.__output_layer_neuron_count])
        return output_layer_output