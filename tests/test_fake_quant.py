import torch

from ts_ptq.fake_quant import fake_quantize_tensor, quantization_error


def test_fake_quant_identity_for_16_bits():
    tensor = torch.randn(2, 5)
    assert torch.equal(fake_quantize_tensor(tensor, 16), tensor)


def test_fake_quant_preserves_shape():
    tensor = torch.randn(3, 7)
    quantized = fake_quantize_tensor(tensor, 3, group_size=4, axis=1)
    assert quantized.shape == tensor.shape


def test_quantization_error_keys():
    tensor = torch.randn(3, 7)
    quantized = fake_quantize_tensor(tensor, 4, group_size=4, axis=1)
    error = quantization_error(tensor, quantized)
    assert set(error) == {"mse", "max_abs", "relative_l2"}

