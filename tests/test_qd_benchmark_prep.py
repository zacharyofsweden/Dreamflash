from tools.fast_weight_format.prepare_qd_benchmark import aligned_request, parse_experts


def test_aligned_request_covers_unaligned_tensor_range() -> None:
    assert aligned_request(4097, 4095) == (4096, 4096)


def test_parse_experts_preserves_order() -> None:
    assert parse_experts("3:7,0:1,3:7") == [(3, 7), (0, 1), (3, 7)]
