import numpy as np

from ppocr.data.imaug.label_ops import TableBoxEncode


def test_xyxyxyxy2xywh_uses_each_box():
    encode = TableBoxEncode(in_box_format="xyxyxyxy", out_box_format="xywh")
    boxes = np.array(
        [
            [0, 0, 10, 0, 10, 10, 0, 10],
            [100, 100, 120, 100, 120, 130, 100, 130],
        ],
        dtype=float,
    )
    result = encode.xyxyxyxy2xywh(boxes)
    expected = np.array([[5, 5, 10, 10], [110, 115, 20, 30]], dtype=float)
    assert np.allclose(result, expected)


if __name__ == "__main__":
    test_xyxyxyxy2xywh_uses_each_box()
